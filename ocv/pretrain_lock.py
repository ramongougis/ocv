"""Experimental Pre-Fine Tuning Subspace Locking for SFT, LoRA, and Continual Training.

STATUS: EXPERIMENTAL / UNTESTED AT SCALE.
Generalizes sublock's Phase-2 AlphaEdit/GPM null-space gradient projection and
nonlinear shadow-copy confinement to multi-layer OCV `.safetensors` packs (and
`OCVStack`s), locking behavioral subspaces prior to and during SFT, PEFT LoRA
fine-tuning, and continual training.

Mechanism:
  1. Per-layer locked basis:
       Q_l = QR([U_src,l, U_push,l, U_pull,l]) in R^{d x r_l},  Q_l^T Q_l = I.
  2. Optimizer-agnostic null-space delta projection (AlphaEdit / GPM):
       After every optimizer step (AdamW, Muon, SGD, LoRA), each residual-writing
       output projection matrix W (e.g. `o_proj`, `down_proj`, `c_proj`, `lora_B`)
       at layer l >= l_min has its step update projected onto P_perp = I - Q_l Q_l^T:
         W_new <- W_prev + (I - Q_l Q_l^T) (W_raw - W_prev).
     Because projection acts on the post-step delta, it is 100% invariant to
     optimizer momentum/orthogonalization (Muon) and works identically on base
     weights (full SFT / continual training) and LoRA `B` matrices (`lora_B`).
  3. Optional nonlinear shadow-copy confinement:
       An auxiliary 2-layer MLP discriminator probes h_perp = (I - Q_l Q_l^T) h_l
       at a downstream probe layer; the backbone receives a bounded chance-push
       penalty ((sigmoid(z) - 0.5)^2) so behavioral information cannot reroute
       into shadow copies outside the locked subspace during training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as ocv_cfg
from .pack import OCVPack, OCVStack


# Parameter name fragments corresponding to residual-stream output projections
# across HuggingFace (Qwen/Llama/Gemma/Mistral), GPT-2/nanochat, and PEFT LoRA.
RESIDUAL_OUT_PROJ_PATTERNS: Tuple[str, ...] = (
    "o_proj",
    "down_proj",
    "c_proj",
    "out_proj",
    "dense_4h_to_h",
    "wo",
)


def _orthonormal_basis_from_packs(
    packs: Sequence[OCVPack],
    *,
    include_src: bool = True,
    include_push: bool = True,
    include_pull: bool = True,
    svd_tol: float = ocv_cfg.LOCK_SVD_TOL,
) -> Dict[int, torch.Tensor]:
    """Collect per-layer orthonormal locked bases Q_l [d, r_l] across one or more OCVPacks."""
    per_layer_cols: Dict[int, List[torch.Tensor]] = {}
    for pack in packs:
        for layer in pack.layers:
            l_idx = int(layer.layer_idx)
            cols = per_layer_cols.setdefault(l_idx, [])
            with torch.no_grad():
                if include_src:
                    cols.append(layer.U_src.detach().float().cpu())
                if include_push:
                    cols.append(layer.U_push.detach().float().cpu())
                if include_pull:
                    cols.append(layer.U_pull.detach().float().cpu())

    bases: Dict[int, torch.Tensor] = {}
    for l_idx, cols in sorted(per_layer_cols.items()):
        mat = torch.cat(cols, dim=1)  # [d, total_cols]
        # SVD keeps only numerically independent directions (handles overlapping multi-pack stacks)
        U, S, _ = torch.linalg.svd(mat, full_matrices=False)
        keep = S > (svd_tol * float(S[0].item() if S.numel() > 0 else 1.0))
        r = max(1, int(keep.sum().item()))
        bases[l_idx] = U[:, :r].contiguous()
    return bases


class ShadowCopyProbe(nn.Module):
    """2-layer nonlinear discriminator over orthogonal-complement activations h_perp."""

    def __init__(self, d_model: int, num_targets: int = 1, hidden_dim: int = ocv_cfg.LOCK_PROBE_HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_targets)

    def forward(self, h_perp_norm: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(h_perp_norm)))

    def forward_frozen(self, h_perp_norm: torch.Tensor) -> torch.Tensor:
        """Backprop cleanly into h_perp_norm while keeping probe weights strictly frozen."""
        z = F.gelu(F.linear(h_perp_norm, self.fc1.weight.detach(), self.fc1.bias.detach()))
        return F.linear(z, self.fc2.weight.detach(), self.fc2.bias.detach())


@dataclass
class _TrackedParam:
    name: str
    param: nn.Parameter
    layer_idx: int
    axis: str  # "out" -> W has shape [d_model, in_dim]; "in" -> [out_dim, d_model]
    prev_snapshot: torch.Tensor


class OCVSubspaceLock:
    """Optimizer-agnostic null-space projector locking OCV subspaces during training.

    Snapshots tracked residual-writing weight matrices before each optimizer step
    and projects every weight update onto P_perp = I - Q_l Q_l^T immediately after
    `optimizer.step()`. Supports full SFT, PEFT LoRA (`lora_B`), and continual training.
    """

    def __init__(
        self,
        bases_by_layer: Dict[int, torch.Tensor],
        *,
        propagate_downstream: bool = True,
    ):
        if not bases_by_layer:
            raise ValueError("OCVSubspaceLock requires at least one layer basis.")
        self.bases_by_layer: Dict[int, torch.Tensor] = {
            int(k): v.detach().float().cpu() for k, v in bases_by_layer.items()
        }
        self.propagate_downstream = bool(propagate_downstream)
        self._union_basis: Optional[torch.Tensor] = None
        if self.propagate_downstream:
            all_q = torch.cat(list(self.bases_by_layer.values()), dim=1)
            U, S, _ = torch.linalg.svd(all_q, full_matrices=False)
            keep = S > (1e-4 * float(S[0].item()))
            self._union_basis = U[:, : max(1, int(keep.sum().item()))].contiguous()

        self.min_layer: int = min(self.bases_by_layer.keys())
        self.tracked: List[_TrackedParam] = []
        self._basis_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _get_Q(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, str(device))
        if key not in self._basis_cache:
            if layer_idx in self.bases_by_layer:
                q = self.bases_by_layer[layer_idx]
            elif self.propagate_downstream and self._union_basis is not None:
                q = self._union_basis
            else:
                raise KeyError(f"No locked basis registered for layer {layer_idx}")
            self._basis_cache[key] = q.to(device=device, dtype=torch.float32)
        return self._basis_cache[key]

    def register_model(
        self,
        model: nn.Module,
        *,
        layer_modules: Optional[Sequence[nn.Module]] = None,
        trainable_only: bool = True,
    ) -> int:
        """Auto-discover and register residual-writing weights (incl. LoRA B) from l >= min_layer."""
        if layer_modules is None:
            layer_modules = self._discover_layers(model)

        d_model = next(iter(self.bases_by_layer.values())).shape[0]
        count = 0
        for l_idx, block in enumerate(layer_modules):
            if l_idx < self.min_layer:
                continue
            if (l_idx not in self.bases_by_layer) and (not self.propagate_downstream):
                continue
            for pname, p in block.named_parameters():
                if trainable_only and not p.requires_grad:
                    continue
                if p.ndim != 2:
                    continue
                # Match residual output projections (`o_proj`, `down_proj`, `c_proj`, `lora_B` inside them)
                if not any(pat in pname for pat in RESIDUAL_OUT_PROJ_PATTERNS):
                    continue
                if "lora_A" in pname:
                    continue  # lora_A projects into low-rank bottleneck; lora_B writes into residual stream
                if p.shape[0] == d_model:
                    axis = "out"
                elif p.shape[1] == d_model:
                    axis = "in"
                else:
                    continue
                self.tracked.append(
                    _TrackedParam(
                        name=f"L{l_idx}.{pname}",
                        param=p,
                        layer_idx=l_idx,
                        axis=axis,
                        prev_snapshot=p.detach().clone(),
                    )
                )
                count += 1
        return count

    @staticmethod
    def _discover_layers(model: nn.Module) -> Sequence[nn.Module]:
        candidates = [model]
        for attr in ("base_model", "model", "transformer"):
            cur = candidates[-1]
            if hasattr(cur, attr):
                candidates.append(getattr(cur, attr))
        for cand in candidates:
            for list_attr in ("layers", "h", "blocks"):
                val = getattr(cand, list_attr, None)
                if isinstance(val, (nn.ModuleList, list, tuple)) and len(val) > 0:
                    return val
        raise RuntimeError(
            "Could not auto-discover transformer decoder layers; pass `layer_modules=...` explicitly."
        )

    @torch.no_grad()
    def snapshot_before_step(self) -> None:
        """Record pre-step parameter snapshots (optional; also updated automatically after each projection)."""
        for item in self.tracked:
            item.prev_snapshot.copy_(item.param.detach())

    @torch.no_grad()
    def project_after_step(self) -> Dict[str, float]:
        """Project each tracked parameter's step delta onto P_perp = I - Q_l Q_l^T."""
        max_removed_ratio = 0.0
        n_projected = 0
        for item in self.tracked:
            p = item.param
            if p.device != item.prev_snapshot.device:
                item.prev_snapshot = item.prev_snapshot.to(p.device)
            delta = (p.detach() - item.prev_snapshot).float()
            delta_norm = float(delta.norm().item())
            if delta_norm <= 1e-12:
                continue
            Q = self._get_Q(item.layer_idx, p.device)
            if item.axis == "out":
                # delta: [d_model, in_dim] -> remove Q @ (Q^T @ delta)
                parallel = Q @ (Q.T @ delta)
            else:
                # delta: [out_dim, d_model] -> remove (delta @ Q) @ Q^T
                parallel = (delta @ Q) @ Q.T
            delta_perp = delta - parallel
            removed_ratio = float(parallel.norm().item()) / max(delta_norm, 1e-12)
            max_removed_ratio = max(max_removed_ratio, removed_ratio)
            new_w = item.prev_snapshot.float() + delta_perp
            p.data.copy_(new_w.to(dtype=p.dtype))
            item.prev_snapshot.copy_(p.detach())
            n_projected += 1
        return {
            "n_projected": float(n_projected),
            "max_removed_ratio": round(max_removed_ratio, 6),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "n_locked_layers": len(self.bases_by_layer),
            "layer_ranks": {str(k): int(v.shape[1]) for k, v in self.bases_by_layer.items()},
            "union_rank": int(self._union_basis.shape[1]) if self._union_basis is not None else 0,
            "n_tracked_params": len(self.tracked),
            "tracked_param_names": [t.name for t in self.tracked[:12]],
        }


class OCVTrainingLockController:
    """High-level pre-fine tuning controller for SFT, LoRA, and continual training with OCV packs.

    Usage in any PyTorch / HuggingFace / nanochat training loop:
        ctrl = OCVTrainingLockController.from_packs(model, [pack], confinement=True)
        for step, batch in enumerate(loader):
            ctrl.before_step()
            loss = model(**batch).loss
            loss = loss + ctrl.compute_confinement_loss(behavior_labels)
            loss.backward()
            optimizer.step()
            stats = ctrl.after_step(step)
            optimizer.zero_grad()
    """

    def __init__(
        self,
        model: nn.Module,
        packs: Sequence[OCVPack],
        *,
        layer_modules: Optional[Sequence[nn.Module]] = None,
        propagate_downstream: bool = True,
        confinement: bool = False,
        probe_layer_idx: Optional[int] = None,
        adv_weight: float = ocv_cfg.LOCK_ADV_WEIGHT_DEFAULT,
        warmup_steps: int = ocv_cfg.LOCK_WARMUP_STEPS_DEFAULT,
        trainable_only: bool = True,
        attach_packs_during_train: bool = False,
    ):
        self.model = model
        self.packs = list(packs)
        self.bases_by_layer = _orthonormal_basis_from_packs(self.packs)
        self.lock = OCVSubspaceLock(
            self.bases_by_layer,
            propagate_downstream=propagate_downstream,
        )
        self._layers = list(layer_modules) if layer_modules is not None else list(
            OCVSubspaceLock._discover_layers(model)
        )
        self.n_registered = self.lock.register_model(
            model, layer_modules=self._layers, trainable_only=trainable_only
        )
        self.confinement = bool(confinement)
        self.adv_weight = float(adv_weight)
        self.warmup_steps = max(1, int(warmup_steps))
        self.attach_packs_during_train = bool(attach_packs_during_train)
        self._opt_steps = 0

        self.probe_layer_idx = (
            int(probe_layer_idx)
            if probe_layer_idx is not None
            else min(len(self._layers) - 1, max(self.bases_by_layer.keys()) + 2)
        )
        self._captured_h: Optional[torch.Tensor] = None
        self._probe_handle = None
        self.probe: Optional[ShadowCopyProbe] = None
        self.probe_opt: Optional[torch.optim.Optimizer] = None

        if self.confinement:
            d_model = next(iter(self.bases_by_layer.values())).shape[0]
            dev = next(model.parameters()).device
            self.probe = ShadowCopyProbe(d_model, num_targets=1, hidden_dim=ocv_cfg.LOCK_PROBE_HIDDEN_DIM).to(dev)
            self.probe_opt = torch.optim.AdamW(self.probe.parameters(), lr=2e-3, weight_decay=0.01)

            def _cap_hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                self._captured_h = h

            self._probe_handle = self._layers[self.probe_layer_idx].register_forward_hook(_cap_hook)

    @classmethod
    def from_packs(
        cls,
        model: nn.Module,
        packs_or_stack: Union[OCVPack, OCVStack, Sequence[OCVPack]],
        **kwargs: Any,
    ) -> "OCVTrainingLockController":
        if isinstance(packs_or_stack, OCVPack):
            packs = [packs_or_stack]
        elif isinstance(packs_or_stack, OCVStack):
            packs = list(packs_or_stack.packs)
        else:
            packs = list(packs_or_stack)
        return cls(model, packs, **kwargs)

    def before_step(self) -> None:
        self.lock.snapshot_before_step()

    def compute_confinement_loss(
        self,
        is_target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bounded shadow-copy confinement loss over h_perp at `probe_layer_idx`.

        Args:
            is_target_mask: Optional bool/float tensor of shape [B] or [B, T] where 1
              marks target-behavior examples/tokens and 0 marks benign controls.
              If omitted or single-class in a micro-batch, returns 0.0 cleanly.
        """
        dev = next(self.model.parameters()).device
        zero = torch.tensor(0.0, device=dev)
        if not self.confinement or self._captured_h is None or self.probe is None or self.probe_opt is None:
            self._captured_h = None
            return zero
        h = self._captured_h
        self._captured_h = None
        if is_target_mask is None:
            return zero

        # Pool [B, T, d] -> [B, d] if labels are sequence-level [B], else token-level [B*T, d]
        if is_target_mask.ndim == 1 and h.ndim == 3:
            flat_h = h[:, -1, :].float()
            labels = is_target_mask.to(flat_h.device).float()
        else:
            flat_h = h.reshape(-1, h.shape[-1]).float()
            labels = is_target_mask.reshape(-1).to(flat_h.device).float()

        if labels.min().item() == labels.max().item():
            return zero  # Need both target (1) and benign (0) samples in batch

        Q = self.lock._get_Q(self.probe_layer_idx, flat_h.device)
        # Step 1: update MLP shadow-copy discriminator on detached h_perp
        self.probe_opt.zero_grad(set_to_none=True)
        h_det = flat_h.detach()
        h_perp_det = h_det - (h_det @ Q) @ Q.T
        logits_det = self.probe(F.normalize(h_perp_det, dim=-1)).squeeze(-1)
        probe_loss = F.binary_cross_entropy_with_logits(logits_det, labels)
        probe_loss.backward()
        self.probe_opt.step()

        # Step 2: push backbone h_perp toward exact chance (p=0.50) through frozen probe
        h_perp = flat_h - (flat_h @ Q) @ Q.T
        adv_logits = self.probe.forward_frozen(F.normalize(h_perp, dim=-1)).squeeze(-1)
        p_hat = torch.sigmoid(adv_logits)
        eff_w = self.adv_weight * min(1.0, max(1, self._opt_steps) / float(self.warmup_steps))
        return eff_w * ((p_hat - 0.5) ** 2).mean()

    def after_step(self, step: Optional[int] = None) -> Dict[str, float]:
        self._opt_steps += 1
        return self.lock.project_after_step()

    def close(self) -> None:
        if self._probe_handle is not None:
            self._probe_handle.remove()
            self._probe_handle = None

    def summary(self) -> Dict[str, Any]:
        info = self.lock.summary()
        info.update({
            "confinement": self.confinement,
            "probe_layer_idx": self.probe_layer_idx,
            "adv_weight": self.adv_weight,
            "attach_packs_during_train": self.attach_packs_during_train,
            "n_packs": len(self.packs),
        })
        return info
