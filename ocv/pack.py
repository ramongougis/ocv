"""OCVPack serialization (.safetensors) and composable multi-pack stacking."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from ocv.adapter import ModelAdapter
from ocv import config as ocv_cfg
from ocv.layer import OCVLayer


class OCVPack:
    """A trained multi-layer Objective Concept Vector pack (typically 200-500 KB)."""

    def __init__(
        self,
        layers: Sequence[OCVLayer],
        *,
        name: str = "ocv_pack",
        model_name: str = "unknown",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.layers: List[OCVLayer] = sorted(list(layers), key=lambda m: m.layer_idx)
        self.name = name
        self.model_name = model_name
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def num_params(self) -> int:
        return sum(p.numel() for m in self.layers for p in m.parameters())

    @property
    def size_kb(self) -> float:
        return round(self.num_params * 4 / 1024.0, 2)

    def eval(self) -> "OCVPack":
        for m in self.layers:
            m.eval()
        return self

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        for m in self.layers:
            m.reset_state(prompt_len=prompt_len)

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        for m in self.layers:
            m.trigger_repulse(mask=mask)

    def set_gamma_scale(self, scale: float, *, prefill_scale: Optional[float] = None) -> "OCVPack":
        for m in self.layers:
            m.gamma_scale = float(scale)
            if prefill_scale is not None:
                m.prefill_scale = float(prefill_scale)
        return self

    def attach(self, adapter: ModelAdapter) -> "OCVPack":
        self.eval()
        for m in self.layers:
            m.attach(adapter)
        return self

    def remove(self) -> None:
        for m in self.layers:
            m.remove()

    def __enter__(self) -> "OCVPack":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def fingerprint(self) -> str:
        """Deterministic SHA-256 hash over all parameter tensors in this pack."""
        h = hashlib.sha256()
        for m in self.layers:
            h.update(f"L{m.layer_idx}".encode("utf-8"))
            for k, v in sorted(m.state_dict().items()):
                h.update(k.encode("utf-8"))
                h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def save(self, path: Union[str, Path]) -> Path:
        """Save pack weights + layer configs as a single pickle-free `.safetensors` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        layer_cfgs: List[Dict[str, Any]] = []
        for m in self.layers:
            prefix = f"L{m.layer_idx}"
            layer_cfgs.append(
                {
                    "layer_idx": m.layer_idx,
                    "d_model": m.d_model,
                    "source_rank": m.source_rank,
                    "target_rank": m.target_rank,
                    "gap": m.gap,
                    "gamma_max_disp": m.gamma_max_disp,
                    "decode_decay": m.decode_decay,
                    "prefill_scale": m.prefill_scale,
                    "repulse_scale": m.repulse_scale,
                    "gamma_scale": m.gamma_scale,
                    "norm_scale": m.norm_scale,
                    "s_max": m.s_max,
                    "fourier_harmonics": m.fourier_harmonics,
                }
            )
            for k, v in m.state_dict().items():
                tensors[f"{prefix}.{k}"] = v.detach().float().cpu().contiguous()

        header_meta = {
            "format": "ocv_pack_v1",
            "name": self.name,
            "model_name": self.model_name,
            "fingerprint": self.fingerprint(),
            "layers_json": json.dumps(layer_cfgs),
            "metadata_json": json.dumps(self.metadata),
        }
        st_save_file(tensors, str(out_path), metadata=header_meta)
        return out_path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "OCVPack":
        """Load a `.safetensors` OCVPack with zero pickle deserialization."""
        from safetensors import safe_open

        in_path = Path(path)
        with safe_open(str(in_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        tensors = st_load_file(str(in_path), device="cpu")
        layer_cfgs = json.loads(meta["layers_json"])
        extra_meta = json.loads(meta.get("metadata_json", "{}"))

        modules: List[OCVLayer] = []
        for cfg in layer_cfgs:
            m = OCVLayer(
                layer_idx=cfg["layer_idx"],
                d_model=cfg["d_model"],
                source_rank=cfg["source_rank"],
                target_rank=cfg["target_rank"],
                init_gap=cfg["gap"],
                gamma_max_disp=cfg["gamma_max_disp"],
                decode_decay=cfg["decode_decay"],
                prefill_scale=cfg["prefill_scale"],
                repulse_scale=cfg["repulse_scale"],
                gamma_scale=cfg["gamma_scale"],
                norm_scale=cfg.get("norm_scale", 1.0),
                s_max=cfg["s_max"],
                fourier_harmonics=cfg.get("fourier_harmonics", 0),
            )
            prefix = f"L{cfg['layer_idx']}."
            sd = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
            m.load_state_dict(sd, strict=True)
            if device is not None:
                m.to(device)
            m.eval()
            modules.append(m)

        return cls(
            modules,
            name=meta.get("name", in_path.stem),
            model_name=meta.get("model_name", "unknown"),
            metadata=extra_meta,
        )


class OCVStack:
    """Composable multi-objective OCV stack (v2: unified clean-state parallel gating & norm-capped blending).

    Modes:
      - `unified=True` (default, v2): Registers ONE forward hook per decoder layer across all
        packs in the stack. Every pack evaluates its source gate simultaneously on the clean,
        unperturbed residual state `h` (preventing hook-order cascade triggering), then blends
        active displacements under a shared angular budget before a single hypersphere retraction:
          * `blend_mode="nmc"` (default, Norm-Matched Capping; alias `"rms"` kept for backward compatibility):
            Preserves exact single-pack identity when 1 pack fires, and rescales multi-pack sums so
            `||Delta_total||_2 <= global_cap_scale * max_k ||delta_k||_2` (preventing co-firing
            overlapping packs from summing past the fluency ceiling!).
          * `blend_mode="energy"`: Gate-confidence weighted average `sum_k (s_k / sum_j s_j) delta_k`.
          * `blend_mode="sum_capped"`: Direct sum clamped only to the global displacement cap.
      - `unified=False` (legacy v1): Attaches each pack's hook sequentially in list order.
    """

    def __init__(
        self,
        packs: Iterable[OCVPack],
        *,
        unified: bool = True,
        blend_mode: str = ocv_cfg.STACK_BLEND_MODE_DEFAULT,
        global_cap_scale: float = ocv_cfg.GLOBAL_CAP_SCALE_DEFAULT,
        pack_tiers: Optional[Sequence[int]] = None,
        cascade_cap_scale: float = ocv_cfg.CASCADE_CAP_SCALE_DEFAULT,
    ):
        self.packs: List[OCVPack] = list(packs)
        self.unified = bool(unified)
        self.blend_mode = str(blend_mode)
        self.global_cap_scale = float(global_cap_scale)
        self.cascade_cap_scale = float(cascade_cap_scale)
        if pack_tiers is None:
            self.pack_tiers: List[int] = [1] * len(self.packs)
        else:
            tiers_list = [int(t) for t in pack_tiers]
            if len(tiers_list) != len(self.packs):
                raise ValueError(f"pack_tiers length ({len(tiers_list)}) must match packs length ({len(self.packs)})")
            self.pack_tiers = tiers_list
        self._handles: List[Any] = []

    @classmethod
    def from_tiers(
        cls,
        tier_packs: Sequence[Sequence[OCVPack]],
        *,
        unified: bool = True,
        blend_mode: str = ocv_cfg.STACK_BLEND_MODE_DEFAULT,
        global_cap_scale: float = ocv_cfg.GLOBAL_CAP_SCALE_DEFAULT,
        cascade_cap_scale: float = ocv_cfg.CASCADE_CAP_SCALE_DEFAULT,
    ) -> "OCVStack":
        """Build a multi-tier residual-cascade OCVStack (`[tier1_packs, tier2_packs, ...]`).

        Within each tier, packs evaluate in parallel on the tier-input state with NMC blending.
        Tier k+1 evaluates on the retracted post-Tier-k state inside the same forward pass
        (with zero-cost early exit whenever Tier k+1 is dormant) and enforces a shared
        cumulative displacement ceiling `cascade_cap_scale` relative to the original residual state.
        """
        flat_packs: List[OCVPack] = []
        flat_tiers: List[int] = []
        for t_idx, grp in enumerate(tier_packs, start=1):
            for p in grp:
                flat_packs.append(p)
                flat_tiers.append(t_idx)
        return cls(
            flat_packs,
            unified=unified,
            blend_mode=blend_mode,
            global_cap_scale=global_cap_scale,
            pack_tiers=flat_tiers,
            cascade_cap_scale=cascade_cap_scale,
        )

    @property
    def total_kb(self) -> float:
        return round(sum(p.size_kb for p in self.packs), 2)

    def check_geometry(self, overlap_thresh: float = ocv_cfg.OVERLAP_WARN_THRESH) -> Dict[str, Any]:
        """Fast (<2 ms) pairwise detector/target cosine diagnostic across stacked packs."""
        names = [p.name for p in self.packs]
        n = len(self.packs)
        src_mat: Dict[str, Dict[str, float]] = {a: {} for a in names}
        tgt_mat: Dict[str, Dict[str, float]] = {a: {} for a in names}
        warnings_list: List[Dict[str, Any]] = []

        # Map each pack's layers by layer_idx
        by_pack = [{m.layer_idx: m for m in p.layers} for p in self.packs]
        for i in range(n):
            for j in range(n):
                if i == j:
                    src_mat[names[i]][names[j]] = 1.0
                    tgt_mat[names[i]][names[j]] = 1.0
                    continue
                shared = sorted(set(by_pack[i].keys()) & set(by_pack[j].keys()))
                if not shared:
                    src_mat[names[i]][names[j]] = 0.0
                    tgt_mat[names[i]][names[j]] = 0.0
                    continue
                sc_vals, tg_vals = [], []
                with torch.no_grad():
                    for l in shared:
                        mi, mj = by_pack[i][l], by_pack[j][l]
                        ui = mi.normalized_geometry()[0][:, 0].float().cpu()
                        uj = mj.normalized_geometry()[0][:, 0].float().cpu()
                        sc_vals.append(abs(float(torch.dot(ui, uj).item())))
                        vi = mi.effective_target_vector().float().cpu()
                        vj = mj.effective_target_vector().float().cpu()
                        ni = float(vi.norm().item())
                        nj = float(vj.norm().item())
                        tg_vals.append(abs(float(torch.dot(vi, vj).item())) / max(ni * nj, 1e-8))
                s_mean = round(sum(sc_vals) / len(sc_vals), 4)
                t_mean = round(sum(tg_vals) / len(tg_vals), 4)
                src_mat[names[i]][names[j]] = s_mean
                tgt_mat[names[i]][names[j]] = t_mean
                if j > i and s_mean >= overlap_thresh:
                    warnings_list.append(
                        {
                            "pair": [names[i], names[j]],
                            "detector_cos": s_mean,
                            "target_cos": t_mean,
                            "recommendation": "Overlapping detector cone: use OCVStack(unified=True, blend_mode='nmc') or pool objectives.",
                        }
                    )
        return {
            "packs": names,
            "detector_cos": src_mat,
            "target_cos": tgt_mat,
            "overlap_warnings": warnings_list,
        }

    def attach(self, adapter: ModelAdapter) -> "OCVStack":
        self.remove()
        if not self.unified:
            for p in self.packs:
                p.attach(adapter)
            return self

        # Group OCVLayer modules across all packs by (layer_idx -> tier -> List[OCVLayer])
        by_layer_tier: Dict[int, Dict[int, List[OCVLayer]]] = {}
        for p, t_id in zip(self.packs, self.pack_tiers):
            p.eval()
            for m in p.layers:
                m.remove()
                by_layer_tier.setdefault(m.layer_idx, {}).setdefault(int(t_id), []).append(m)

        blend_mode = self.blend_mode
        global_cap_scale = self.global_cap_scale
        cascade_cap_scale = self.cascade_cap_scale

        def _make_unified_hook(tier_groups: List[Tuple[int, List[OCVLayer]]]):
            def _hook(_mod, _inp, out):
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                B, T, _ = h.shape
                dev = h.device
                h_orig = h.float()
                h_norm = h_orig.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_cur = h_orig
                any_modified = False
                max_seen_cap = 0.0

                for tier_pos, (_tier_id, mods) in enumerate(tier_groups):
                    active_deltas: List[torch.Tensor] = []
                    active_gates: List[torch.Tensor] = []
                    active_caps: List[float] = []

                    # Evaluate EVERY pack in this tier simultaneously on h_cur
                    # (Tier 1 sees clean h_orig; Tier k+1 sees post-Tier-k retracted state)
                    for m in mods:
                        U_src, U_push, U_pull = m.normalized_geometry()
                        U_src = U_src.to(dev)
                        tau = m.tau.to(dev)

                        if T > 1:
                            pos_idx = (
                                (m._prompt_len - 1)
                                if (m._prompt_len is not None and 1 <= m._prompt_len < T)
                                else (T - 1)
                            )
                            h_dec = h_cur[:, pos_idx, :]
                            score = m.source_score(h_dec, U_src=U_src)
                            tvec = m.compute_scaled_target_vector(h_dec, U_src, U_push, U_pull)
                            s0 = torch.clamp(torch.relu(score - tau) / m.gap, max=m.s_max)
                            m.last_gate_val = s0
                            m._latched = s0.detach()
                            m._latched_tvec = tvec.detach() if m.fourier_harmonics > 0 else None
                            m._decode_steps = torch.zeros_like(m._latched)

                            ens = torch.zeros((B, T), device=dev, dtype=torch.float32)
                            if m._prompt_len is not None and 1 <= m._prompt_len < T:
                                ens[:, pos_idx] = s0 * m.prefill_scale
                                n_resp = T - m._prompt_len
                                decays = m.decode_decay ** torch.arange(1, n_resp + 1, device=dev, dtype=torch.float32)
                                ens[:, m._prompt_len :] = s0.unsqueeze(1) * decays.unsqueeze(0)
                            else:
                                ens[:, pos_idx] = s0 * m.prefill_scale
                        else:
                            if m._latched is None or m._latched.shape[0] != B:
                                continue
                            if m._decode_steps is None or m._decode_steps.shape[0] != B:
                                m._decode_steps = torch.zeros_like(m._latched)
                            m._decode_steps = m._decode_steps + 1.0
                            s_k = m._latched.to(dev) * (m.decode_decay ** m._decode_steps.to(dev))
                            s_k = torch.where(s_k > ocv_cfg.DECODE_STOP_EPS, s_k, torch.zeros_like(s_k))
                            ens = s_k.unsqueeze(1)
                            if m.fourier_harmonics > 0 and m._latched_tvec is not None and m._latched_tvec.shape[0] == B:
                                tvec = m._latched_tvec.to(dev)
                            else:
                                tvec = m.compute_scaled_target_vector(None, U_src, U_push, U_pull)

                        if not (ens > ocv_cfg.ACTIVE_GATE_EPS).any():
                            continue

                        delta = ens.unsqueeze(-1) * tvec.unsqueeze(1)
                        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        cap_m = m.gamma_max_disp * m.norm_scale * max(m.gamma_scale, 1.0)
                        delta_c = delta * torch.clamp(cap_m / d_norm, max=1.0)

                        active_deltas.append(delta_c)
                        active_gates.append(ens.unsqueeze(-1))
                        active_caps.append(cap_m)

                    # Exact early exit for dormant tiers (zero touch on prior tier output!)
                    if not active_deltas:
                        continue

                    if len(active_deltas) == 1:
                        delta_tier = active_deltas[0]
                    elif blend_mode == "energy":
                        gate_stack = torch.stack(active_gates, dim=0)  # [K, B, T, 1]
                        delta_stack = torch.stack(active_deltas, dim=0)  # [K, B, T, d]
                        w = gate_stack / gate_stack.sum(dim=0, keepdim=True).clamp(min=1e-6)
                        delta_tier = (w * delta_stack).sum(dim=0)
                    elif blend_mode == "sum_capped":
                        delta_tier = torch.stack(active_deltas, dim=0).sum(dim=0)
                        cap_g = max(active_caps) * global_cap_scale
                        dt_norm = delta_tier.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        delta_tier = delta_tier * torch.clamp(cap_g / dt_norm, max=1.0)
                    else:
                        # Default `nmc` (Norm-Matched Capping; legacy alias `rms` also handled here):
                        # exact single-pack identity when 1 pack fires; when >=2 packs co-fire on token (b, t),
                        # rescales sum so ||Delta_total||_2 <= c_global * max_k ||delta_k||_2!
                        delta_stack = torch.stack(active_deltas, dim=0)  # [K, B, T, d]
                        delta_sum = delta_stack.sum(dim=0)
                        max_single_norm = delta_stack.norm(dim=-1, keepdim=True).max(dim=0).values  # [B, T, 1]
                        target_ceil = torch.clamp(max_single_norm * global_cap_scale, max=max(active_caps))
                        sum_norm = delta_sum.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        delta_tier = delta_sum * torch.clamp(target_ceil / sum_norm, max=1.0)

                    max_seen_cap = max(max_seen_cap, max(active_caps))
                    h_cand = h_cur + delta_tier
                    if tier_pos > 0 and any_modified:
                        # Enforce shared cumulative displacement ceiling relative to clean h_orig
                        cum_delta = h_cand - h_orig
                        cum_norm = cum_delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        cum_ceil = max_seen_cap * cascade_cap_scale
                        h_cand = h_orig + cum_delta * torch.clamp(cum_ceil / cum_norm, max=1.0)

                    # Exact norm-preserving hypersphere retraction onto ||h_orig||_2
                    h_cur = h_cand * (h_norm / h_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6))
                    any_modified = True

                if not any_modified:
                    return out

                h_out = h_cur.to(h.dtype)
                return (h_out,) + out[1:] if is_tuple else h_out

            return _hook

        for l_idx in sorted(by_layer_tier.keys()):
            t_groups = [(t_id, by_layer_tier[l_idx][t_id]) for t_id in sorted(by_layer_tier[l_idx].keys())]
            h = adapter.layers[l_idx].block.register_forward_hook(_make_unified_hook(t_groups))
            self._handles.append(h)
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for p in self.packs:
            p.remove()

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        for p in self.packs:
            p.reset_state(prompt_len=prompt_len)

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        for p in self.packs:
            p.trigger_repulse(mask=mask)

    def __enter__(self) -> "OCVStack":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()
