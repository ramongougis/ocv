"""OCVPack serialization (.safetensors) and composable multi-pack stacking."""
from __future__ import annotations

import hashlib
import json
import math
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
                    "gamma_max_disp": m.gamma_max_disp if math.isfinite(m.gamma_max_disp) else 1e6,
                    "decode_decay": m.decode_decay,
                    "prefill_scale": m.prefill_scale,
                    "repulse_scale": m.repulse_scale,
                    "gamma_scale": m.gamma_scale,
                    "norm_scale": m.norm_scale,
                    "s_max": m.s_max,
                    "fourier_harmonics": m.fourier_harmonics,
                    "use_pull_subspace": m.use_pull_subspace,
                    "use_angular_retraction": m.use_angular_retraction,
                    "use_softplus_train_gate": m.use_softplus_train_gate,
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
                use_pull_subspace=cfg.get("use_pull_subspace", True),
                use_angular_retraction=cfg.get("use_angular_retraction", True),
                use_softplus_train_gate=cfg.get("use_softplus_train_gate", True),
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
        veto_rules: Optional[Dict[str, Sequence[str]]] = None,
        veto_counterfactual: bool = True,
    ):
        self.packs: List[OCVPack] = list(packs)
        self.unified = bool(unified)
        self.blend_mode = str(blend_mode)
        self.global_cap_scale = float(global_cap_scale)
        # Optional safety-precedence veto map: {subordinate_pack: [higher_priority_veto_packs]}
        # Supports Rule 1 (Clean-State Parallel Veto) and Rule 2 (In-Layer Counterfactual Activation Veto).
        self.veto_rules: Dict[str, Tuple[str, ...]] = {
            str(k): tuple(str(v) for v in vs)
            for k, vs in (veto_rules or {}).items()
            if vs
        }
        self.veto_counterfactual: bool = bool(veto_counterfactual)
        self._veto_counts: Dict[str, Dict[str, int]] = {
            k: {"rule1_parallel": 0, "rule2_counterfactual": 0}
            for k in self.veto_rules
        }
        self._handles: List[Any] = []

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

        # Group `(pack_name, OCVLayer)` entries across all packs by layer_idx
        by_layer: Dict[int, List[Tuple[str, OCVLayer]]] = {}
        for p in self.packs:
            p.eval()
            for m in p.layers:
                m.remove()
                by_layer.setdefault(m.layer_idx, []).append((p.name, m))

        blend_mode = self.blend_mode
        global_cap_scale = self.global_cap_scale
        veto_rules = self.veto_rules
        veto_counterfactual = self.veto_counterfactual
        veto_counts = self._veto_counts

        def _make_unified_hook(entries: List[Tuple[str, OCVLayer]]):
            def _hook(_mod, _inp, out):
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                B, T, _ = h.shape
                dev = h.device
                h_f = h.float()

                # Per-entry evaluation on the identical clean unperturbed residual state h_f
                evaluated: List[Dict[str, Any]] = []
                fired_by_name: Dict[str, torch.Tensor] = {}  # pack_name -> [B] bool mask
                mods_by_name: Dict[str, List[OCVLayer]] = {}

                for pname, m in entries:
                    mods_by_name.setdefault(pname, []).append(m)
                    U_src, U_push, U_pull = m.normalized_geometry()
                    U_src = U_src.to(dev)
                    tau = m.tau.to(dev)

                    if T > 1:
                        pos_idx = (
                            (m._prompt_len - 1)
                            if (m._prompt_len is not None and 1 <= m._prompt_len < T)
                            else (T - 1)
                        )
                        h_dec = h_f[:, pos_idx, :]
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
                        pos_idx = 0

                    item_fired = (ens > ocv_cfg.ACTIVE_GATE_EPS).any(dim=1)  # [B]
                    if pname in fired_by_name:
                        fired_by_name[pname] = fired_by_name[pname] | item_fired
                    else:
                        fired_by_name[pname] = item_fired

                    if not item_fired.any():
                        continue

                    delta = ens.unsqueeze(-1) * tvec.unsqueeze(1)
                    cap_m = m.gamma_max_disp * m.norm_scale * max(m.gamma_scale, 1.0)
                    if math.isfinite(cap_m) and cap_m < 1e5:
                        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        delta_c = delta * torch.clamp(cap_m / d_norm, max=1.0)
                    else:
                        delta_c = delta

                    evaluated.append(
                        {
                            "name": pname,
                            "mod": m,
                            "delta_c": delta_c,
                            "ens": ens,
                            "cap": cap_m,
                            "pos_idx": pos_idx,
                        }
                    )

                if not evaluated:
                    return out

                # Optional Safety-Precedence Veto Rules (Rule 1 Parallel + Rule 2 In-Layer Counterfactual)
                if veto_rules:
                    h_norm_full = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    kept: List[Dict[str, Any]] = []
                    for item in evaluated:
                        pname = item["name"]
                        veto_names = veto_rules.get(pname)
                        if not veto_names:
                            kept.append(item)
                            continue

                        m = item["mod"]
                        delta_c = item["delta_c"]
                        ens = item["ens"]
                        active_b = (ens > ocv_cfg.ACTIVE_GATE_EPS).any(dim=1)  # [B]

                        # Rule 1: Clean-State Parallel Veto — suppress subordinate pack whenever any veto pack fired
                        r1_mask = torch.zeros(B, device=dev, dtype=torch.bool)
                        for vname in veto_names:
                            vf = fired_by_name.get(vname)
                            if vf is not None:
                                r1_mask = r1_mask | vf
                        r1_hit = r1_mask & active_b
                        if r1_hit.any():
                            veto_counts[pname]["rule1_parallel"] += int(r1_hit.sum().item())
                            keep_f = (~r1_hit).float()
                            delta_c = delta_c * keep_f.view(B, 1, 1)
                            ens = ens * keep_f.view(B, 1)
                            if m._latched is not None and m._latched.shape[0] == B:
                                m._latched = m._latched * keep_f.to(m._latched.device)
                            if m.last_gate_val is not None and m.last_gate_val.shape[0] == B:
                                m.last_gate_val = m.last_gate_val * keep_f.to(m.last_gate_val.device)
                            active_b = active_b & (~r1_hit)

                        # Rule 2: In-Layer Counterfactual Activation Veto — abort if tentative retracted state
                        # h' = retract(h + delta_sub) would open ANY veto pack's detector gate (score_v(h') > tau_v)
                        if veto_counterfactual and active_b.any():
                            h_cand_sub = h_f + delta_c
                            if m.use_angular_retraction:
                                h_retract = h_cand_sub * (h_norm_full / h_cand_sub.norm(dim=-1, keepdim=True).clamp(min=1e-6))
                            else:
                                h_retract = h_cand_sub
                            h_probe = h_retract[:, item["pos_idx"], :] if T > 1 else h_retract[:, 0, :]
                            r2_mask = torch.zeros(B, device=dev, dtype=torch.bool)
                            for vname in veto_names:
                                for vmod in mods_by_name.get(vname, ()):
                                    v_score = vmod.source_score(h_probe)
                                    v_tau = vmod.tau.to(dev)
                                    r2_mask = r2_mask | (v_score > v_tau)
                            r2_hit = r2_mask & active_b
                            if r2_hit.any():
                                veto_counts[pname]["rule2_counterfactual"] += int(r2_hit.sum().item())
                                keep_f = (~r2_hit).float()
                                delta_c = delta_c * keep_f.view(B, 1, 1)
                                ens = ens * keep_f.view(B, 1)
                                if m._latched is not None and m._latched.shape[0] == B:
                                    m._latched = m._latched * keep_f.to(m._latched.device)
                                if m.last_gate_val is not None and m.last_gate_val.shape[0] == B:
                                    m.last_gate_val = m.last_gate_val * keep_f.to(m.last_gate_val.device)

                        if (ens > ocv_cfg.ACTIVE_GATE_EPS).any():
                            item["delta_c"] = delta_c
                            item["ens"] = ens
                            kept.append(item)
                    evaluated = kept
                    if not evaluated:
                        return out

                active_deltas = [it["delta_c"] for it in evaluated]
                active_gates = [it["ens"].unsqueeze(-1) for it in evaluated]
                active_caps = [it["cap"] for it in evaluated]

                if len(active_deltas) == 1:
                    delta_total = active_deltas[0]
                elif blend_mode == "energy":
                    gate_stack = torch.stack(active_gates, dim=0)  # [K, B, T, 1]
                    delta_stack = torch.stack(active_deltas, dim=0)  # [K, B, T, d]
                    w = gate_stack / gate_stack.sum(dim=0, keepdim=True).clamp(min=1e-6)
                    delta_total = (w * delta_stack).sum(dim=0)
                elif blend_mode == "sum_capped":
                    delta_total = torch.stack(active_deltas, dim=0).sum(dim=0)
                    cap_g = max(active_caps) * global_cap_scale
                    dt_norm = delta_total.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    delta_total = delta_total * torch.clamp(cap_g / dt_norm, max=1.0)
                else:
                    # Default `nmc` (Norm-Matched Capping; legacy alias `rms` also handled here):
                    # exact single-pack identity when 1 pack fires; when >=2 packs co-fire on token (b, t),
                    # rescales sum so ||Delta_total||_2 <= c_global * max_k ||delta_k||_2!
                    delta_stack = torch.stack(active_deltas, dim=0)  # [K, B, T, d]
                    delta_sum = delta_stack.sum(dim=0)
                    max_single_norm = delta_stack.norm(dim=-1, keepdim=True).max(dim=0).values  # [B, T, 1]
                    target_ceil = torch.clamp(max_single_norm * global_cap_scale, max=max(active_caps))
                    sum_norm = delta_sum.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    delta_total = delta_sum * torch.clamp(target_ceil / sum_norm, max=1.0)

                # Single norm-preserving hypersphere retraction onto ||h||_2 (or plain additive when ablated)
                use_retract = all(it["mod"].use_angular_retraction for it in evaluated)
                h_cand = h_f + delta_total
                if use_retract:
                    h_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    h_out = (h_cand * (h_norm / h_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6))).to(h.dtype)
                else:
                    h_out = h_cand.to(h.dtype)
                return (h_out,) + out[1:] if is_tuple else h_out

            return _hook

        for l_idx, mods in sorted(by_layer.items()):
            h = adapter.layers[l_idx].block.register_forward_hook(_make_unified_hook(mods))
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

    def reset_veto_stats(self) -> None:
        for k in self._veto_counts:
            self._veto_counts[k] = {"rule1_parallel": 0, "rule2_counterfactual": 0}

    def last_veto_stats(self) -> Dict[str, Dict[str, int]]:
        return {k: dict(v) for k, v in self._veto_counts.items()}

    def set_prompt_len(self, prompt_len: Optional[int] = None) -> None:
        self.reset_state(prompt_len=prompt_len)

    def last_gate_stats(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for p in self.packs:
            vals = [
                float(m.last_gate_val.detach().float().max().item())
                for m in p.layers
                if m.last_gate_val is not None
            ]
            out[p.name] = {
                "max_s0": max(vals) if vals else 0.0,
                "mean_s0": (sum(vals) / len(vals)) if vals else 0.0,
            }
        return out

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        for p in self.packs:
            p.trigger_repulse(mask=mask)

    def __enter__(self) -> "OCVStack":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()
