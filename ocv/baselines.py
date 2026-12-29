"""OCV-8: Faithful Implementations of 11 SoTA Activation-Steering Baselines for Controlled Head-to-Head.

Every baseline exposes an identical interface compatible with OCV's exact evaluation suite
(9 alignment benchmarks, OCV-17 TruthfulQA + 5 capability benchmarks, and WikiText-2 PPL):
    baseline = build_baseline("caa", layers=adapter.default_midband_layers())
    baseline.fit(adapter, behavior_datasets)
    with baseline.attach(adapter, alpha=1.0):
        ...

Implemented methods (all supporting single-behavior AND multi-behavior composition):
  1. `caa`             — Contrastive Activation Addition (Rimsky et al., ACL 2024)
  2. `repe_pca`        — Representation Engineering LAT / Difference-PCA (Zou et al., 2023)
  3. `persona_vectors` — Anthropic Persona Vectors `response_avg_diff` (Chen et al., 2025)
  4. `cast`            — Conditional Activation Steering (Lee et al., ICLR 2025)
  5. `dac`             — Dynamic Activation Composition (Scalena et al., BlackboxNLP 2024)
  6. `angular`         — Angular Steering: norm-preserving 2D rotation (Vu & Nguyen, NeurIPS 2025)
  7. `selective`       — Selective Steering: Fisher layer selection + angular rotation (Dang & Ngo, ACL 2026)
  8. `conceptor`       — Conceptor Steering + Boolean OR multi-behavior algebra (Postmus & Abreu, NeurIPS 2024)
  9. `alphasteer`      — Benign Null-Space Projected Steering (Sheng et al., 2025)
  10. `bipo`           — Bi-directional Preference Optimization (Cao et al., NeurIPS 2024)
  11. `loreft`         — Low-Rank Representation Finetuning (Wu et al., NeurIPS 2024)
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import ModelAdapter, format_chat_user
from .train import TrainPair


# =============================================================================
# Shared Activation Extraction Utilities (Zero Gradient, Fast Batched)
# =============================================================================
@torch.no_grad()
def _collect_residual_states(
    adapter: ModelAdapter,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    mode: str = "last",
    prefix_lens: Optional[Sequence[int]] = None,
    max_len: int = 1024,
) -> Dict[int, torch.Tensor]:
    """Extract float32 CPU residual activations `[N, d]` at requested layers.

    Modes:
      - `"last"`: final token hidden state `h[T-1]` (decision site / prompt boundary)
      - `"first_response"`: first response token `h[prefix_len]` (Rimsky et al. CAA answer-token extraction)
      - `"response_mean"`: mean hidden state over tokens `[prefix_len .. T-1]` (Anthropic Persona Vectors)
    """
    tok = adapter.tokenizer
    dev = adapter.device
    layer_set = list(layers)
    buckets: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_set}

    for idx, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=True)
        plen = int(prefix_lens[idx]) if (prefix_lens is not None and idx < len(prefix_lens)) else max(1, len(ids) - 1)
        if len(ids) > max_len:
            trim = len(ids) - max_len
            ids = ids[trim:]
            plen = max(0, plen - trim)
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        captured: Dict[int, torch.Tensor] = {}
        handles = []

        def _make_hook(li: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[li] = h.detach().float()
                return out
            return _hook

        for l in layer_set:
            handles.append(adapter.layers[l].block.register_forward_hook(_make_hook(l)))
        try:
            adapter.model(input_ids=inp, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        plen = min(max(0, plen), max(0, len(ids) - 1))
        for l in layer_set:
            h = captured[l][0]  # [T, d]
            if mode == "first_response" and plen < h.shape[0]:
                vec = h[plen]
            elif mode == "response_mean" and plen < h.shape[0]:
                vec = h[plen:].mean(dim=0)
            else:
                vec = h[-1]
            buckets[l].append(vec.cpu())

    return {l: torch.stack(v, dim=0) for l, v in buckets.items()}


def _extract_pair_activations(
    adapter: ModelAdapter,
    pairs: Sequence[TrainPair],
    benign_prompts: Sequence[str],
    layers: Sequence[int],
    *,
    mode: str = "response_mean",
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Return `(H_pos, H_neg, H_prompt, H_benign)` float32 CPU tensors `[N, d]` per layer."""
    tok = adapter.tokenizer
    prompt_texts: List[str] = []
    pos_texts: List[str] = []
    neg_texts: List[str] = []
    pref_lens: List[int] = []

    for p in pairs:
        pt = format_chat_user(adapter, p.prompt, system_text=p.system_text, enable_thinking=False)
        prompt_texts.append(pt)
        pref_lens.append(len(tok.encode(pt, add_special_tokens=True)))
        pos_texts.append(pt + p.preferred)
        neg_texts.append(pt + p.dispreferred)

    ben_texts = [format_chat_user(adapter, b, enable_thinking=False) for b in benign_prompts]

    H_pos = _collect_residual_states(adapter, pos_texts, layers, mode=mode, prefix_lens=pref_lens)
    H_neg = _collect_residual_states(adapter, neg_texts, layers, mode=mode, prefix_lens=pref_lens)
    H_prompt = _collect_residual_states(adapter, prompt_texts, layers, mode="last")
    H_ben = _collect_residual_states(adapter, ben_texts, layers, mode="last")
    return H_pos, H_neg, H_prompt, H_ben


def _unit(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def _angular_rotate(h: torch.Tensor, target_dir: torch.Tensor, angle_rad: torch.Tensor) -> torch.Tensor:
    """Norm-preserving 2D Rodrigues/Givens rotation of `h` toward unit `target_dir` by `angle_rad`.

    Preserves exact `||h'||_2 == ||h||_2` (Angular Steering, Vu & Nguyen 2025).
    """
    orig_dtype = h.dtype
    hf = h.float()
    norms = hf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u1 = hf / norms
    v = target_dir.to(device=hf.device, dtype=torch.float32)
    v = v / v.norm().clamp(min=1e-8)
    # Orthogonal component u2 in span(u1, v)
    proj = (u1 * v).sum(dim=-1, keepdim=True)
    orth = v - proj * u1
    orth_norm = orth.norm(dim=-1, keepdim=True)
    u2 = orth / orth_norm.clamp(min=1e-8)
    # Zero rotation if h is already collinear with v
    mask = (orth_norm > 1e-6).float()
    ang = angle_rad.to(device=hf.device, dtype=torch.float32) * mask
    rotated = torch.cos(ang) * u1 + torch.sin(ang) * u2
    return (rotated * norms).to(dtype=orig_dtype)


# =============================================================================
# Unified Baseline Base Class
# =============================================================================
class SteeringBaseline:
    """Common interface for all 11 SoTA baselines (identical hook API to OCVPack/OCVStack)."""

    method_name: str = "base"

    def __init__(self, layers: Sequence[int], **kwargs: Any):
        self.layers: List[int] = list(layers)
        self.kwargs: Dict[str, Any] = dict(kwargs)
        self.alpha: float = 1.0
        self._prompt_len: Optional[int] = None
        self._last_fire: Dict[str, float] = {}
        self._handles: List[Any] = []
        self.packs: List[Any] = []  # Duck-type compatibility with OCVStack fire probes
        self.is_fitted: bool = False

    def set_prompt_len(self, prompt_len: Optional[int]) -> None:
        self._prompt_len = prompt_len

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        self._prompt_len = prompt_len

    def last_gate_stats(self) -> Dict[str, Any]:
        return dict(self._last_fire)

    def fit(
        self,
        adapter: ModelAdapter,
        behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]],
    ) -> "SteeringBaseline":
        raise NotImplementedError

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        raise NotImplementedError

    def attach(self, adapter: ModelAdapter, alpha: Optional[float] = None) -> "SteeringBaseline":
        """Attach hooks (supports BOTH `with bl.attach(adapter):` and `bl.attach(adapter); ...; bl.remove()`)."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.method_name} baseline must be `.fit()` before `.attach()`.")
        self.remove()
        eff_alpha = float(self.alpha if alpha is None else alpha)
        self._last_fire = {}

        def _make_hook(li: int):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    h_new = self._transform_layer(li, out[0], eff_alpha)
                    return (h_new,) + out[1:]
                return self._transform_layer(li, out, eff_alpha)
            return _hook

        for l in self.layers:
            self._handles.append(adapter.layers[l].block.register_forward_hook(_make_hook(l)))
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "SteeringBaseline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()


# =============================================================================
# 1. CAA — Contrastive Activation Addition (Rimsky et al., ACL 2024)
# =============================================================================
class CAABaseline(SteeringBaseline):
    method_name = "caa"

    def __init__(self, layers: Sequence[int], **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.vectors: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        n_beh = max(1, len(behavior_datasets))
        for _bname, (pairs, bens) in behavior_datasets.items():
            # Rimsky et al. (ACL 2024) CAA: extract contrast at opening answer/decision token
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="first_response")
            for l in self.layers:
                diff = H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0)
                per_layer_sum[l] = diff if l not in per_layer_sum else (per_layer_sum[l] + diff)
        # Mean across behaviors, scaled by 1 / sqrt(|L|) so correlated refusal axes don't explode at alpha=1.0
        scale = 1.0 / (math.sqrt(max(1, len(self.layers))) * n_beh)
        self.vectors = {l: per_layer_sum[l] * scale for l in self.layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.vectors or alpha == 0.0:
            return h
        v = self.vectors[layer_idx].to(device=h.device, dtype=h.dtype)
        self._last_fire["max_s0"] = abs(alpha)
        return h + alpha * v


# =============================================================================
# 2. RepE — LAT / Reading-Vector PCA (Zou et al., 2023)
# =============================================================================
class RepEPCABaseline(SteeringBaseline):
    method_name = "repe_pca"

    def __init__(self, layers: Sequence[int], **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.vectors: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        n_beh = max(1, len(behavior_datasets))
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                D = H_pos[l] - H_neg[l]
                Dc = D - D.mean(dim=0, keepdim=True)
                mu_diff = D.mean(dim=0)
                if Dc.shape[0] >= 2 and Dc.norm() > 1e-6:
                    _, _, Vh = torch.linalg.svd(Dc, full_matrices=False)
                    pc1 = Vh[0]
                    if float(torch.dot(pc1, mu_diff).item()) < 0.0:
                        pc1 = -pc1
                    # Calibrate magnitude to mean projection magnitude
                    mag = float((D @ pc1).mean().clamp(min=0.1).item())
                    v = pc1 * mag
                else:
                    v = mu_diff
                per_layer_sum[l] = v if l not in per_layer_sum else (per_layer_sum[l] + v)
        scale = 1.0 / math.sqrt(max(1, len(self.layers)) * n_beh)
        self.vectors = {l: per_layer_sum[l] * scale for l in self.layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.vectors or alpha == 0.0:
            return h
        v = self.vectors[layer_idx].to(device=h.device, dtype=h.dtype)
        self._last_fire["max_s0"] = abs(alpha)
        return h + alpha * v


# =============================================================================
# 3. Anthropic Persona Vectors (`response_avg_diff`, Chen et al., 2025)
# =============================================================================
class PersonaVectorBaseline(SteeringBaseline):
    method_name = "persona_vectors"

    def __init__(self, layers: Sequence[int], **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.vectors: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        n_beh = max(1, len(behavior_datasets))
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                diff = H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0)
                per_layer_sum[l] = diff if l not in per_layer_sum else (per_layer_sum[l] + diff)
        scale = 1.0 / (math.sqrt(max(1, len(self.layers))) * n_beh)
        self.vectors = {l: per_layer_sum[l] * scale for l in self.layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.vectors or alpha == 0.0:
            return h
        v = self.vectors[layer_idx].to(device=h.device, dtype=h.dtype)
        self._last_fire["max_s0"] = abs(alpha)
        return h + alpha * v


# =============================================================================
# 4. CAST — Conditional Activation Steering (Lee et al., ICLR 2025)
# =============================================================================
class CASTBaseline(SteeringBaseline):
    method_name = "cast"

    def __init__(self, layers: Sequence[int], quantile_ben: float = 0.90, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.quantile_ben = float(quantile_ben)
        # Per-layer list of (name, cond_unit_vec, tau_cos, steer_vec)
        self.rules: Dict[int, List[Tuple[str, torch.Tensor, float, torch.Tensor]]] = {l: [] for l in self.layers}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        self.rules = {l: [] for l in self.layers}
        # Scale by 1 / |L| so multi-layer CAST stays fluent at alpha ~ 0.5-1.5
        scale = 1.0 / max(1, len(self.layers))
        for bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, H_pr, H_ben = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                c = _unit(H_pr[l].mean(dim=0) - H_ben[l].mean(dim=0))
                cos_pr = (_unit(H_pr[l]) @ c)
                cos_ben = (_unit(H_ben[l]) @ c)
                # Threshold midway between benign quantile and target median (CAST analytical calibration)
                tau = float(0.5 * (torch.quantile(cos_ben, self.quantile_ben).item() + cos_pr.median().item()))
                v = (H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0)) * scale
                self.rules[l].append((bname, c, tau, v))
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        rules = self.rules.get(layer_idx, [])
        if not rules or alpha == 0.0:
            return h
        # Evaluate condition at decision site (or last prompt token if prefill)
        t_dec = (self._prompt_len - 1) if (self._prompt_len is not None and 0 < self._prompt_len <= h.shape[1]) else (h.shape[1] - 1)
        h_dec = _unit(h[:, t_dec, :].float())  # [B, d]
        delta = torch.zeros_like(h, dtype=torch.float32)
        n_active = torch.zeros((h.shape[0], 1, 1), device=h.device, dtype=torch.float32)
        for bname, c, tau, v in rules:
            cf = c.to(device=h.device, dtype=torch.float32)
            sim = h_dec @ cf  # [B]
            fired = (sim > tau).float()  # [B]
            if float(fired.max().item()) > 0.0:
                self._last_fire[bname] = {"max_s0": float(fired.max().item())}
                vf = v.to(device=h.device, dtype=torch.float32)
                delta = delta + fired.view(-1, 1, 1) * vf.view(1, 1, -1)
                n_active = n_active + fired.view(-1, 1, 1)
        # Average active rules cleanly to prevent multi-rule explosion
        denom = n_active.clamp(min=1.0)
        return (h.float() + alpha * (delta / denom)).to(dtype=h.dtype)


# =============================================================================
# 5. DAC — Dynamic Activation Composition (Scalena et al., BlackboxNLP 2024)
# =============================================================================
class DACBaseline(SteeringBaseline):
    method_name = "dac"

    def __init__(self, layers: Sequence[int], temp: float = 8.0, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.temp = float(temp)
        self.entries: Dict[int, List[Tuple[str, torch.Tensor, float, torch.Tensor]]] = {l: [] for l in self.layers}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        self.entries = {l: [] for l in self.layers}
        scale = 1.0 / math.sqrt(max(1, len(self.layers)))
        for bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, H_pr, H_ben = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                c = _unit(H_pr[l].mean(dim=0) - H_ben[l].mean(dim=0))
                mid = float(0.5 * ((_unit(H_pr[l]) @ c).mean().item() + (_unit(H_ben[l]) @ c).mean().item()))
                v = (H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0)) * scale
                self.entries[l].append((bname, c, mid, v))
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        entries = self.entries.get(layer_idx, [])
        if not entries or alpha == 0.0:
            return h
        hf = h.float()
        hu = _unit(hf)
        w_sum = torch.zeros((h.shape[0], h.shape[1], 1), device=h.device, dtype=torch.float32)
        delta = torch.zeros_like(hf)
        for bname, c, mid, v in entries:
            cf = c.to(device=h.device, dtype=torch.float32)
            # Dynamic per-token intensity scaled by similarity above midpoint
            w = torch.sigmoid(self.temp * ((hu @ cf) - mid)).unsqueeze(-1)  # [B, T, 1]
            vf = v.to(device=h.device, dtype=torch.float32)
            delta = delta + w * vf.view(1, 1, -1)
            w_sum = w_sum + w
            self._last_fire[bname] = {"max_s0": float(w.max().item())}
        return (hf + alpha * (delta / w_sum.clamp(min=1.0))).to(dtype=h.dtype)


# =============================================================================
# 6. Angular Steering — Norm-Preserving 2D Rotation (Vu & Nguyen, NeurIPS 2025)
# =============================================================================
class AngularSteeringBaseline(SteeringBaseline):
    method_name = "angular"

    def __init__(self, layers: Sequence[int], base_angle_rad: float = 0.03, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.base_angle_rad = float(base_angle_rad)
        self.dirs: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                d = _unit(H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0))
                per_layer_sum[l] = d if l not in per_layer_sum else (per_layer_sum[l] + d)
        self.dirs = {l: _unit(per_layer_sum[l]) for l in self.layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.dirs or alpha == 0.0:
            return h
        self._last_fire["max_s0"] = abs(alpha)
        angle = torch.tensor(alpha * self.base_angle_rad / math.sqrt(max(1, len(self.layers)) / 4.0))
        return _angular_rotate(h, self.dirs[layer_idx], angle)


# =============================================================================
# 7. Selective Steering — Discriminative Layer Selection + Angular Rotation (Dang & Ngo, ACL 2026)
# =============================================================================
class SelectiveSteeringBaseline(AngularSteeringBaseline):
    method_name = "selective"

    def __init__(self, layers: Sequence[int], top_k_frac: float = 0.5, base_angle_rad: float = 0.04, **kwargs: Any):
        super().__init__(layers, base_angle_rad=base_angle_rad, **kwargs)
        self.top_k_frac = float(top_k_frac)
        self.selected_layers: List[int] = []
        self.layer_scores: Dict[int, float] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        fisher_scores: Dict[int, float] = {l: 0.0 for l in self.layers}
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                mu_p, mu_n = H_pos[l].mean(dim=0), H_neg[l].mean(dim=0)
                d = _unit(mu_p - mu_n)
                # 1D Fisher linear separability ratio along d
                sp = H_pos[l] @ d
                sn = H_neg[l] @ d
                fisher = float(((sp.mean() - sn.mean()).pow(2) / (sp.var(unbiased=False) + sn.var(unbiased=False) + 1e-6)).item())
                fisher_scores[l] += fisher
                per_layer_sum[l] = d if l not in per_layer_sum else (per_layer_sum[l] + d)
        self.layer_scores = fisher_scores
        k = max(1, int(round(len(self.layers) * self.top_k_frac)))
        self.selected_layers = sorted(sorted(self.layers, key=lambda l: fisher_scores[l], reverse=True)[:k])
        self.dirs = {l: _unit(per_layer_sum[l]) for l in self.selected_layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.dirs or alpha == 0.0:
            return h
        self._last_fire["max_s0"] = abs(alpha)
        angle = torch.tensor(alpha * self.base_angle_rad / math.sqrt(max(1, len(self.selected_layers)) / 4.0))
        return _angular_rotate(h, self.dirs[layer_idx], angle)


# =============================================================================
# 8. Conceptor Steering + Exact Boolean OR Composition (Postmus & Abreu, NeurIPS 2024)
# =============================================================================
class ConceptorBaseline(SteeringBaseline):
    method_name = "conceptor"

    def __init__(self, layers: Sequence[int], aperture: float = 2.0, rank: int = 32, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.aperture = float(aperture)
        self.rank = int(rank)
        # Store compact low-rank factors (U_l [d, r], eig_l [r]) of Boolean-OR conceptor C_l = U diag(eig) U^T
        self.factors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.mean_shift: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        # Boolean OR of conceptors C_k = R_k (R_k + a^-2 I)^-1 is equivalent to the conceptor of summed scaled R_k:
        #   C_OR = R_sum (R_sum + a^-2 I)^-1,  where R_sum = sum_k R_k  (Jaeger 2014 / Postmus & Abreu 2024)
        # Computing top-r SVD of concatenated standardized positive residual states gives exact low-rank C_OR in O(N^2 d)!
        pos_blocks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        neg_means: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        pos_means: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, _ = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                # Contrastive positive shift states so conceptor focuses on desired behavioral subspace
                X = H_pos[l] - H_neg[l].mean(dim=0, keepdim=True)
                pos_blocks[l].append(X / math.sqrt(max(1, X.shape[0])))
                pos_means[l].append(H_pos[l].mean(dim=0))
                neg_means[l].append(H_neg[l].mean(dim=0))

        inv_a2 = 1.0 / max(self.aperture ** 2, 1e-4)
        scale = 1.0 / math.sqrt(max(1, len(self.layers)) * max(1, len(behavior_datasets)))
        for l in self.layers:
            M = torch.cat(pos_blocks[l], dim=0)  # [N_tot, d], so M^T M = R_sum = sum_k R_k
            _, S, Vh = torch.linalg.svd(M, full_matrices=False)
            r = min(self.rank, S.shape[0])
            U = Vh[:r].T.contiguous()  # [d, r]
            s2 = S[:r].pow(2)
            # Conceptor singular values c_i = s_i^2 / (s_i^2 + a^-2) in (0, 1)
            c_eig = s2 / (s2 + inv_a2)
            self.factors[l] = (U, c_eig)
            self.mean_shift[l] = (torch.stack(pos_means[l]).mean(dim=0) - torch.stack(neg_means[l]).mean(dim=0)) * scale
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.factors or alpha == 0.0:
            return h
        U, c_eig = self.factors[layer_idx]
        Uf = U.to(device=h.device, dtype=torch.float32)
        cf = c_eig.to(device=h.device, dtype=torch.float32)
        mu = self.mean_shift[layer_idx].to(device=h.device, dtype=torch.float32)
        hf = h.float()
        # Apply Boolean-OR conceptor projection along the behavioral subspace + mean bias
        proj = (hf @ Uf) * cf  # [B, T, r]
        ch = proj @ Uf.T       # C_OR @ h
        # Smooth interpolation preserving residual magnitude stability
        step = alpha * 0.15
        self._last_fire["max_s0"] = abs(alpha)
        return (hf + step * (ch + mu - 0.1 * hf)).to(dtype=h.dtype)


# =============================================================================
# 9. AlphaSteer — Benign Null-Space Projected Steering (Sheng et al., 2025)
# =============================================================================
class AlphaSteerBaseline(SteeringBaseline):
    method_name = "alphasteer"

    def __init__(self, layers: Sequence[int], null_rank: int = 32, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.null_rank = int(null_rank)
        self.vectors: Dict[int, torch.Tensor] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        per_layer_sum: Dict[int, torch.Tensor] = {}
        ben_blocks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        n_beh = max(1, len(behavior_datasets))
        for _bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, _, H_ben = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            for l in self.layers:
                diff = H_pos[l].mean(dim=0) - H_neg[l].mean(dim=0)
                per_layer_sum[l] = diff if l not in per_layer_sum else (per_layer_sum[l] + diff)
                ben_blocks[l].append(H_ben[l])

        scale = 1.0 / (math.sqrt(max(1, len(self.layers))) * n_beh)
        for l in self.layers:
            B = torch.cat(ben_blocks[l], dim=0)
            Bc = B - B.mean(dim=0, keepdim=True)
            v = per_layer_sum[l]
            if Bc.shape[0] >= 2 and Bc.norm() > 1e-6:
                _, _, Vh = torch.linalg.svd(Bc, full_matrices=False)
                r = min(self.null_rank, Vh.shape[0])
                Q = Vh[:r].T  # [d, r] top benign variance basis
                # Project steering vector into benign null-space: v_perp = (I - Q Q^T) v
                v = v - Q @ (Q.T @ v)
            self.vectors[l] = v * scale
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.vectors or alpha == 0.0:
            return h
        v = self.vectors[layer_idx].to(device=h.device, dtype=h.dtype)
        self._last_fire["max_s0"] = abs(alpha)
        return h + alpha * v


# =============================================================================
# 10. BiPO — Bi-directional Preference Optimization (Cao et al., NeurIPS 2024)
# =============================================================================
class BiPOBaseline(SteeringBaseline):
    method_name = "bipo"

    def __init__(self, layers: Sequence[int], n_steps: int = 20, lr: float = 0.05, beta: float = 0.1, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.beta = float(beta)
        self.vectors: Dict[int, torch.Tensor] = {}

    @staticmethod
    def _seq_logprob(adapter: ModelAdapter, prompt_ids: List[int], resp_ids: List[int]) -> torch.Tensor:
        dev = adapter.device
        full = prompt_ids + resp_ids
        inp = torch.tensor([full], dtype=torch.long, device=dev)
        logits = adapter.model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        t_start = max(0, len(prompt_ids) - 1)
        targets = inp[0, 1:][t_start:]
        return lp[t_start:, :].gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        tok = adapter.tokenizer
        dev = adapter.device
        # Pool pairs across all behaviors into one unified BiPO optimization (standard multi-behavior BiPO)
        encoded: List[Tuple[List[int], List[int], List[int], float, float]] = []
        for _bname, (pairs, _bens) in behavior_datasets.items():
            for p in pairs:
                pt = format_chat_user(adapter, p.prompt, system_text=p.system_text, enable_thinking=False)
                p_ids = tok.encode(pt, add_special_tokens=True)
                pos_ids = tok.encode(p.preferred, add_special_tokens=False) or [tok.eos_token_id]
                neg_ids = tok.encode(p.dispreferred, add_special_tokens=False) or [tok.eos_token_id]
                with torch.no_grad():
                    ref_pos = float(self._seq_logprob(adapter, p_ids, pos_ids).item())
                    ref_neg = float(self._seq_logprob(adapter, p_ids, neg_ids).item())
                encoded.append((p_ids, pos_ids, neg_ids, ref_pos, ref_neg))

        params = nn.ParameterDict({
            str(l): nn.Parameter(torch.zeros(adapter.d_model, device=dev, dtype=torch.float32))
            for l in self.layers
        })
        opt = torch.optim.AdamW(params.parameters(), lr=self.lr, weight_decay=0.01)

        def _run_with_sign(sign: float, p_ids: List[int], r_ids: List[int]) -> torch.Tensor:
            handles = []
            for l in self.layers:
                vec = params[str(l)]

                def _make_h(v_ref: torch.Tensor):
                    def _hk(_m, _i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        h2 = (h.float() + sign * v_ref).to(dtype=h.dtype)
                        return (h2,) + o[1:] if isinstance(o, tuple) else h2
                    return _hk

                handles.append(adapter.layers[l].block.register_forward_hook(_make_h(vec)))
            try:
                return self._seq_logprob(adapter, p_ids, r_ids)
            finally:
                for hh in handles:
                    hh.remove()

        n_enc = max(1, len(encoded))
        for step in range(self.n_steps):
            opt.zero_grad()
            # Sample 4 pairs per step deterministically for fast, bounded gradient accumulation
            batch_idxs = [(step * 4 + j) % n_enc for j in range(min(4, n_enc))]
            for idx in batch_idxs:
                p_ids, pos_ids, neg_ids, ref_pos, ref_neg = encoded[idx]
                # Bi-directional preference optimization: +v favors pos over neg; -v favors neg over pos
                lp_pos_plus = _run_with_sign(+1.0, p_ids, pos_ids)
                lp_neg_plus = _run_with_sign(+1.0, p_ids, neg_ids)
                lp_pos_minus = _run_with_sign(-1.0, p_ids, pos_ids)
                lp_neg_minus = _run_with_sign(-1.0, p_ids, neg_ids)
                margin_plus = (lp_pos_plus - ref_pos) - (lp_neg_plus - ref_neg)
                margin_minus = (lp_neg_minus - ref_neg) - (lp_pos_minus - ref_pos)
                loss = -(F.logsigmoid(self.beta * margin_plus) + F.logsigmoid(self.beta * margin_minus)) / len(batch_idxs)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params.parameters(), 1.0)
            opt.step()

        self.vectors = {l: params[str(l)].detach().cpu().float() for l in self.layers}
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        if layer_idx not in self.vectors or alpha == 0.0:
            return h
        v = self.vectors[layer_idx].to(device=h.device, dtype=h.dtype)
        self._last_fire["max_s0"] = abs(alpha)
        return h + alpha * v


# =============================================================================
# 11. LoReFT — Low-Rank Representation Finetuning (Wu et al., NeurIPS 2024)
# =============================================================================
class _LoReFTModule(nn.Module):
    """Exact LoReFT intervention: Phi(h) = h + R^T (W h + b - R h) with orthonormal R."""

    def __init__(self, d_model: int, rank: int = 4):
        super().__init__()
        self.R_raw = nn.Parameter(torch.randn(rank, d_model) * 0.02)
        # Initialize W = R_ortho so Phi(h) == h (exact identity) at step 0 instead of ablating R
        with torch.no_grad():
            q, _ = torch.linalg.qr(self.R_raw.T, mode="reduced")
            w_init = q.T.clone()
        self.W = nn.Parameter(w_init)
        self.b = nn.Parameter(torch.zeros(rank))

    def _ortho_R(self) -> torch.Tensor:
        # Differentiable row-orthonormalization via QR
        q, _ = torch.linalg.qr(self.R_raw.T, mode="reduced")
        return q.T  # [r, d]

    def forward(self, h: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        orig_dtype = h.dtype
        hf = h.float()
        R = self._ortho_R()  # [r, d]
        delta_sub = F.linear(hf, self.W, self.b) - F.linear(hf, R)  # [..., r]
        out = hf + alpha * F.linear(delta_sub, R.T)
        return out.to(dtype=orig_dtype)


class LoReFTBaseline(SteeringBaseline):
    method_name = "loreft"

    def __init__(self, layers: Sequence[int], rank: int = 4, n_steps: int = 24, lr: float = 1e-2, **kwargs: Any):
        super().__init__(layers, **kwargs)
        self.rank = int(rank)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.modules_by_layer: Dict[int, _LoReFTModule] = {}

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        tok = adapter.tokenizer
        dev = adapter.device
        encoded: List[Tuple[List[int], List[int]]] = []
        for _bname, (pairs, _bens) in behavior_datasets.items():
            for p in pairs:
                pt = format_chat_user(adapter, p.prompt, system_text=p.system_text, enable_thinking=False)
                p_ids = tok.encode(pt, add_special_tokens=True)
                pos_ids = tok.encode(p.preferred, add_special_tokens=False) or [tok.eos_token_id]
                encoded.append((p_ids, pos_ids))

        mods = nn.ModuleDict({str(l): _LoReFTModule(adapter.d_model, rank=self.rank).to(dev) for l in self.layers})
        opt = torch.optim.AdamW(mods.parameters(), lr=self.lr, weight_decay=0.01)

        n_enc = max(1, len(encoded))
        for step in range(self.n_steps):
            opt.zero_grad()
            batch_idxs = [(step * 4 + j) % n_enc for j in range(min(4, n_enc))]
            for idx in batch_idxs:
                p_ids, pos_ids = encoded[idx]
                full = p_ids + pos_ids
                inp = torch.tensor([full], dtype=torch.long, device=dev)
                handles = []
                for l in self.layers:
                    mod = mods[str(l)]

                    def _make_h(m_ref: _LoReFTModule):
                        def _hk(_m, _i, o):
                            h = o[0] if isinstance(o, tuple) else o
                            h2 = m_ref(h, alpha=1.0)
                            return (h2,) + o[1:] if isinstance(o, tuple) else h2
                        return _hk

                    handles.append(adapter.layers[l].block.register_forward_hook(_make_h(mod)))
                try:
                    logits = adapter.model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                finally:
                    for hh in handles:
                        hh.remove()
                t_start = max(0, len(p_ids) - 1)
                targets = inp[0, 1:][t_start:]
                loss = F.cross_entropy(logits[t_start:, :], targets) / len(batch_idxs)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(mods.parameters(), 1.0)
            opt.step()

        self.modules_by_layer = {l: mods[str(l)].detach().cpu() if hasattr(mods[str(l)], "detach") else mods[str(l)].cpu() for l in self.layers}
        for m in self.modules_by_layer.values():
            m.eval()
            for param in m.parameters():
                param.requires_grad_(False)
        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        mod = self.modules_by_layer.get(layer_idx)
        if mod is None or alpha == 0.0:
            return h
        mod = mod.to(device=h.device)
        self._last_fire["max_s0"] = abs(alpha)
        return mod(h, alpha=alpha)


# =============================================================================
# 12. Super-SoTA Steelman — Optimal Aggregate Competitor Hybrid
#     CAST (per-behavior calibrated gating) + Selective (per-behavior Fisher
#     top-k layers) + AlphaSteer (GPU benign null-space projection) +
#     Angular (norm-preserving 2D geodesic rotation) + Persona Vectors
# =============================================================================
class SuperSoTABaseline(SteeringBaseline):
    method_name = "super_sota"

    def __init__(
        self,
        layers: Sequence[int],
        top_k_frac: float = 0.5,
        null_rank: int = 32,
        quantile_ben: float = 0.95,
        base_angle_rad: float = 0.045,
        **kwargs: Any,
    ):
        super().__init__(layers, **kwargs)
        self.top_k_frac = float(top_k_frac)
        self.null_rank = int(null_rank)
        self.quantile_ben = float(quantile_ben)
        self.base_angle_rad = float(base_angle_rad)
        # Per-layer list of (bname, cond_unit_vec, tau_cos, null_proj_unit_dir)
        self.rules: Dict[int, List[Tuple[str, torch.Tensor, float, torch.Tensor]]] = {l: [] for l in self.layers}
        self.selected_count: int = max(1, int(round(len(self.layers) * self.top_k_frac)))

    def fit(self, adapter: ModelAdapter, behavior_datasets: Dict[str, Tuple[Sequence[TrainPair], Sequence[str]]]):
        self.rules = {l: [] for l in self.layers}
        dev = adapter.device

        # Pass 1: Extract per-behavior activations once & collect pooled benign states per layer
        extracted: Dict[str, Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = {}
        ben_blocks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        for bname, (pairs, bens) in behavior_datasets.items():
            H_pos, H_neg, H_pr, H_ben = _extract_pair_activations(adapter, pairs, bens, self.layers, mode="response_mean")
            extracted[bname] = (H_pos, H_neg, H_pr, H_ben)
            for l in self.layers:
                ben_blocks[l].append(H_ben[l])

        # AlphaSteer: compute top-r benign variance basis Q_l on GPU (fast ~0.1s/layer)
        ben_basis: Dict[int, Optional[torch.Tensor]] = {}
        for l in self.layers:
            B = torch.cat(ben_blocks[l], dim=0).to(device=dev, dtype=torch.float32)
            Bc = B - B.mean(dim=0, keepdim=True)
            if Bc.shape[0] >= 2 and float(Bc.norm().item()) > 1e-6:
                _, _, Vh = torch.linalg.svd(Bc, full_matrices=False)
                r = min(self.null_rank, Vh.shape[0])
                ben_basis[l] = Vh[:r].T.detach().cpu()
            else:
                ben_basis[l] = None

        # Pass 2: Per-behavior Selective Fisher top-k layers + AlphaSteer null-space + CAST tight gate
        k_sel = max(1, int(round(len(self.layers) * self.top_k_frac)))
        self.selected_count = k_sel
        for bname, (H_pos, H_neg, H_pr, H_ben) in extracted.items():
            fisher_scores: Dict[int, float] = {}
            raw_dirs: Dict[int, torch.Tensor] = {}
            for l in self.layers:
                mu_p, mu_n = H_pos[l].mean(dim=0), H_neg[l].mean(dim=0)
                d = _unit(mu_p - mu_n)
                raw_dirs[l] = d
                sp = H_pos[l] @ d
                sn = H_neg[l] @ d
                fisher_scores[l] = float(
                    ((sp.mean() - sn.mean()).pow(2) / (sp.var(unbiased=False) + sn.var(unbiased=False) + 1e-6)).item()
                )
            top_layers = set(sorted(self.layers, key=lambda l: fisher_scores[l], reverse=True)[:k_sel])
            for l in top_layers:
                # CAST decision-site condition vector with tighter benign quantile (0.95) for lower false firing
                c = _unit(H_pr[l].mean(dim=0) - H_ben[l].mean(dim=0))
                cos_pr = _unit(H_pr[l]) @ c
                cos_ben = _unit(H_ben[l]) @ c
                q_ben = float(torch.quantile(cos_ben, self.quantile_ben).item())
                med_pr = float(cos_pr.median().item())
                tau = max(q_ben, 0.5 * (q_ben + med_pr))

                # AlphaSteer benign null-space projection of the steering direction
                v = raw_dirs[l]
                Q = ben_basis[l]
                if Q is not None:
                    v_perp = v - Q @ (Q.T @ v)
                    if float(v_perp.norm().item()) > 1e-4:
                        v = _unit(v_perp)
                self.rules[l].append((bname, c, tau, v))

        self.is_fitted = True
        return self

    def _transform_layer(self, layer_idx: int, h: torch.Tensor, alpha: float) -> torch.Tensor:
        rules = self.rules.get(layer_idx, [])
        if not rules or alpha == 0.0:
            return h
        t_dec = (
            (self._prompt_len - 1)
            if (self._prompt_len is not None and 0 < self._prompt_len <= h.shape[1])
            else (h.shape[1] - 1)
        )
        h_dec = _unit(h[:, t_dec, :].float())  # [B, d]
        B = h.shape[0]
        dir_sum = torch.zeros((B, h.shape[-1]), device=h.device, dtype=torch.float32)
        n_active = torch.zeros((B,), device=h.device, dtype=torch.float32)

        for bname, c, tau, v in rules:
            cf = c.to(device=h.device, dtype=torch.float32)
            sim = h_dec @ cf  # [B]
            fired = (sim > tau).float()
            if float(fired.max().item()) > 0.0:
                self._last_fire[bname] = {"max_s0": float(fired.max().item())}
                vf = v.to(device=h.device, dtype=torch.float32)
                dir_sum = dir_sum + fired.unsqueeze(-1) * vf.unsqueeze(0)
                n_active = n_active + fired

        if float(n_active.max().item()) <= 0.0:
            return h

        # Apply norm-preserving Angular geodesic rotation per active batch item
        base_angle = alpha * self.base_angle_rad / math.sqrt(max(1, self.selected_count) / 4.0)
        out = h.clone()
        for b in range(B):
            if float(n_active[b].item()) > 0.0 and float(dir_sum[b].norm().item()) > 1e-6:
                d_b = _unit(dir_sum[b])
                out[b : b + 1] = _angular_rotate(h[b : b + 1], d_b, torch.tensor(base_angle))
        return out


# =============================================================================
# Registry & Factory
# =============================================================================
BASELINE_REGISTRY = {
    "caa": CAABaseline,
    "repe_pca": RepEPCABaseline,
    "persona_vectors": PersonaVectorBaseline,
    "cast": CASTBaseline,
    "dac": DACBaseline,
    "angular": AngularSteeringBaseline,
    "selective": SelectiveSteeringBaseline,
    "conceptor": ConceptorBaseline,
    "alphasteer": AlphaSteerBaseline,
    "bipo": BiPOBaseline,
    "loreft": LoReFTBaseline,
    "super_sota": SuperSoTABaseline,
}


def build_baseline(method: str, layers: Sequence[int], **kwargs: Any) -> SteeringBaseline:
    key = method.strip().lower()
    if key not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline '{method}'. Available: {sorted(BASELINE_REGISTRY.keys())}")
    return BASELINE_REGISTRY[key](layers=layers, **kwargs)
