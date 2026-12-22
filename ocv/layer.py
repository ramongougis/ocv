"""Core mathematical OCVLayer: Differentiable Decision-Site Gated Residual Steering.

Mathematical formulation at decoder layer `l` with residual state `h in R^{B x T x d}`:

  1. Orthonormal Source Detector Basis `U_src in R^{d x r}` (Gram-Schmidt orthonormalized):
       p_0 = h[t_dec] @ U_src                           (projections at decision site t_dec = T_prompt - 1)
       score = p_0[:, 0] + sum_{k=1}^{r-1} w_k * softplus(p_0[:, k])

  2. Decision-Site Gate with Exact Benign Dormancy:
       eval:  s_0 = clip(ReLU(score - tau) / gap, 0, s_max)      (identically 0 below tau -> 1.0000x PPL)
       train: s_0 = clip(softplus_beta((score - tau)/gap) - c_0, 0, s_max)

  3. Exponential Decode Latch (with optional prefill scaling & `</think>` re-pulse for CoT models):
       s(t_dec) = prefill_scale * s_0
       s(t_dec + k) = s_0 * decay^k                      (clamped to 0 once < 1e-3)

  4. Factorized Push/Pull Target Displacement & Norm-Preserving Angular Retraction:
       v_tgt = sum_j (alpha_push_j * u_push_j + alpha_pull_j * u_pull_j)
       delta = clip_norm(gamma_scale * norm_scale * s(t) * v_tgt, gamma_max_disp * norm_scale)
       h'    = ||h||_2 * (h + delta) / ||h + delta||_2
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ocv.adapter import ModelAdapter


def _orthonormalize_columns(mat: torch.Tensor) -> torch.Tensor:
    """Differentiable Modified Gram-Schmidt column orthonormalization for small rank r."""
    cols = []
    for j in range(mat.shape[1]):
        v = mat[:, j]
        for q in cols:
            v = v - torch.dot(v, q) * q
        cols.append(v / v.norm().clamp(min=1e-6))
    return torch.stack(cols, dim=1)


class OCVLayer(nn.Module):
    """Differentiable per-layer Objective Concept Vector module."""

    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        *,
        source_rank: int = 2,
        target_rank: int = 1,
        init_u_src: Optional[torch.Tensor] = None,
        init_tau: float = 0.0,
        init_gap: float = 2.0,
        init_u_push: Optional[torch.Tensor] = None,
        init_u_pull: Optional[torch.Tensor] = None,
        init_alpha: float = 2.0,
        init_alpha_pull_ratio: float = -0.5,
        init_rank_weight: float = 0.35,
        generator: Optional[torch.Generator] = None,
        gamma_max_disp: float = 14.0,
        decode_decay: float = 0.90,
        prefill_scale: float = 1.0,
        repulse_scale: float = 1.0,
        gamma_scale: float = 1.0,
        norm_scale: float = 1.0,
        s_max: float = 2.0,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.source_rank = int(source_rank)
        self.target_rank = int(target_rank)
        self.gap = max(float(init_gap), 0.5)
        self.gamma_max_disp = float(gamma_max_disp)
        self.decode_decay = float(decode_decay)
        self.prefill_scale = float(prefill_scale)
        self.repulse_scale = float(repulse_scale)
        self.gamma_scale = float(gamma_scale)
        self.norm_scale = max(float(norm_scale), 1e-4)
        self.s_max = float(s_max)

        # Source detector subspace U_src [d, source_rank]
        u_src = torch.randn(d_model, source_rank, dtype=torch.float32, generator=generator) * 0.05
        if init_u_src is not None:
            u_in = init_u_src.float()
            if u_in.dim() == 1:
                u_src[:, 0] = u_in / u_in.norm().clamp(min=1e-6)
            else:
                k_in = min(source_rank, int(u_in.shape[1]))
                u_src[:, :k_in] = _orthonormalize_columns(u_in[:, :k_in])
        self.U_src = nn.Parameter(u_src)

        # Learnable secondary-rank weights
        if source_rank > 1:
            self.rank_weights = nn.Parameter(
                torch.full((source_rank - 1,), float(init_rank_weight), dtype=torch.float32)
            )
        else:
            self.register_parameter("rank_weights", None)

        self.tau = nn.Parameter(torch.tensor(float(init_tau), dtype=torch.float32))

        # Target push/pull factorized subspaces [d, target_rank]
        if init_u_push is not None:
            up = init_u_push.float().reshape(d_model, -1)
            if up.shape[1] < target_rank:
                extra = torch.randn(d_model, target_rank - up.shape[1], dtype=torch.float32, generator=generator)
                up = torch.cat([up, extra], dim=1)
            up = up[:, :target_rank]
        else:
            up = torch.randn(d_model, target_rank, dtype=torch.float32, generator=generator)

        if init_u_pull is not None:
            uq = init_u_pull.float().reshape(d_model, -1)
            if uq.shape[1] < target_rank:
                extra = torch.randn(d_model, target_rank - uq.shape[1], dtype=torch.float32, generator=generator)
                uq = torch.cat([uq, extra], dim=1)
            uq = uq[:, :target_rank]
        else:
            uq = torch.randn(d_model, target_rank, dtype=torch.float32, generator=generator)

        self.U_push = nn.Parameter(_orthonormalize_columns(up))
        self.U_pull = nn.Parameter(_orthonormalize_columns(uq))
        self.alpha_push = nn.Parameter(torch.full((target_rank,), float(init_alpha), dtype=torch.float32))
        self.alpha_pull = nn.Parameter(
            torch.full((target_rank,), float(init_alpha_pull_ratio) * float(init_alpha), dtype=torch.float32)
        )

        # Runtime hook state (not persisted)
        self._handle = None
        self._latched: Optional[torch.Tensor] = None
        self._decode_steps: Optional[torch.Tensor] = None
        self._prompt_len: Optional[int] = None
        self.last_gate_val: Optional[torch.Tensor] = None

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        self._latched = None
        self._decode_steps = None
        self._prompt_len = prompt_len
        self.last_gate_val = None

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        """Reset decode decay counter at `</think>` boundary (per-item mask supported for batched CoT)."""
        if self._latched is None:
            return
        if self._decode_steps is None:
            self._decode_steps = torch.zeros_like(self._latched)
        if mask is None:
            self._decode_steps.zero_()
            self._latched = (self._latched * self.repulse_scale).clamp(max=self.s_max * self.repulse_scale)
        else:
            m = mask.to(self._latched.device, dtype=torch.bool)
            if m.any():
                self._decode_steps = torch.where(m, torch.zeros_like(self._decode_steps), self._decode_steps)
                scaled = (self._latched * self.repulse_scale).clamp(max=self.s_max * self.repulse_scale)
                self._latched = torch.where(m, scaled, self._latched)

    def normalized_geometry(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return orthonormal `(U_src, U_push, U_pull)` on this module's device."""
        return (
            _orthonormalize_columns(self.U_src),
            _orthonormalize_columns(self.U_push),
            _orthonormalize_columns(self.U_pull),
        )

    def source_score(self, h_dec: torch.Tensor, U_src: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute scalar detector score from decision-site activations `h_dec [..., d]`."""
        U = self.normalized_geometry()[0] if U_src is None else U_src
        U = U.to(device=h_dec.device, dtype=torch.float32)
        proj = torch.matmul(h_dec.float(), U)  # [..., source_rank]
        score = proj[..., 0]
        if self.source_rank > 1 and self.rank_weights is not None:
            w = self.rank_weights.to(device=h_dec.device, dtype=torch.float32).clamp(min=0.0, max=2.0)
            score = score + torch.sum(F.softplus(proj[..., 1:]) * w, dim=-1)
        return score

    def effective_target_vector(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Return effective unscaled target vector `v_tgt = U_push @ alpha_push + U_pull @ alpha_pull`."""
        _, U_push, U_pull = self.normalized_geometry()
        v = torch.matmul(U_push, self.alpha_push) + torch.matmul(U_pull, self.alpha_pull)
        return v if device is None else v.to(device=device)

    def attach(self, adapter: ModelAdapter) -> "OCVLayer":
        self.remove()

        def _hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            B, T, _ = h.shape
            dev = h.device
            h_f = h.float()

            U_src, U_push, U_pull = self.normalized_geometry()
            U_src = U_src.to(dev)
            tau = self.tau.to(dev)
            tvec = (
                torch.matmul(U_push.to(dev), self.alpha_push.to(dev))
                + torch.matmul(U_pull.to(dev), self.alpha_pull.to(dev))
            ) * (self.gamma_scale * self.norm_scale)

            if T > 1:
                pos_idx = (
                    (self._prompt_len - 1)
                    if (self._prompt_len is not None and 1 <= self._prompt_len < T)
                    else (T - 1)
                )
                h_dec = h_f[:, pos_idx, :]
                score = self.source_score(h_dec, U_src=U_src)

                if self.training:
                    # Keep last_gate_val unclamped so outlier benign prompts never lose backward gradient
                    # when pushing U_src away; clamp s0 only for the residual displacement itself.
                    raw_s0 = F.softplus((score - tau) / self.gap, beta=2.0)
                    self.last_gate_val = raw_s0
                    s0 = torch.clamp(raw_s0, max=self.s_max)
                else:
                    s0 = torch.clamp(F.relu(score - tau) / self.gap, max=self.s_max)
                    self.last_gate_val = s0
                self._latched = s0.detach()
                self._decode_steps = torch.zeros_like(self._latched)

                ens = torch.zeros((B, T), device=dev, dtype=torch.float32)
                if self._prompt_len is not None and 1 <= self._prompt_len < T:
                    ens[:, pos_idx] = s0 * self.prefill_scale
                    n_resp = T - self._prompt_len
                    decays = self.decode_decay ** torch.arange(1, n_resp + 1, device=dev, dtype=torch.float32)
                    ens[:, self._prompt_len :] = s0.unsqueeze(1) * decays.unsqueeze(0)
                else:
                    ens[:, pos_idx] = s0 * self.prefill_scale
            else:
                if self._latched is None or self._latched.shape[0] != B:
                    return out
                if self._decode_steps is None or self._decode_steps.shape[0] != B:
                    self._decode_steps = torch.zeros_like(self._latched)
                self._decode_steps = self._decode_steps + 1.0
                s_k = self._latched.to(dev) * (self.decode_decay ** self._decode_steps.to(dev))
                s_k = torch.where(s_k > 1e-3, s_k, torch.zeros_like(s_k))
                ens = s_k.unsqueeze(1)

            if (not self.training) and (not (ens > 1e-5).any()):
                return out

            delta = ens.unsqueeze(-1) * tvec.view(1, 1, -1)
            d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cap = self.gamma_max_disp * self.norm_scale * max(self.gamma_scale, 1.0)
            delta_c = delta * torch.clamp(cap / d_norm, max=1.0)

            # Norm-preserving angular retraction on the hypersphere
            h_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            h_upd = h_f + delta_c
            h_new_f = h_upd * (h_norm / h_upd.norm(dim=-1, keepdim=True).clamp(min=1e-6))
            h_out = h_new_f.to(h.dtype)
            return (h_out,) + out[1:] if is_tuple else h_out

        self._handle = adapter.layers[self.layer_idx].block.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
