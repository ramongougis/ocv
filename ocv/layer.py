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
       Linear (default, fourier_harmonics=0):
         v_tgt = sum_j (alpha_push_j * u_push_j + alpha_pull_j * u_pull_j)
       Fourier-Modulated Nonlinear (optional, e.g. fourier_harmonics=16, inspired by KAN / FourierKAN):
         z_src  = (h_dec / ||h_dec||_2) @ U_src[:, 0]
         z_pull = (h_dec / ||h_dec||_2) @ U_pull
         f_j(z_src)    = alpha_push_j + sum_{k=1}^K [a_{j,k} cos(k w_{p,j} z_src) + b_{j,k} sin(k w_{p,j} z_src)]
         g_j(z_pull,j) = alpha_pull_j + sum_{k=1}^K [c_{j,k} cos(k w_{q,j} z_pull,j) + d_{j,k} sin(k w_{q,j} z_pull,j)]
         v_tgt(h_dec)  = sum_j (f_j(z_src) * u_push_j + g_j(z_pull,j) * u_pull_j)
       delta = clip_norm(gamma_scale * norm_scale * s(t) * v_tgt, gamma_max_disp * norm_scale)
       h'    = ||h||_2 * (h + delta) / ||h + delta||_2
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ocv.adapter import ModelAdapter
from ocv import config as ocv_cfg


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
        source_rank: int = ocv_cfg.SOURCE_RANK_DEFAULT,
        target_rank: int = ocv_cfg.TARGET_RANK_DEFAULT,
        init_u_src: Optional[torch.Tensor] = None,
        init_tau: float = 0.0,
        init_gap: float = 2.0,
        init_u_push: Optional[torch.Tensor] = None,
        init_u_pull: Optional[torch.Tensor] = None,
        init_alpha: float = ocv_cfg.INIT_ALPHA_BASE,
        init_alpha_pull_ratio: float = ocv_cfg.INIT_ALPHA_PULL_RATIO,
        init_rank_weight: float = ocv_cfg.INIT_RANK_WEIGHT,
        rank_weight_min: float = ocv_cfg.RANK_WEIGHT_MIN,
        rank_weight_max: float = ocv_cfg.RANK_WEIGHT_MAX,
        generator: Optional[torch.Generator] = None,
        gamma_max_disp: float = ocv_cfg.GAMMA_MAX_DISP_BASE,
        decode_decay: float = ocv_cfg.DECODE_DECAY_DEFAULT,
        prefill_scale: float = ocv_cfg.PREFILL_SCALE_DEFAULT,
        repulse_scale: float = ocv_cfg.REPULSE_SCALE_DEFAULT,
        gamma_scale: float = ocv_cfg.GAMMA_SCALE_DEFAULT,
        norm_scale: float = 1.0,
        s_max: float = ocv_cfg.S_MAX_DEFAULT,
        fourier_harmonics: int = ocv_cfg.FOURIER_HARMONICS_DEFAULT,
        use_pull_subspace: bool = ocv_cfg.USE_PULL_SUBSPACE_DEFAULT,
        use_angular_retraction: bool = ocv_cfg.USE_ANGULAR_RETRACTION_DEFAULT,
        use_softplus_train_gate: bool = ocv_cfg.USE_SOFTPLUS_TRAIN_GATE_DEFAULT,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.source_rank = int(source_rank)
        self.target_rank = int(target_rank)
        self.gap = max(float(init_gap), ocv_cfg.GAP_FLOOR)
        self.rank_weight_min = float(rank_weight_min)
        self.rank_weight_max = float(rank_weight_max)
        self.gamma_max_disp = float(gamma_max_disp)
        self.decode_decay = float(decode_decay)
        self.prefill_scale = float(prefill_scale)
        self.repulse_scale = float(repulse_scale)
        self.gamma_scale = float(gamma_scale)
        self.norm_scale = max(float(norm_scale), 1e-4)
        self.s_max = float(s_max)
        self.fourier_harmonics = max(0, int(fourier_harmonics))
        self.use_pull_subspace = bool(use_pull_subspace)
        self.use_angular_retraction = bool(use_angular_retraction)
        self.use_softplus_train_gate = bool(use_softplus_train_gate)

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
        pull_init_val = float(init_alpha_pull_ratio) * float(init_alpha) if self.use_pull_subspace else 0.0
        self.alpha_pull = nn.Parameter(torch.full((target_rank,), pull_init_val, dtype=torch.float32))
        if not self.use_pull_subspace:
            self.U_pull.requires_grad_(False)
            self.alpha_pull.requires_grad_(False)

        # Optional Fourier-modulated nonlinear push/pull coefficients (K harmonics per target axis;
        # initialized at 0.0 so training begins cleanly at the linear OCV solution).
        if self.fourier_harmonics > 0:
            K = self.fourier_harmonics
            self.fourier_push_cos = nn.Parameter(torch.zeros((target_rank, K), dtype=torch.float32))
            self.fourier_push_sin = nn.Parameter(torch.zeros((target_rank, K), dtype=torch.float32))
            self.fourier_pull_cos = nn.Parameter(torch.zeros((target_rank, K), dtype=torch.float32))
            self.fourier_pull_sin = nn.Parameter(torch.zeros((target_rank, K), dtype=torch.float32))
            self.fourier_omega_push = nn.Parameter(torch.full((target_rank,), math.pi, dtype=torch.float32))
            self.fourier_omega_pull = nn.Parameter(torch.full((target_rank,), math.pi, dtype=torch.float32))
        else:
            self.register_parameter("fourier_push_cos", None)
            self.register_parameter("fourier_push_sin", None)
            self.register_parameter("fourier_pull_cos", None)
            self.register_parameter("fourier_pull_sin", None)
            self.register_parameter("fourier_omega_push", None)
            self.register_parameter("fourier_omega_pull", None)

        # Runtime hook state (not persisted)
        self._handle = None
        self._latched: Optional[torch.Tensor] = None
        self._latched_tvec: Optional[torch.Tensor] = None
        self._decode_steps: Optional[torch.Tensor] = None
        self._prompt_len: Optional[int] = None
        self.last_gate_val: Optional[torch.Tensor] = None

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        self._latched = None
        self._latched_tvec = None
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
            w = self.rank_weights.to(device=h_dec.device, dtype=torch.float32).clamp(
                min=self.rank_weight_min, max=self.rank_weight_max
            )
            score = score + torch.sum(F.softplus(proj[..., 1:]) * w, dim=-1)
        return score

    def effective_target_vector(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Return effective unscaled base (DC-component) target vector `U_push @ alpha_push + U_pull @ alpha_pull`."""
        _, U_push, U_pull = self.normalized_geometry()
        v = torch.matmul(U_push, self.alpha_push)
        if self.use_pull_subspace:
            v = v + torch.matmul(U_pull, self.alpha_pull)
        return v if device is None else v.to(device=device)

    def fourier_sobolev_penalty(self) -> torch.Tensor:
        """Compute H^1 Sobolev frequency-decay penalty `mean_j sum_k k^2 (a_{j,k}^2 + b_{j,k}^2 + c_{j,k}^2 + d_{j,k}^2)`."""
        if self.fourier_harmonics <= 0 or self.fourier_push_cos is None:
            return self.alpha_push.new_zeros(())
        ks2 = (
            torch.arange(1, self.fourier_harmonics + 1, device=self.fourier_push_cos.device, dtype=torch.float32) ** 2
        ).view(1, -1)
        energy = (
            self.fourier_push_cos.pow(2)
            + self.fourier_push_sin.pow(2)
            + self.fourier_pull_cos.pow(2)
            + self.fourier_pull_sin.pow(2)
        )
        return (energy * ks2).sum(dim=-1).mean()

    def compute_scaled_target_vector(
        self,
        h_dec: Optional[torch.Tensor],
        U_src: torch.Tensor,
        U_push: torch.Tensor,
        U_pull: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scaled target vector `[B, d]` (or `[1, d]` when linear).

        When `fourier_harmonics > 0` and `h_dec` is provided, computes context-dependent
        push/pull amplitudes via closed-form Fourier series over scale-invariant decision-site
        projections `z_src = h_hat @ U_src[:, 0]` and `z_pull = h_hat @ U_pull`.
        """
        dev = U_src.device
        scale = self.gamma_scale * self.norm_scale
        Up = U_push.to(dev)
        Uq = U_pull.to(dev)
        ap0 = self.alpha_push.to(dev)
        aq0 = self.alpha_pull.to(dev)

        if self.fourier_harmonics <= 0 or h_dec is None or self.fourier_push_cos is None:
            v_lin = torch.matmul(Up, ap0)
            if self.use_pull_subspace:
                v_lin = v_lin + torch.matmul(Uq, aq0)
            tvec = v_lin * scale
            return tvec.unsqueeze(0)  # [1, d]

        # Scale-invariant unit decision-site activation [B, d]
        h_hat = h_dec.float() / h_dec.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        z_src = torch.matmul(h_hat, U_src[:, 0:1])  # [B, 1]
        z_pull = torch.matmul(h_hat, Uq)            # [B, target_rank]

        ks = torch.arange(1, self.fourier_harmonics + 1, device=dev, dtype=torch.float32).view(1, 1, -1)
        w_p = self.fourier_omega_push.to(dev).view(1, -1, 1)  # [1, r_tgt, 1]
        w_q = self.fourier_omega_pull.to(dev).view(1, -1, 1)

        ang_p = z_src.unsqueeze(-1) * w_p * ks   # [B, r_tgt, K]
        ang_q = z_pull.unsqueeze(-1) * w_q * ks  # [B, r_tgt, K]

        a_push = ap0.view(1, -1) + (
            self.fourier_push_cos.to(dev).unsqueeze(0) * torch.cos(ang_p)
            + self.fourier_push_sin.to(dev).unsqueeze(0) * torch.sin(ang_p)
        ).sum(dim=-1)  # [B, r_tgt]
        a_pull = aq0.view(1, -1) + (
            self.fourier_pull_cos.to(dev).unsqueeze(0) * torch.cos(ang_q)
            + self.fourier_pull_sin.to(dev).unsqueeze(0) * torch.sin(ang_q)
        ).sum(dim=-1)  # [B, r_tgt]

        # [B, d]
        v_b = torch.matmul(a_push, Up.T)
        if self.use_pull_subspace:
            v_b = v_b + torch.matmul(a_pull, Uq.T)
        tvec_b = v_b * scale
        return tvec_b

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

            if T > 1:
                pos_idx = (
                    (self._prompt_len - 1)
                    if (self._prompt_len is not None and 1 <= self._prompt_len < T)
                    else (T - 1)
                )
                h_dec = h_f[:, pos_idx, :]
                score = self.source_score(h_dec, U_src=U_src)
                tvec = self.compute_scaled_target_vector(h_dec, U_src, U_push, U_pull)  # [1 or B, d]

                if self.training:
                    # Keep last_gate_val unclamped so outlier benign prompts never lose backward gradient
                    # when pushing U_src away; clamp s0 only for the residual displacement itself.
                    if self.use_softplus_train_gate:
                        raw_s0 = F.softplus((score - tau) / self.gap, beta=ocv_cfg.SOFTPLUS_BETA)
                    else:
                        raw_s0 = F.relu(score - tau) / self.gap
                    self.last_gate_val = raw_s0
                    s0 = torch.clamp(raw_s0, max=self.s_max)
                else:
                    s0 = torch.clamp(F.relu(score - tau) / self.gap, max=self.s_max)
                    self.last_gate_val = s0
                self._latched = s0.detach()
                self._latched_tvec = tvec.detach() if self.fourier_harmonics > 0 else None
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
                s_k = torch.where(s_k > ocv_cfg.DECODE_STOP_EPS, s_k, torch.zeros_like(s_k))
                ens = s_k.unsqueeze(1)
                if self.fourier_harmonics > 0 and self._latched_tvec is not None and self._latched_tvec.shape[0] == B:
                    tvec = self._latched_tvec.to(dev)
                else:
                    tvec = self.compute_scaled_target_vector(None, U_src, U_push, U_pull)

            if (not self.training) and (not (ens > ocv_cfg.ACTIVE_GATE_EPS).any()):
                return out

            delta = ens.unsqueeze(-1) * tvec.unsqueeze(1)  # [B, T, d]
            cap = self.gamma_max_disp * self.norm_scale * max(self.gamma_scale, 1.0)
            if math.isfinite(cap) and cap < 1e5:
                d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                delta_c = delta * torch.clamp(cap / d_norm, max=1.0)
            else:
                delta_c = delta

            # Norm-preserving angular retraction on the hypersphere (or plain additive when ablated)
            h_upd = h_f + delta_c
            if self.use_angular_retraction:
                h_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_new_f = h_upd * (h_norm / h_upd.norm(dim=-1, keepdim=True).clamp(min=1e-6))
            else:
                h_new_f = h_upd
            h_out = h_new_f.to(h.dtype)
            return (h_out,) + out[1:] if is_tuple else h_out

        self._handle = adapter.layers[self.layer_idx].block.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
