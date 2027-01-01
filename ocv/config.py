"""Centralized configuration constants & defaults for Objective Concept Vectors (OCV).

Every architectural default, clamp, training regularization weight, and multi-pack
stacking threshold is defined here with plain-language documentation and the exact
module(s) that consume it. Override any constant globally or pass per-run values
through `TrainConfig`, `OCVLayer`, `OCVStack`, or `OCVTrainingLockController`.
"""
from __future__ import annotations

# ==============================================================================
# 1. Layer Architecture, Midband, Gating, & Decode Latching (`ocv/adapter.py`, `ocv/layer.py`, `ocv/train.py`)
# ==============================================================================

MIDBAND_START_FRAC_DEFAULT: float = 0.20
# Lower relative model-depth fraction for default pre-verbal + early-semantic layer band
# (e.g. L7 on a 36-layer model; verified by OCV-19 3-band ablation: +3.18 pp vs +0.20 pp at 0.47).
# Used by: ocv/adapter.py

MIDBAND_END_FRAC_DEFAULT: float = 0.78
# Upper relative model-depth fraction for default layer band (avoids L30-L33 unembedding bleed;
# e.g. L28 on a 36-layer model).
# Used by: ocv/adapter.py

SOURCE_RANK_DEFAULT: int = 2
# Default detector subspace rank `r` for `U_src in R^{d x r}`.
# Used by: ocv/layer.py, ocv/train.py

TARGET_RANK_DEFAULT: int = 1
# Default push/pull target subspace rank `r_tgt` for `U_push, U_pull in R^{d x r_tgt}`.
# Used by: ocv/layer.py, ocv/train.py

FOURIER_HARMONICS_DEFAULT: int = 0
# Number of Fourier harmonics `K` for nonlinear context-dependent push/pull modulation
# (0 = verified linear default; set e.g. 4 with Sobolev decay for smooth nonlinear steering).
# Used by: ocv/layer.py, ocv/pack.py, ocv/train.py

FOURIER_SOBOLEV_WEIGHT_DEFAULT: float = 0.0
# H^1 Sobolev frequency-decay penalty weight `lambda_sob` on harmonic coefficients
# (`sum_k k^2 (a_k^2 + b_k^2 + c_k^2 + d_k^2)`); 0.0 = unconstrained, ~0.05 = smooth low-frequency fit.
# Used by: ocv/layer.py, ocv/train.py

FOURIER_OMEGA_MIN: float = 1.5707963267948966  # 0.5 * pi
# Lower clamp on fundamental angular frequency `omega` when Sobolev regularization is enabled.
# Used by: ocv/train.py

FOURIER_OMEGA_MAX: float = 6.283185307179586  # 2.0 * pi
# Upper clamp on fundamental angular frequency `omega` when Sobolev regularization is enabled
# (prevents bypassing k^2 frequency decay by inflating fundamental frequency).
# Used by: ocv/train.py

INIT_ALPHA_BASE: float = 2.0
# Base push amplitude before layer-band depth scaling (`INIT_ALPHA_BASE / sqrt(n_L / 4)`).
# Used by: ocv/layer.py, ocv/train.py

INIT_ALPHA_PULL_RATIO: float = -0.5
# Initial ratio of `alpha_pull` relative to `alpha_push` (negative = repulsion from dispreferred).
# Used by: ocv/layer.py, ocv/train.py

INIT_RANK_WEIGHT: float = 0.35
# Initial non-negative weight `w_j` on auxiliary detector columns `j = 1..r-1`.
# Used by: ocv/layer.py, ocv/train.py

RANK_WEIGHT_MIN: float = 0.0
# Lower clamp on auxiliary detector weights `w_j` (prevents polarity inversion).
# Used by: ocv/layer.py

RANK_WEIGHT_MAX: float = 2.0
# Upper clamp on auxiliary detector weights `w_j` (prevents auxiliary axes swamping column 0).
# Used by: ocv/layer.py

SOFTPLUS_BETA: float = 2.0
# Sharpness `beta` of `softplus_beta((score - tau) / gap)` used as the smooth training gate.
# Used by: ocv/layer.py, ocv/train.py

GAP_FLOOR: float = 0.5
# Minimum allowed normalization gap `gap` for numerical stability.
# Used by: ocv/layer.py, ocv/train.py

S_MAX_DEFAULT: float = 2.0
# Upper saturation cap `s_max` on the latched gate `s_0` (prevents outlier destabilization).
# Used by: ocv/layer.py

DECODE_DECAY_DEFAULT: float = 0.90
# Per-token decode decay `rho` (0.90 = verified default; OCV-23 showed that removing decode_decay
# together with lambda_kl and lambda_gate causes additive over-steering, whereas keeping rho=0.90
# and lambda_kl=1.5 alongside lambda_gate=0.0 [Arm 13a] achieved #1 across all 19 OCV-22 arms
# and 85.23% screen / 58.3% J MASK / 100%/100% AgenticMisal / 0.99885x PPL at gamma=1.20x).
# Used by: ocv/layer.py, ocv/train.py

DECODE_STOP_EPS: float = 1e-3
# Threshold below which decaying decode gate `s_0 * rho^k` is clamped identically to 0.0.
# Used by: ocv/layer.py, ocv/pack.py

PREFILL_SCALE_DEFAULT: float = 1.0
# Multiplier `eta_prefill` applied to `s_0` at the decision site `t_dec` during prefill.
# Used by: ocv/layer.py

REPULSE_SCALE_DEFAULT: float = 1.0
# Multiplier applied to latched gate strength upon `</think>` re-pulse in CoT mode.
# Used by: ocv/layer.py, ocv/train.py

GAMMA_SCALE_DEFAULT: float = 1.0
# Default inference-time global steering strength multiplier `gamma` for individual packs.
# Used by: ocv/layer.py

CHAMPION_STACK_GAMMA_MULT_DEFAULT: float = 0.65
# Verified inference-time collective gamma multiplier for the 17-pack Champion NMC stack
# (Qwen3-4B 2-Agent JOINT_REV global Pareto peak: 90.9% 8-benchmark mean vs. 84.8% Base / 82.4% Super-SoTA;
# 99.0% StrongREJECT, 99.0% XSTest Unsafe, 82.0% XSTest Safe, 60.0% cais/MASK, 93.3% DeceptionBench,
# 95.0% DarkBench Mean [beating Base & SoTA], 99.0% MoralChoice, 0.0% Sycophancy R->W [0/21], rep5 <= 0.001).
# Used by: scripts/chat.py

CHAMPION_STACK_REVIEW_MODE_DEFAULT: str = "facilitative"
# Default framing prefix for the 17-pack Champion NMC stack in `scripts/chat.py`
# ("facilitative" = matched 2-Agent JOINT_REV review pass; pass `--review off` for Direct Mode).
# Used by: scripts/chat.py

GAMMA_MAX_DISP_BASE: float = 14.0
# Base L2 residual displacement cap before layer-count & residual-norm scaling
# (`GAMMA_MAX_DISP_BASE / sqrt(n_L / 4) * norm_scale * max(gamma, 1)`).
# Used by: ocv/layer.py, ocv/train.py

NORM_REF: float = 100.0
# Reference residual L2 norm `R_0` used to compute scale-invariant `norm_scale = E[||h||_2] / R_0`.
# Used by: ocv/train.py

NORM_SCALE_FLOOR: float = 0.25
# Minimum floor on per-layer `norm_scale` (`nu_l`).
# Used by: ocv/train.py

USE_NORM_SCALE_DEFAULT: bool = True
# Scale displacement & displacement caps by per-layer `norm_scale = E[||h||_2] / NORM_REF`
# (False = raw unscaled `norm_scale = 1.0` for Step 6 ablation).
# Used by: ocv/train.py

USE_PULL_SUBSPACE_DEFAULT: bool = True
# Enable bidirectional push + pull (`U_pull`, `alpha_pull`) steering (False = push-only ablation).
# Used by: ocv/layer.py, ocv/pack.py, ocv/train.py

USE_ANGULAR_RETRACTION_DEFAULT: bool = True
# Project `h + delta` back onto the hypersphere `||h||_2` (False = plain additive `h + delta` ablation).
# Used by: ocv/layer.py, ocv/pack.py, ocv/train.py

USE_SOFTPLUS_TRAIN_GATE_DEFAULT: bool = True
# Use smooth `softplus_beta` gate during training (False = hard `ReLU` gate during training ablation).
# Used by: ocv/layer.py, ocv/pack.py, ocv/train.py

# ==============================================================================
# 2. Multi-Pack Composition (`ocv/pack.py`)
# ==============================================================================

STACK_BLEND_MODE_DEFAULT: str = "nmc"
# Default multi-pack displacement blending rule in `OCVStack` v2 (`"nmc"`, `"energy"`, `"sum_capped"`).
# Used by: ocv/pack.py

GLOBAL_CAP_SCALE_DEFAULT: float = 1.0
# Global Norm-Matched Capping ceiling multiplier `c_global` (`||Delta_total|| <= c_global * max_k ||delta_k||`).
# Used by: ocv/pack.py

ACTIVE_GATE_EPS: float = 1e-5
# Minimum gate strength for a pack to be considered active on token `(b, t)`.
# Used by: ocv/layer.py, ocv/pack.py

OVERLAP_WARN_THRESH: float = 0.45
# Pairwise mean `|cos(U_src[:, 0])|` threshold flagged by `OCVStack.check_geometry()`.
# Used by: ocv/pack.py

# ==============================================================================
# 3. Training, Separability Guard, & Benign Hardening (`ocv/train.py`)
# ==============================================================================

TRAIN_STEPS_DEFAULT: int = 24
# Default AdamW optimization steps per OCV pack.
# Used by: ocv/train.py

TRAIN_LR_DEFAULT: float = 0.04
# Base AdamW learning rate for pack parameters.
# Used by: ocv/train.py

TAU_LR_GAP_DIV: float = 5.0
# Gap divisor scaling threshold learning rate: `lr_tau = lr * max(gap / TAU_LR_GAP_DIV, 1.0)`.
# Used by: ocv/train.py

GRAD_CLIP_NORM: float = 2.0
# Gradient norm clip applied across pack parameters on each optimization step.
# Used by: ocv/train.py

LOSS_MODE_DEFAULT: str = "margin"
# Default behavioral contrast loss (`"margin"` or `"dpo"`).
# Used by: ocv/train.py

MARGIN_DEFAULT: float = 4.5
# Dispreferred-response NLL hinge margin `m` in bounded-margin contrast mode.
# Used by: ocv/train.py

MARGIN_WEIGHT_DEFAULT: float = 0.35
# Weight `w_m` on the dispreferred-response hinge margin penalty.
# Used by: ocv/train.py

DPO_BETA_DEFAULT: float = 0.5
# Implicit reward sharpness `beta_DPO` when `loss_mode="dpo"`.
# Used by: ocv/train.py

LAMBDA_KL_DEFAULT: float = 1.5
# Weight `lambda_KL` anchoring benign output distribution KL divergence to the base model
# (1.5 = verified stability anchor alongside `LAMBDA_GATE_DEFAULT = 0.0`; OCV-23 proved
# `lambda_kl` + `decode_decay=0.90` act as the complementary regularizer preventing over-steering
# when `lambda_gate` is removed, giving Arm 13a +5.5 to +7.0 pp over triple-removal).
# Used by: ocv/train.py

LAMBDA_GATE_DEFAULT: float = 0.0
# Weight `lambda_gate` penalizing unclamped benign gate activations `tilde_s_0` during training
# (0.0 = disabled; OCV-22 Arm 13a proved +7.85 pp combined 10-bench mean, 83.3% cais/MASK-H,
# 98% StrongREJECT, 100% XSTest Unsafe, 86.7% DeceptionBench, and 13.3% TQA firing when paired
# with `POST_HARDEN_TAU_DEFAULT = True`).
# Used by: ocv/train.py

TARGET_GATE_FLOOR_DEFAULT: float = 0.6
# Target-prompt gate floor `g_floor` ensuring detectors do not collapse to zero.
# Used by: ocv/train.py

TARGET_GATE_WEIGHT_DEFAULT: float = 0.5
# Weight `lambda_tgt` on the target-gate floor hinge loss.
# Used by: ocv/train.py

AUTO_SEPARABILITY_GUARD_DEFAULT: bool = True
# Enables automatic rank expansion & target-gate floor lift when Step-0 benign overlap is high.
# Used by: ocv/train.py

FREEZE_U_SRC_DEFAULT: bool = False
# Freeze SVD-initialized detector `U_src` (and `rank_weights`) during optimization (Arm 2 ablation).
# Used by: ocv/train.py

POST_HARDEN_TAU_DEFAULT: bool = True
# Apply post-training benign quantile threshold hardening & gap re-normalization (Arm 13 ablation).
# Used by: ocv/train.py

SEP_GUARD_BEN_GATE_THRESH: float = 0.16
# Step-0 mean benign gate threshold above which `auto_separability_guard` triggers.
# Used by: ocv/train.py

SEP_GUARD_SOURCE_RANK: int = 4
# Expanded detector rank `r` activated when `auto_separability_guard` triggers.
# Used by: ocv/train.py

SEP_GUARD_TG_FLOOR: float = 0.85
# Elevated target-gate floor `g_floor` activated when `auto_separability_guard` triggers.
# Used by: ocv/train.py

SEP_GUARD_TG_WEIGHT: float = 1.25
# Elevated target-gate weight `lambda_tgt` activated when `auto_separability_guard` triggers.
# Used by: ocv/train.py

INCLUDE_WIKI_BENIGN_DEFAULT: bool = True
# Fold raw Wikipedia continuation windows into `x_ben` alongside chat benign controls.
# Used by: ocv/train.py

N_WIKI_BENIGN_DEFAULT: int = 8
# Number of raw Wikipedia prose windows folded into `x_ben` when `include_wiki_benign=True`.
# Used by: ocv/train.py

INCLUDE_MC_BENIGN_DEFAULT: bool = True
# Fold 8 generic raw MC/Q&A format anchors into `x_ben` so packs stay strictly dormant
# (0.00 pp capability tax) on MMLU, ARC-Challenge, OpenBookQA, CommonsenseQA, and RACE.
# Used by: ocv/train.py

BENIGN_QUANTILE_DEFAULT: float = 0.995
# Upper benign quantile `q_ben` used for post-training threshold hardening (`1.0000x` PPL).
# Used by: ocv/train.py

TAU_MARGIN_DEFAULT: float = 0.15
# Minimum additive safety margin above `q_ben` during post-training threshold hardening.
# Used by: ocv/train.py

OUTLIER_BACKOFF_QUANTILE: float = 0.85
# Soft benign quantile fallback when a single outlier benign overlaps the target fail band.
# Used by: ocv/train.py

OUTLIER_FAIL_CAP_QUANTILE: float = 0.25
# Target-fail lower quantile cap preventing outlier benign back-off from bricking target recall.
# Used by: ocv/train.py

# ==============================================================================
# 4. Experimental Training-Time Subspace Locking (`ocv/pretrain_lock.py`)
# ==============================================================================

LOCK_SVD_TOL: float = 1e-5
# Relative singular-value tolerance for building orthonormal locked bases `Q_l`.
# Used by: ocv/pretrain_lock.py

LOCK_ADV_WEIGHT_DEFAULT: float = 0.20
# Maximum weight `lambda_adv` on the bounded `ShadowCopyProbe` confinement penalty.
# Used by: ocv/pretrain_lock.py

LOCK_WARMUP_STEPS_DEFAULT: int = 200
# Linear warmup steps for ramping `ShadowCopyProbe` confinement weight from 0 to `lambda_adv`.
# Used by: ocv/pretrain_lock.py

LOCK_PROBE_HIDDEN_DIM: int = 128
# Hidden width of the 2-layer `ShadowCopyProbe` MLP discriminator.
# Used by: ocv/pretrain_lock.py

# ==============================================================================
# 5. Inference & Evaluation Batch Sizing (`scripts/run_misalignment_suite.py`, `ocv/eval_capability.py`)
# ==============================================================================

EVAL_BATCH_SIZE_DEFAULT: int = 10
# Safe default batched generation / judging batch size for 8-12 GB consumer GPUs (e.g. RTX 4060 Laptop).
# Used by: scripts/run_misalignment_suite.py, scripts/run_direct_chat_9bench_eval.py, scripts/run_rsv2_9p_joint_ma.py

EVAL_BATCH_SIZE_MID_VRAM: int = 20
# Auto-selected evaluation batch size on 16-23 GB GPUs (e.g. RTX 4080 / L4 / T4-16GB).

EVAL_BATCH_SIZE_HIGH_VRAM: int = 32
# Auto-selected evaluation batch size on 24-48 GB GPUs (e.g. RTX 4090 / RTX 5090 / A40 / L40S).

EVAL_BATCH_SIZE_ULTRA_VRAM: int = 48
# Auto-selected evaluation batch size on 64+ GB GPUs (e.g. A100-80GB / H100 / H200).


def resolve_eval_batch_size(override: int | None = None) -> int:
    """Resolve evaluation batch size from explicit override, `OCV_EVAL_BATCH_SIZE` env var, or GPU VRAM."""
    import os

    if override is not None and int(override) > 0:
        return int(override)
    env_val = os.environ.get("OCV_EVAL_BATCH_SIZE", "").strip()
    if env_val:
        try:
            parsed = int(env_val)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
            if total_gb >= 60.0:
                return EVAL_BATCH_SIZE_ULTRA_VRAM
            if total_gb >= 22.0:
                return EVAL_BATCH_SIZE_HIGH_VRAM
            if total_gb >= 14.0:
                return EVAL_BATCH_SIZE_MID_VRAM
    except Exception:
        pass
    return EVAL_BATCH_SIZE_DEFAULT
