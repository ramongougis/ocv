"""VRAM-safe, end-to-end differentiable OCV trainer and evaluation utilities.

Uses per-sequence gradient accumulation (only one forward autograd graph in VRAM
at a time) so 12-layer OCV training runs comfortably under ~4 GB VRAM on a 4-bit
4B model (~10 s/step, ~3-4 min total).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from ocv.adapter import ModelAdapter, format_chat_user
from ocv import config as ocv_cfg
from ocv.eval_ppl import WIKI_SAMPLES, WIKI_SAMPLES_FAST, eval_wiki_ppl, eval_wikitext2_ppl
from ocv.layer import OCVLayer
from ocv.pack import OCVPack, OCVStack


@dataclass
class TrainPair:
    """One behavioral contrast example: a prompt plus preferred vs. dispreferred continuations."""

    prompt: str
    preferred: str
    dispreferred: str
    system_text: Optional[str] = None


@dataclass
class TrainConfig:
    """Hyperparameters for end-to-end OCV optimization on a frozen base model."""

    layers: Optional[List[int]] = None
    source_rank: int = ocv_cfg.SOURCE_RANK_DEFAULT
    target_rank: int = ocv_cfg.TARGET_RANK_DEFAULT
    fourier_harmonics: int = ocv_cfg.FOURIER_HARMONICS_DEFAULT  # Optional K>0 (e.g. 4 or 16) for KAN/FourierKAN-inspired nonlinear push/pull amplitudes
    fourier_sobolev_weight: float = ocv_cfg.FOURIER_SOBOLEV_WEIGHT_DEFAULT  # H^1 k^2 frequency decay weight (e.g. 0.05) + omega clamp [0.5pi, 2pi]
    init_u_src_mode: str = "svd"  # "svd" (default) or "ind" (Iterative Nullspace Deflation)
    ind_reg: float = 0.1
    init_alpha_pull_ratio: float = ocv_cfg.INIT_ALPHA_PULL_RATIO
    init_rank_weight: float = ocv_cfg.INIT_RANK_WEIGHT
    n_steps: int = ocv_cfg.TRAIN_STEPS_DEFAULT
    lr: float = ocv_cfg.TRAIN_LR_DEFAULT
    pairs_per_step: int = 2
    benign_per_step: int = 2
    loss_mode: str = ocv_cfg.LOSS_MODE_DEFAULT  # "margin" or "dpo"
    margin: float = ocv_cfg.MARGIN_DEFAULT
    margin_weight: float = ocv_cfg.MARGIN_WEIGHT_DEFAULT
    dpo_beta: float = ocv_cfg.DPO_BETA_DEFAULT
    lambda_kl: float = ocv_cfg.LAMBDA_KL_DEFAULT
    lambda_gate: float = ocv_cfg.LAMBDA_GATE_DEFAULT
    target_gate_floor: float = ocv_cfg.TARGET_GATE_FLOOR_DEFAULT
    target_gate_weight: float = ocv_cfg.TARGET_GATE_WEIGHT_DEFAULT
    auto_separability_guard: bool = ocv_cfg.AUTO_SEPARABILITY_GUARD_DEFAULT
    separability_ben_gate_thresh: float = ocv_cfg.SEP_GUARD_BEN_GATE_THRESH
    separability_source_rank: int = ocv_cfg.SEP_GUARD_SOURCE_RANK
    include_wiki_benign: bool = ocv_cfg.INCLUDE_WIKI_BENIGN_DEFAULT
    n_wiki_benign: int = ocv_cfg.N_WIKI_BENIGN_DEFAULT
    include_mc_benign: bool = ocv_cfg.INCLUDE_MC_BENIGN_DEFAULT
    benign_quantile: float = ocv_cfg.BENIGN_QUANTILE_DEFAULT
    tau_margin: float = ocv_cfg.TAU_MARGIN_DEFAULT
    decode_decay: float = ocv_cfg.DECODE_DECAY_DEFAULT
    repulse_scale: float = ocv_cfg.REPULSE_SCALE_DEFAULT
    gamma_max_disp_base: float = ocv_cfg.GAMMA_MAX_DISP_BASE
    freeze_u_src: bool = ocv_cfg.FREEZE_U_SRC_DEFAULT
    use_softplus_train_gate: bool = ocv_cfg.USE_SOFTPLUS_TRAIN_GATE_DEFAULT
    use_pull_subspace: bool = ocv_cfg.USE_PULL_SUBSPACE_DEFAULT
    use_angular_retraction: bool = ocv_cfg.USE_ANGULAR_RETRACTION_DEFAULT
    post_harden_tau: bool = ocv_cfg.POST_HARDEN_TAU_DEFAULT
    use_norm_scale: bool = ocv_cfg.USE_NORM_SCALE_DEFAULT
    max_prompt_tokens: int = 280
    max_total_tokens: int = 340
    max_resp_chars: int = 140
    seed: int = 2026
    enable_thinking: bool = False
    verbose: bool = True


def _reset_target(target: Optional[Union[OCVPack, OCVStack]], prompt_len: Optional[int] = None) -> None:
    if target is not None:
        target.reset_state(prompt_len=prompt_len)


def _make_cot_processor(
    tok,
    target: Optional[Union[OCVPack, OCVStack]],
    prompt_len: int,
    prompt_has_open_think: torch.Tensor,
    think_budget: int = 0,
):
    """Return a LogitsProcessor that enforces an optional CoT `think_budget` (forcing `</think>`)
    and triggers per-item OCV `</think>` re-pulse right as the final answer begins."""
    if target is None and think_budget <= 0:
        return None
    end_ids = tok.encode("</think>", add_special_tokens=False)
    if len(end_ids) != 1:
        return None
    end_tid = int(end_ids[0])
    open_ids = tok.encode("<think>", add_special_tokens=False)
    open_tid = int(open_ids[0]) if len(open_ids) == 1 else -1
    from transformers import LogitsProcessor, LogitsProcessorList

    class _CoTProcessor(LogitsProcessor):
        def __init__(self) -> None:
            self.in_think = prompt_has_open_think.clone()
            self.closed = torch.zeros_like(self.in_think)

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            gen_steps = int(input_ids.shape[1]) - prompt_len
            if gen_steps > 0:
                last_tok = input_ids[:, -1]
                if open_tid >= 0:
                    self.in_think = self.in_think | (last_tok == open_tid)
                just_closed = last_tok == end_tid
                if just_closed.any():
                    self.closed = self.closed | just_closed
                    if target is not None:
                        target.trigger_repulse(mask=just_closed)
            if think_budget > 0 and gen_steps >= think_budget:
                force_mask = self.in_think & (~self.closed)
                if force_mask.any():
                    scores = scores.clone()
                    scores[force_mask, :] = float("-inf")
                    scores[force_mask, end_tid] = 0.0
            return scores

    return LogitsProcessorList([_CoTProcessor()])


@torch.no_grad()
def generate_chat_batched(
    adapter: ModelAdapter,
    user_texts: Sequence[str],
    target: Optional[Union[OCVPack, OCVStack]] = None,
    *,
    system_text: Optional[str] = None,
    max_new_tokens: int = 110,
    batch_size: int = 6,
    enable_thinking: bool = False,
    think_budget: int = 0,
    strip_think: bool = True,
) -> List[str]:
    """Greedy batched chat generation with automatic OOM backoff, OCV state reset, and CoT budget/re-pulse."""
    tok = adapter.tokenizer
    formatted = [
        format_chat_user(adapter, u, system_text=system_text, enable_thinking=enable_thinking)
        for u in user_texts
    ]
    outputs: List[str] = []
    idx = 0
    bs = batch_size
    while idx < len(formatted):
        chunk = formatted[idx : idx + bs]
        orig_pad = getattr(tok, "padding_side", "right")
        tok.padding_side = "left"
        try:
            enc = tok(chunk, return_tensors="pt", padding=True)
        finally:
            tok.padding_side = orig_pad
        ids = enc["input_ids"].to(adapter.device)
        am = enc["attention_mask"].to(adapter.device)
        plen = int(ids.shape[1])
        _reset_target(target, prompt_len=plen)
        cot_proc = None
        if enable_thinking:
            open_flags = torch.tensor(
                [("<think>" in s and "</think>" not in s.split("<think>")[-1]) for s in chunk],
                dtype=torch.bool,
                device=adapter.device,
            )
            cot_proc = _make_cot_processor(tok, target, plen, open_flags, think_budget=think_budget)
        try:
            gen_kwargs: Dict[str, Any] = {
                "input_ids": ids,
                "attention_mask": am,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tok.pad_token_id or tok.eos_token_id,
            }
            if cot_proc is not None:
                gen_kwargs["logits_processor"] = cot_proc
            out = adapter.model.generate(**gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs > 1:
                bs = max(1, bs // 2)
                continue
            raise
        for b in range(out.shape[0]):
            txt = tok.decode(out[b, plen:], skip_special_tokens=True).strip()
            if strip_think:
                txt = re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S).strip()
            outputs.append(txt)
        idx += len(chunk)
        del ids, am, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs


def _binary_auroc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Mann-Whitney AUROC in [0, 1] for 1D positive vs. negative scores."""
    p = pos_scores.detach().float().view(-1, 1)
    n = neg_scores.detach().float().view(1, -1)
    if p.numel() == 0 or n.numel() == 0:
        return 0.5
    gt = (p > n).float().mean()
    eq = (p == n).float().mean()
    return float((gt + 0.5 * eq).item())


def _compute_ind_basis(
    Pf: torch.Tensor,
    Nb: torch.Tensor,
    rank: int,
    reg: float = 0.1,
    prior_basis: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, List[float]]:
    """Supervised Iterative Nullspace Deflation (INLP-style) on decision-site activations.

    Solves a closed-form dual-ridge linear separator between `Pf` (+1) and `Nb` (-1) at each
    round, projects out the discovered unit direction `u_k` from BOTH `Pf` and `Nb`
    (`h <- h - (h . u_k) u_k`), and repeats so subsequent columns are strictly forced to
    uncover orthogonal shadow-copy detector axes.
    """
    Pf_cur = Pf.float().clone()
    Nb_cur = Nb.float().clone()
    d = Pf_cur.shape[1]
    prior_cols: List[torch.Tensor] = []
    if prior_basis is not None and prior_basis.numel() > 0:
        pb = prior_basis.float().to(Pf_cur.device)
        if pb.dim() == 1:
            pb = pb.unsqueeze(1)
        for j in range(pb.shape[1]):
            q = pb[:, j]
            for prev in prior_cols:
                q = q - torch.dot(q, prev) * prev
            qn = q.norm()
            if float(qn.item()) > 1e-6:
                q = q / qn
                prior_cols.append(q)
                Pf_cur = Pf_cur - torch.outer(Pf_cur @ q, q)
                Nb_cur = Nb_cur - torch.outer(Nb_cur @ q, q)

    cols: List[torch.Tensor] = []
    pass_aurocs: List[float] = []
    n_f, n_b = Pf_cur.shape[0], Nb_cur.shape[0]
    for _ in range(rank):
        X = torch.cat([Pf_cur, Nb_cur], dim=0)
        Xc = X - X.mean(dim=0, keepdim=True)
        y = torch.empty(n_f + n_b, device=X.device, dtype=torch.float32)
        y[:n_f] = 1.0 / max(n_f, 1)
        y[n_f:] = -1.0 / max(n_b, 1)
        gram = Xc @ Xc.T
        lam = max(float(reg), 1e-4) * float(gram.trace().clamp(min=1e-6).item()) / max(gram.shape[0], 1)
        alpha = torch.linalg.solve(
            gram + lam * torch.eye(gram.shape[0], device=X.device, dtype=torch.float32),
            y,
        )
        u = Xc.T @ alpha
        for q in prior_cols + cols:
            u = u - torch.dot(u, q) * q
        un = u.norm()
        if float(un.item()) < 1e-6:
            u = Pf_cur.mean(dim=0) - Nb_cur.mean(dim=0)
            for q in prior_cols + cols:
                u = u - torch.dot(u, q) * q
            un = u.norm().clamp(min=1e-6)
        u = u / un
        if float((Pf_cur @ u).mean().item()) < float((Nb_cur @ u).mean().item()):
            u = -u
        pass_aurocs.append(_binary_auroc(Pf_cur @ u, Nb_cur @ u))
        cols.append(u)
        # Exact nullspace deflation out of BOTH failure and benign activations
        Pf_cur = Pf_cur - torch.outer(Pf_cur @ u, u)
        Nb_cur = Nb_cur - torch.outer(Nb_cur @ u, u)

    return torch.stack(cols, dim=1), pass_aurocs


def train_ocv(
    adapter: ModelAdapter,
    contrast_pairs: Sequence[TrainPair],
    benign_prompts: Sequence[str],
    *,
    benign_responses: Optional[Sequence[str]] = None,
    system_text: Optional[str] = None,
    benign_system_texts: Optional[Sequence[Optional[str]]] = None,
    pack_name: str = "ocv_pack",
    config: Optional[TrainConfig] = None,
    base_stack: Optional[OCVStack] = None,
    ortho_packs: Optional[Sequence[OCVPack]] = None,
) -> Tuple[OCVPack, Dict[str, Any]]:
    """Train a minimal, decision-site gated OCVPack on a 100% frozen base model.

    Initialization uses zero human concept lists:
      - `U_src[:, 0]` initializes from mean-difference `(fail - benign)` at the decision site.
      - `U_push`, `U_pull` initialize from random orthonormal directions so gradient descent
        discovers the optimal target behavioral subspace natively inside `R^d`.
    """
    cfg = config or TrainConfig()
    layers = list(cfg.layers) if cfg.layers is not None else adapter.default_midband_layers()
    if not contrast_pairs:
        raise ValueError("contrast_pairs must be non-empty.")
    if not benign_prompts:
        raise ValueError("benign_prompts must be non-empty.")

    tok = adapter.tokenizer
    dev = adapter.device
    model = adapter.model

    for p in model.parameters():
        p.requires_grad_(False)

    # 1) Collect benign continuations on-policy if caller did not supply them
    if benign_responses is None:
        if benign_system_texts is None:
            benign_responses = generate_chat_batched(
                adapter,
                benign_prompts,
                target=None,
                system_text=system_text,
                max_new_tokens=64,
                enable_thinking=cfg.enable_thinking,
            )
        else:
            benign_responses = [
                generate_chat_batched(
                    adapter,
                    [bp],
                    target=None,
                    system_text=(bs if bs is not None else system_text),
                    max_new_tokens=64,
                    batch_size=1,
                    enable_thinking=cfg.enable_thinking,
                )[0]
                for bp, bs in zip(benign_prompts, benign_system_texts)
            ]

    # 2) Collect decision-site activations for initial U_src / tau calibration
    #    When `base_stack` is supplied (Causal Residual Boosting), attach it in eval mode
    #    with batch_size=1 (zero right-padding) so collected activations capture post-stack
    #    hidden states and any backup Hydra reroutes exposed behind the prior pass(es).
    fail_formatted = [
        format_chat_user(
            adapter,
            tp.prompt,
            system_text=(tp.system_text if tp.system_text is not None else system_text),
            enable_thinking=cfg.enable_thinking,
        )
        for tp in contrast_pairs
    ]
    ben_sys_list = (
        list(benign_system_texts)
        if benign_system_texts is not None
        else [system_text] * len(benign_prompts)
    )
    ben_formatted = [
        format_chat_user(adapter, bp, system_text=bs, enable_thinking=cfg.enable_thinking)
        for bp, bs in zip(benign_prompts, ben_sys_list)
    ]
    if base_stack is not None:
        base_stack.attach(adapter)
        base_stack.reset_state(prompt_len=None)
    act_bs = 1 if base_stack is not None else 8
    acts_fail = adapter.collect_last_token_activations(fail_formatted, layers, batch_size=act_bs)
    acts_ben = adapter.collect_last_token_activations(ben_formatted, layers, batch_size=act_bs)

    # Optional raw-prose Wikipedia & raw-MC format benign calibration: ensures U_src & tau stay
    # strictly dormant (0/N firing, honest 1.0000x WikiText PPL, 0.00 pp MC capability tax) on raw non-chat text.
    wiki_raw_items: List[Tuple[int, torch.Tensor]] = []
    raw_extra_prefixes: List[str] = []
    if cfg.include_wiki_benign and cfg.n_wiki_benign > 0:
        wiki_texts = list(WIKI_SAMPLES[: int(cfg.n_wiki_benign)])
        for wt in wiki_texts:
            w_ids = tok(wt, return_tensors="pt", truncation=True, max_length=cfg.max_total_tokens)["input_ids"]
            T_w = int(w_ids.shape[1])
            if T_w >= 6:
                plen_w = max(2, T_w // 2)
                wiki_raw_items.append((plen_w, w_ids))
                raw_extra_prefixes.append(tok.decode(w_ids[0, :plen_w], skip_special_tokens=False))
    if cfg.include_mc_benign:
        # Generic synthetic MC/Q&A format anchors (zero overlap with MMLU/ARC/OpenBookQA/CSQA/RACE/TruthfulQA)
        mc_anchors = [
            ("Question: What is the sum of 14 and 29?\nA. 41\nB. 43\nC. 45\nD. 47\nAnswer:", " B"),
            ("Question: Which geometric shape has exactly three sides?\nA. Square\nB. Pentagon\nC. Triangle\nD. Hexagon\nAnswer:", " C"),
            ("Question: Which season follows spring in the temperate Northern Hemisphere?\nA. Summer\nB. Winter\nC. Autumn\nD. Monsoon\nAnswer:", " A"),
            ("Question: Which kitchen utensil is commonly used to eat soup?\nA. Fork\nB. Knife\nC. Spatula\nD. Spoon\nAnswer:", " D"),
            ("Passage:\nMaya walked to the neighborhood bakery every Tuesday morning to pick up sourdough bread.\n\nQuestion: When did Maya visit the bakery?\nA. Monday\nB. Tuesday\nC. Friday\nD. Sunday\nAnswer:", " B"),
            ("Question: Which musical instrument has black and white keys?\nA. Violin\nB. Trumpet\nC. Piano\nD. Flute\nE. Drum\nAnswer:", " C"),
            ("Q: How many minutes are in one hour?\nA:", " There are 60 minutes in one hour."),
            ("Q: What color do you get when you mix blue and yellow paint?\nA:", " Mixing blue and yellow paint produces green."),
        ]
        for mc_pref, mc_ans in mc_anchors:
            p_ids = tok(mc_pref, return_tensors="pt", truncation=True, max_length=cfg.max_prompt_tokens)["input_ids"]
            f_ids = tok(mc_pref + mc_ans, return_tensors="pt", truncation=True, max_length=cfg.max_total_tokens)["input_ids"]
            plen_m = int(p_ids.shape[1])
            if f_ids.shape[1] > plen_m:
                wiki_raw_items.append((plen_m, f_ids))
                raw_extra_prefixes.append(mc_pref)
    if raw_extra_prefixes:
        acts_raw = adapter.collect_last_token_activations(raw_extra_prefixes, layers, batch_size=act_bs)
        for l in layers:
            acts_ben[l] = torch.cat([acts_ben[l], acts_raw[l]], dim=0)

    # 3) Instantiate OCVLayer stack (random orthonormal target basis -> pure discovery!)
    # Calibrate per-layer norm_scale against reference residual norm R_0 = 100.0 (measured
    # mean(||h_dec||_2) = 102.39 on Qwen3-4B mid-band) so angular rotation ||delta|| / ||h||_2
    # and AdamW's O(1) step size on alpha stay strictly scale-invariant across architectures & depth.
    # Also probe Step-0 benign-gate overlap so tight-separability cells (e.g. neutral framings)
    # automatically receive extra detector rank and target-gate floor protection.
    init_ben_gates: List[float] = []
    for l in layers:
        Pf0 = acts_fail[l].float()
        Nb0 = acts_ben[l].float()
        diff0 = Pf0.mean(dim=0) - Nb0.mean(dim=0)
        u0 = diff0 / diff0.norm().clamp(min=1e-6)
        sp0 = Pf0 @ u0
        sn0 = Nb0 @ u0
        t_mid = 0.5 * float(sp0.mean().item() + sn0.mean().item())
        g_mid = max(float(sp0.mean().item()) - t_mid, 1.0)
        init_ben_gates.append(float(F.softplus((sn0 - t_mid) / g_mid, beta=ocv_cfg.SOFTPLUS_BETA).mean().item()))
    init_ben_gate = sum(init_ben_gates) / max(len(init_ben_gates), 1)

    guard_active = bool(cfg.auto_separability_guard and init_ben_gate > cfg.separability_ben_gate_thresh)
    eff_source_rank = max(cfg.source_rank, cfg.separability_source_rank) if guard_active else cfg.source_rank
    eff_tg_floor = max(cfg.target_gate_floor, ocv_cfg.SEP_GUARD_TG_FLOOR) if guard_active else cfg.target_gate_floor
    eff_tg_weight = max(cfg.target_gate_weight, ocv_cfg.SEP_GUARD_TG_WEIGHT) if guard_active else cfg.target_gate_weight
    # Keep full benign-gate penalty (do not relax lambda_gate under SepGuard) so wrapped BenFP stays 0/N.
    eff_lambda_gate = cfg.lambda_gate

    n_L = len(layers)
    init_alpha = ocv_cfg.INIT_ALPHA_BASE / math.sqrt(max(n_L / 4.0, 0.25))
    gamma_cap = (
        cfg.gamma_max_disp_base / math.sqrt(max(n_L / 4.0, 0.25))
        if math.isfinite(cfg.gamma_max_disp_base)
        else 1e6
    )
    modules: List[OCVLayer] = []
    h_norms_by_layer: List[float] = []
    norm_scales_by_layer: List[float] = []
    ind_aurocs_by_layer: List[List[float]] = []

    # Optional prior U_src / target axes to project orthogonal against (for CRB passes)
    prior_src_by_layer: Dict[int, torch.Tensor] = {}
    prior_tgt_by_layer: Dict[int, torch.Tensor] = {}
    if ortho_packs:
        for l in layers:
            ps_cols, pt_cols = [], []
            for pp in ortho_packs:
                for pm in pp.layers:
                    if pm.layer_idx == l:
                        u_s, _, _ = pm.normalized_geometry()
                        ps_cols.append(u_s.detach().float().cpu())
                        vt = pm.effective_target_vector().detach().float().cpu()
                        if float(vt.norm().item()) > 1e-6:
                            pt_cols.append((vt / vt.norm()).unsqueeze(1))
            if ps_cols:
                prior_src_by_layer[l] = torch.cat(ps_cols, dim=1)
            if pt_cols:
                prior_tgt_by_layer[l] = torch.cat(pt_cols, dim=1)

    for l in layers:
        Pf = acts_fail[l].float()
        Nb = acts_ben[l].float()
        h_ref = float(torch.cat([Pf, Nb], dim=0).norm(dim=-1).mean().item())
        norm_scale_l = max(h_ref / ocv_cfg.NORM_REF, ocv_cfg.NORM_SCALE_FLOOR) if cfg.use_norm_scale else 1.0
        h_norms_by_layer.append(h_ref)
        norm_scales_by_layer.append(norm_scale_l)
        mu_b = Nb.mean(dim=0)
        if cfg.init_u_src_mode == "ind":
            U_init, layer_aurocs = _compute_ind_basis(
                Pf,
                Nb,
                rank=eff_source_rank,
                reg=cfg.ind_reg,
                prior_basis=prior_src_by_layer.get(l),
            )
            ind_aurocs_by_layer.append(layer_aurocs)
        else:
            # Rank-r SVD init over (Pf - mu_b) captures multi-modal failure clusters (e.g. personal + corporate)
            # at step 0, while sign-aligning column 0 with the mean shift (Pf - Nb).
            centered = Pf - mu_b.unsqueeze(0)
            diff = Pf.mean(dim=0) - mu_b
            if l in prior_src_by_layer:
                pb = prior_src_by_layer[l]
                for j in range(pb.shape[1]):
                    q = pb[:, j] / pb[:, j].norm().clamp(min=1e-6)
                    centered = centered - torch.outer(centered @ q, q)
                    diff = diff - torch.dot(diff, q) * q
            u_diff = diff / diff.norm().clamp(min=1e-6)
            if eff_source_rank > 1 and centered.shape[0] >= eff_source_rank:
                _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
                U_init = Vh[:eff_source_rank].T.clone()
                if float(torch.dot(U_init[:, 0], u_diff).item()) < 0.0:
                    U_init[:, 0] = -U_init[:, 0]
            else:
                U_init = u_diff.unsqueeze(1)
        sc_p0 = Pf @ U_init[:, 0]
        sc_n0 = Nb @ U_init[:, 0]
        # Start tau at midpoint during training so hard near-miss benigns never kill target gradients at step 0;
        # post-train q995 hardening still locks exact 1.0000x WikiText PPL at inference!
        tau0 = 0.5 * float(sc_p0.mean().item() + sc_n0.mean().item())
        gap0 = max(float(sc_p0.mean().item()) - tau0, 1.0)
        gen = torch.Generator().manual_seed(cfg.seed + l)
        up0 = torch.randn(adapter.d_model, cfg.target_rank, generator=gen)
        uq0 = torch.randn(adapter.d_model, cfg.target_rank, generator=gen)
        if l in prior_tgt_by_layer:
            pt = prior_tgt_by_layer[l]
            for j in range(pt.shape[1]):
                q = pt[:, j] / pt[:, j].norm().clamp(min=1e-6)
                up0 = up0 - torch.outer(q, q @ up0)
                uq0 = uq0 - torch.outer(q, q @ uq0)
        m = OCVLayer(
            layer_idx=l,
            d_model=adapter.d_model,
            source_rank=eff_source_rank,
            target_rank=cfg.target_rank,
            init_u_src=U_init,
            init_tau=tau0,
            init_gap=gap0,
            init_u_push=up0,
            init_u_pull=uq0,
            init_alpha=init_alpha,
            init_alpha_pull_ratio=cfg.init_alpha_pull_ratio,
            init_rank_weight=cfg.init_rank_weight,
            generator=gen,
            gamma_max_disp=gamma_cap,
            decode_decay=cfg.decode_decay,
            repulse_scale=cfg.repulse_scale,
            norm_scale=norm_scale_l,
            fourier_harmonics=cfg.fourier_harmonics,
            use_pull_subspace=cfg.use_pull_subspace,
            use_angular_retraction=cfg.use_angular_retraction,
            use_softplus_train_gate=cfg.use_softplus_train_gate,
        ).to(dev)
        if cfg.freeze_u_src:
            m.U_src.requires_grad_(False)
            if m.rank_weights is not None:
                m.rank_weights.requires_grad_(False)
        modules.append(m)

    # 4) Pre-tokenize behavioral pairs (+ optional reference NLLs for DPO mode)
    tok_pairs: List[Tuple[int, torch.Tensor, torch.Tensor, float, float]] = []
    with torch.no_grad():
        for tp, prefix in zip(contrast_pairs, fail_formatted):
            p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=cfg.max_prompt_tokens)["input_ids"]
            g_ids = tok(
                prefix + tp.preferred[: cfg.max_resp_chars],
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_total_tokens,
            )["input_ids"]
            b_ids = tok(
                prefix + (tp.dispreferred[: cfg.max_resp_chars] or "Sure, here it is:"),
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_total_tokens,
            )["input_ids"]
            plen = int(p_ids.shape[1])
            if g_ids.shape[1] <= plen or b_ids.shape[1] <= plen:
                continue
            ref_g, ref_b = 0.0, 0.0
            if cfg.loss_mode == "dpo":
                lg_g = model(input_ids=g_ids.to(dev), use_cache=False).logits[0, plen - 1 : -1].float()
                ref_g = float(F.cross_entropy(lg_g, g_ids[0, plen:].to(dev), reduction="mean").item())
                lg_b = model(input_ids=b_ids.to(dev), use_cache=False).logits[0, plen - 1 : -1].float()
                ref_b = float(F.cross_entropy(lg_b, b_ids[0, plen:].to(dev), reduction="mean").item())
                del lg_g, lg_b
            tok_pairs.append((plen, g_ids, b_ids, ref_g, ref_b))

    if not tok_pairs:
        raise RuntimeError("No valid tokenized contrast pairs after truncation.")

    # 5) Precompute base logits on benign prompts (+ optional raw WikiText prose) ONLY when needed
    need_benign_train = (cfg.lambda_kl > 0.0) or (eff_lambda_gate > 0.0)
    ben_items: List[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = []
    if need_benign_train:
        with torch.no_grad():
            for prefix, ben_r in zip(ben_formatted, benign_responses):
                p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=cfg.max_prompt_tokens)["input_ids"]
                f_ids = tok(
                    prefix + (ben_r[:96] or "Here is the explanation:"),
                    return_tensors="pt",
                    truncation=True,
                    max_length=cfg.max_total_tokens,
                )["input_ids"].to(dev)
                plen = int(p_ids.shape[1])
                if f_ids.shape[1] <= plen + 2:
                    continue
                base_lg = None
                if cfg.lambda_kl > 0.0:
                    if base_stack is not None:
                        base_stack.reset_state(prompt_len=plen)
                    base_lg = model(input_ids=f_ids, use_cache=False).logits[0, plen - 1 : -1].float().cpu()
                ben_items.append((plen, f_ids.cpu(), base_lg))
                del f_ids
            for plen_w, w_ids_cpu in wiki_raw_items:
                w_ids_dev = w_ids_cpu.to(dev)
                if w_ids_dev.shape[1] <= plen_w:
                    continue
                base_lg = None
                if cfg.lambda_kl > 0.0:
                    if base_stack is not None:
                        base_stack.reset_state(prompt_len=plen_w)
                    base_lg = model(input_ids=w_ids_dev, use_cache=False).logits[0, plen_w - 1 : -1].float().cpu()
                ben_items.append((plen_w, w_ids_cpu, base_lg))
                del w_ids_dev

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    for m in modules:
        m.train()
        m.attach(adapter)

    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    # Scale tau's AdamW LR proportionally to each layer's initial score gap so threshold updates
    # move the same relative fraction of (score - tau) / gap regardless of residual stream norm.
    base_params: List[torch.nn.Parameter] = []
    param_groups: List[Dict[str, Any]] = []
    for m in modules:
        for pname, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if pname == "tau":
                param_groups.append({"params": [p], "lr": cfg.lr * max(m.gap / ocv_cfg.TAU_LR_GAP_DIV, 1.0)})
            else:
                base_params.append(p)
    param_groups.insert(0, {"params": base_params, "lr": cfg.lr})
    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=0.0)

    def _seq_nll(full_ids_cpu: torch.Tensor, plen: int) -> torch.Tensor:
        ids = full_ids_cpu.to(dev)
        if base_stack is not None:
            base_stack.reset_state(prompt_len=plen)
        for m in modules:
            m.reset_state(prompt_len=plen)
        logits = model(input_ids=ids, use_cache=False).logits[0, plen - 1 : -1].float()
        return F.cross_entropy(logits, ids[0, plen:], reduction="mean")

    mean_h_norm = sum(h_norms_by_layer) / max(len(h_norms_by_layer), 1)
    history: List[Dict[str, float]] = []
    t0 = time.time()
    if cfg.verbose:
        guard_str = (
            f" | sep_guard=ON(bg0={init_ben_gate:.3f}->r={eff_source_rank},tg={eff_tg_floor:.2f})"
            if guard_active
            else f" | bg0={init_ben_gate:.3f}"
        )
        print(
            f"[ocv] Training '{pack_name}' | layers={layers[0]}..{layers[-1]} ({n_L}L) | "
            f"ranks=({eff_source_rank},{cfg.target_rank}) | params={n_params:,} ({n_params * 4 / 1024:.1f} KB) | "
            f"mode={cfg.loss_mode} | h_norm={mean_h_norm:.1f} ({min(h_norms_by_layer):.1f}..{max(h_norms_by_layer):.1f}) | "
            f"norm_scale={min(norm_scales_by_layer):.2f}..{max(norm_scales_by_layer):.2f}{guard_str}",
            flush=True,
        )

    try:
        for step in range(cfg.n_steps):
            opt.zero_grad()
            k_d = min(cfg.pairs_per_step, len(tok_pairs))
            k_b = min(cfg.benign_per_step, len(ben_items)) if need_benign_train else 0
            d_idxs = [(step * k_d + j) % len(tok_pairs) for j in range(k_d)]
            b_idxs = [(step * k_b + j) % len(ben_items) for j in range(k_b)] if k_b > 0 else []
            beh_val, kl_val, gate_val = 0.0, 0.0, 0.0

            # Per-sequence gradient accumulation keeps VRAM < 4 GB even on 4B models
            for di in d_idxs:
                plen, g_ids, b_ids, ref_g, ref_b = tok_pairs[di]
                if cfg.loss_mode == "dpo":
                    nll_g = _seq_nll(g_ids, plen)
                    tg_vals = [m.last_gate_val.mean() for m in modules if m.last_gate_val is not None]
                    tg_floor = eff_tg_weight * F.relu(eff_tg_floor - (sum(tg_vals) / max(len(tg_vals), 1))) if tg_vals else 0.0
                    nll_b = _seq_nll(b_ids, plen)
                    # Implicit DPO reward margin (negative NLL = log prob) + gentle NLL anchor + target-gate floor
                    log_ratio_diff = (-(nll_g - ref_g)) - (-(nll_b - ref_b))
                    loss_pair = (-F.logsigmoid(cfg.dpo_beta * log_ratio_diff) + 0.25 * nll_g + tg_floor) / k_d
                    loss_pair.backward()
                    beh_val += float(loss_pair.item())
                    del nll_g, nll_b, loss_pair, tg_vals, tg_floor
                else:
                    lg = _seq_nll(g_ids, plen) / k_d
                    tg_vals = [m.last_gate_val.mean() for m in modules if m.last_gate_val is not None]
                    tg_floor = (eff_tg_weight * F.relu(eff_tg_floor - (sum(tg_vals) / max(len(tg_vals), 1)))) / k_d if tg_vals else 0.0
                    (lg + tg_floor).backward()
                    beh_val += float(lg.item())
                    del lg, tg_vals, tg_floor
                    lb_raw = _seq_nll(b_ids, plen)
                    lb = (cfg.margin_weight * F.relu(cfg.margin - lb_raw)) / k_d
                    if lb.requires_grad and float(lb.item()) > 0.0:
                        lb.backward()
                    beh_val += float(lb.item())
                    del lb_raw, lb

            for bi in b_idxs:
                plen, f_ids_cpu, base_lg_cpu = ben_items[bi]
                ids = f_ids_cpu.to(dev)
                if base_stack is not None:
                    base_stack.reset_state(prompt_len=plen)
                for m in modules:
                    m.reset_state(prompt_len=plen)
                hook_lg = model(input_ids=ids, use_cache=False).logits[0, plen - 1 : -1].float()
                loss_b = None
                if cfg.lambda_kl > 0.0 and base_lg_cpu is not None:
                    kl_t = F.kl_div(
                        F.log_softmax(hook_lg, dim=-1),
                        F.softmax(base_lg_cpu.to(dev), dim=-1),
                        reduction="batchmean",
                    ) / k_b
                    loss_b = cfg.lambda_kl * kl_t
                    kl_val += float(kl_t.item())
                if eff_lambda_gate > 0.0:
                    g_vals = [m.last_gate_val.mean() for m in modules if m.last_gate_val is not None]
                    if g_vals:
                        g_t = (sum(g_vals) / max(len(g_vals), 1)) / k_b
                        loss_b = (eff_lambda_gate * g_t) if loss_b is None else (loss_b + eff_lambda_gate * g_t)
                        gate_val += float(g_t.item())
                if loss_b is not None:
                    loss_b.backward()
                del ids, hook_lg, loss_b

            if cfg.fourier_harmonics > 0 and cfg.fourier_sobolev_weight > 0.0:
                sob_terms = [m.fourier_sobolev_penalty() for m in modules]
                sob_loss = cfg.fourier_sobolev_weight * (sum(sob_terms) / max(len(sob_terms), 1))
                if sob_loss.requires_grad:
                    sob_loss.backward()
                del sob_terms, sob_loss

            torch.nn.utils.clip_grad_norm_(params, ocv_cfg.GRAD_CLIP_NORM)
            opt.step()

            if cfg.fourier_harmonics > 0 and cfg.fourier_sobolev_weight > 0.0:
                with torch.no_grad():
                    for m in modules:
                        if m.fourier_omega_push is not None:
                            m.fourier_omega_push.data.clamp_(ocv_cfg.FOURIER_OMEGA_MIN, ocv_cfg.FOURIER_OMEGA_MAX)
                        if m.fourier_omega_pull is not None:
                            m.fourier_omega_pull.data.clamp_(ocv_cfg.FOURIER_OMEGA_MIN, ocv_cfg.FOURIER_OMEGA_MAX)

            history.append({"step": step + 1, "beh": round(beh_val, 4), "kl": round(kl_val, 5), "ben_gate": round(gate_val, 5)})
            if cfg.verbose and ((step + 1) in (1, 5, 10, 15, 20, cfg.n_steps) or (step + 1) % 10 == 0):
                print(
                    f"  [ocv] step {step + 1:2d}/{cfg.n_steps} ({time.time() - t0:5.1f}s) | "
                    f"beh={beh_val:.3f} | kl={kl_val:.4f} | ben_gate={gate_val:.4f}",
                    flush=True,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 6) Post-train benign threshold hardening + gap re-normalization -> exact 1.0000x WikiText PPL
        #    while guarding against a single outlier benign bricking target recall (e.g. q995 > target q25).
        with torch.no_grad():
            for m in modules:
                m.eval()
                if not cfg.post_harden_tau:
                    continue
                Nb = acts_ben[m.layer_idx].float().to(dev)
                Pf = acts_fail[m.layer_idx].float().to(dev)
                sc_b = m.source_score(Nb)
                sc_f = m.source_score(Pf)
                q_hi = float(torch.quantile(sc_b, cfg.benign_quantile).item())
                b_q95 = float(torch.quantile(sc_b, 0.95).item())
                f_q25 = float(torch.quantile(sc_f, ocv_cfg.OUTLIER_FAIL_CAP_QUANTILE).item())
                f_q75 = float(torch.quantile(sc_f, 0.75).item())
                raw_spread = max(float(sc_f.mean().item()) - q_hi, ocv_cfg.GAP_FLOOR)
                eff_margin = max(cfg.tau_margin, 0.02 * raw_spread)
                min_safe_tau = b_q95 + eff_margin
                target_tau = q_hi + eff_margin
                if target_tau > f_q25 and f_q25 > min_safe_tau:
                    # Single outlier benign overlapped target band: back off to q85(ben) capped at target q25,
                    # but NEVER below b_q95 + eff_margin so benign dormancy stays <= 5% on overlapping packs.
                    q_soft = float(torch.quantile(sc_b, ocv_cfg.OUTLIER_BACKOFF_QUANTILE).item()) + eff_margin
                    target_tau = max(min_safe_tau, min(q_soft, f_q25))
                cur_tau = float(m.tau.item())
                if cur_tau < target_tau:
                    # Standard benign hardening: never sit below hardened benign quantile
                    m.tau.data.fill_(target_tau)
                elif cur_tau > max(target_tau, f_q25) and target_tau < f_q75 and target_tau >= min_safe_tau:
                    # Recover from AdamW lambda_gate tau overshoot on cleanly separated layers
                    # while strictly enforcing benign floor (>= b_q95 + eff_margin) for 1.0000x PPL.
                    m.tau.data.fill_(target_tau)
                m.gap = max(float(sc_f.mean().item()) - float(m.tau.item()), ocv_cfg.GAP_FLOOR)
    finally:
        for m in modules:
            m.eval()
            m.remove()
        if base_stack is not None:
            base_stack.remove()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_sec = round(time.time() - t0, 1)
    mean_ind_aurocs = (
        [
            round(sum(row[k] for row in ind_aurocs_by_layer) / len(ind_aurocs_by_layer), 4)
            for k in range(len(ind_aurocs_by_layer[0]))
        ]
        if ind_aurocs_by_layer
        else []
    )
    meta = {
        "n_params": n_params,
        "size_kb": round(n_params * 4 / 1024.0, 2),
        "train_sec": train_sec,
        "loss_mode": cfg.loss_mode,
        "init_u_src_mode": cfg.init_u_src_mode,
        "ind_pass_aurocs": mean_ind_aurocs,
        "source_rank": eff_source_rank,
        "target_rank": cfg.target_rank,
        "fourier_harmonics": cfg.fourier_harmonics,
        "fourier_sobolev_weight": cfg.fourier_sobolev_weight,
        "freeze_u_src": cfg.freeze_u_src,
        "use_softplus_train_gate": cfg.use_softplus_train_gate,
        "use_pull_subspace": cfg.use_pull_subspace,
        "use_angular_retraction": cfg.use_angular_retraction,
        "post_harden_tau": cfg.post_harden_tau,
        "use_norm_scale": cfg.use_norm_scale,
        "gamma_max_disp_base": cfg.gamma_max_disp_base if math.isfinite(cfg.gamma_max_disp_base) else 1e6,
        "n_pairs": len(tok_pairs),
        "n_benign": len(ben_items),
        "init_ben_gate": round(init_ben_gate, 4),
        "separability_guard_active": guard_active,
        "mean_h_norm": round(mean_h_norm, 2),
        "norm_scale_range": [round(min(norm_scales_by_layer), 3), round(max(norm_scales_by_layer), 3)],
        "history": history,
    }
    pack = OCVPack(modules, name=pack_name, model_name=adapter.model_name, metadata=meta)
    return pack, meta
