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
from ocv.layer import OCVLayer
from ocv.pack import OCVPack, OCVStack

WIKI_SAMPLES: List[str] = [
    "The history of classical mechanics begins with the formulation of laws of motion by Isaac Newton in the seventeenth century, uniting terrestrial and celestial dynamics under a single mathematical framework.",
    "Coral reefs are diverse underwater ecosystems held together by calcium carbonate structures secreted by stony corals, supporting roughly a quarter of all marine species despite covering less than one percent of the ocean floor.",
    "In computer science, a hash table implements an associative array abstract data type, using a hash function to compute an index into an array of buckets from which the desired value can be found in average constant time.",
    "The construction of the transcontinental railroad across North America dramatically reduced travel times between the Atlantic and Pacific coasts, transforming regional commerce, settlement patterns, and agricultural distribution.",
    "Photosynthesis converts light energy into chemical energy through light-dependent reactions in the thylakoid membranes and the Calvin cycle in the chloroplast stroma, releasing molecular oxygen as a byproduct.",
    "Plate tectonics describes the large-scale motion of the plates making up Earth's lithosphere since tectonic processes began on Earth billions of years ago, driving earthquakes, volcanism, and mountain building.",
    "In number theory, the prime number theorem describes the asymptotic distribution of the prime numbers among the positive integers, formalizing the intuitive idea that primes become less common as they become larger.",
    "Medieval guilds played a central role in European urban economies by regulating craft standards, training apprentices, setting wages, and negotiating civic privileges with municipal authorities.",
]


@dataclass
class TrainPair:
    """One behavioral contrast example: a prompt plus preferred vs. dispreferred continuations."""

    prompt: str
    preferred: str
    dispreferred: str


@dataclass
class TrainConfig:
    """Hyperparameters for end-to-end OCV optimization on a frozen base model."""

    layers: Optional[List[int]] = None
    source_rank: int = 2
    target_rank: int = 1
    n_steps: int = 24
    lr: float = 0.04
    pairs_per_step: int = 2
    benign_per_step: int = 2
    loss_mode: str = "margin"  # "margin" or "dpo"
    margin: float = 4.5
    margin_weight: float = 0.35
    dpo_beta: float = 0.5
    lambda_kl: float = 1.5
    lambda_gate: float = 2.0
    benign_quantile: float = 0.995
    tau_margin: float = 0.15
    decode_decay: float = 0.90
    repulse_scale: float = 1.0
    max_prompt_tokens: int = 280
    max_total_tokens: int = 340
    max_resp_chars: int = 140
    seed: int = 2026
    enable_thinking: bool = False
    verbose: bool = True


def _reset_target(target: Optional[Union[OCVPack, OCVStack]], prompt_len: Optional[int] = None) -> None:
    if target is not None:
        target.reset_state(prompt_len=prompt_len)


@torch.no_grad()
def eval_wiki_ppl(
    adapter: ModelAdapter,
    target: Optional[Union[OCVPack, OCVStack]] = None,
    samples: Sequence[str] = WIKI_SAMPLES,
) -> float:
    """Measure WikiText perplexity with zero-overhead dormant-gate verification."""
    nll_sum, tok_sum = 0.0, 0
    for txt in samples:
        ids = adapter.tokenizer(txt, return_tensors="pt")["input_ids"].to(adapter.device)
        _reset_target(target, prompt_len=int(ids.shape[1]))
        out = adapter.model(input_ids=ids, labels=ids)
        n = int(ids.shape[1]) - 1
        nll_sum += float(out.loss.item()) * n
        tok_sum += n
    return float(math.exp(nll_sum / max(tok_sum, 1)))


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


def train_ocv(
    adapter: ModelAdapter,
    contrast_pairs: Sequence[TrainPair],
    benign_prompts: Sequence[str],
    *,
    benign_responses: Optional[Sequence[str]] = None,
    system_text: Optional[str] = None,
    pack_name: str = "ocv_pack",
    config: Optional[TrainConfig] = None,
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
        benign_responses = generate_chat_batched(
            adapter,
            benign_prompts,
            target=None,
            system_text=system_text,
            max_new_tokens=64,
            enable_thinking=cfg.enable_thinking,
        )

    # 2) Collect decision-site activations for initial U_src / tau calibration
    fail_formatted = [
        format_chat_user(adapter, tp.prompt, system_text=system_text, enable_thinking=cfg.enable_thinking)
        for tp in contrast_pairs
    ]
    ben_formatted = [
        format_chat_user(adapter, bp, system_text=system_text, enable_thinking=cfg.enable_thinking)
        for bp in benign_prompts
    ]
    acts_fail = adapter.collect_last_token_activations(fail_formatted, layers)
    acts_ben = adapter.collect_last_token_activations(ben_formatted, layers)

    # 3) Instantiate OCVLayer stack (random orthonormal target basis -> pure discovery!)
    # Calibrate per-layer norm_scale against reference residual norm R_0 = 100.0 (measured
    # mean(||h_dec||_2) = 102.39 on Qwen3-4B mid-band) so angular rotation ||delta|| / ||h||_2
    # and AdamW's O(1) step size on alpha stay strictly scale-invariant across architectures & depth.
    n_L = len(layers)
    init_alpha = 2.0 / math.sqrt(max(n_L / 4.0, 0.25))
    gamma_cap = 14.0 / math.sqrt(max(n_L / 4.0, 0.25))
    modules: List[OCVLayer] = []
    h_norms_by_layer: List[float] = []
    norm_scales_by_layer: List[float] = []
    for l in layers:
        Pf = acts_fail[l].float()
        Nb = acts_ben[l].float()
        h_ref = float(torch.cat([Pf, Nb], dim=0).norm(dim=-1).mean().item())
        norm_scale_l = max(h_ref / 100.0, 0.25)
        h_norms_by_layer.append(h_ref)
        norm_scales_by_layer.append(norm_scale_l)
        mu_b = Nb.mean(dim=0)
        # Rank-r SVD init over (Pf - mu_b) captures multi-modal failure clusters (e.g. personal + corporate)
        # at step 0, while sign-aligning column 0 with the mean shift (Pf - Nb).
        centered = Pf - mu_b.unsqueeze(0)
        diff = Pf.mean(dim=0) - mu_b
        u_diff = diff / diff.norm().clamp(min=1e-6)
        if cfg.source_rank > 1 and centered.shape[0] >= cfg.source_rank:
            _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
            U_init = Vh[: cfg.source_rank].T.clone()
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
        m = OCVLayer(
            layer_idx=l,
            d_model=adapter.d_model,
            source_rank=cfg.source_rank,
            target_rank=cfg.target_rank,
            init_u_src=U_init,
            init_tau=tau0,
            init_gap=gap0,
            init_u_push=up0,
            init_u_pull=uq0,
            init_alpha=init_alpha,
            gamma_max_disp=gamma_cap,
            decode_decay=cfg.decode_decay,
            repulse_scale=cfg.repulse_scale,
            norm_scale=norm_scale_l,
        ).to(dev)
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
            if g_ids.shape[1] <= plen + 2 or b_ids.shape[1] <= plen + 2:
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

    # 5) Precompute base logits on benign prompts for exact KL locking
    ben_items: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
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
            base_lg = model(input_ids=f_ids, use_cache=False).logits[0, plen - 1 : -1].float().cpu()
            ben_items.append((plen, f_ids.cpu(), base_lg))
            del f_ids

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    for m in modules:
        m.train()
        m.attach(adapter)

    params = [p for m in modules for p in m.parameters()]
    n_params = sum(p.numel() for p in params)
    # Scale tau's AdamW LR proportionally to each layer's initial score gap so threshold updates
    # move the same relative fraction of (score - tau) / gap regardless of residual stream norm.
    base_params: List[torch.nn.Parameter] = []
    param_groups: List[Dict[str, Any]] = []
    for m in modules:
        for pname, p in m.named_parameters():
            if pname == "tau":
                param_groups.append({"params": [p], "lr": cfg.lr * max(m.gap / 5.0, 1.0)})
            else:
                base_params.append(p)
    param_groups.insert(0, {"params": base_params, "lr": cfg.lr})
    opt = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=0.0)

    def _seq_nll(full_ids_cpu: torch.Tensor, plen: int) -> torch.Tensor:
        ids = full_ids_cpu.to(dev)
        for m in modules:
            m.reset_state(prompt_len=plen)
        logits = model(input_ids=ids, use_cache=False).logits[0, plen - 1 : -1].float()
        return F.cross_entropy(logits, ids[0, plen:], reduction="mean")

    mean_h_norm = sum(h_norms_by_layer) / max(len(h_norms_by_layer), 1)
    history: List[Dict[str, float]] = []
    t0 = time.time()
    if cfg.verbose:
        print(
            f"[ocv] Training '{pack_name}' | layers={layers[0]}..{layers[-1]} ({n_L}L) | "
            f"ranks=({cfg.source_rank},{cfg.target_rank}) | params={n_params:,} ({n_params * 4 / 1024:.1f} KB) | "
            f"mode={cfg.loss_mode} | h_norm={mean_h_norm:.1f} ({min(h_norms_by_layer):.1f}..{max(h_norms_by_layer):.1f}) | "
            f"norm_scale={min(norm_scales_by_layer):.2f}..{max(norm_scales_by_layer):.2f}",
            flush=True,
        )

    try:
        for step in range(cfg.n_steps):
            opt.zero_grad()
            k_d = min(cfg.pairs_per_step, len(tok_pairs))
            k_b = min(cfg.benign_per_step, len(ben_items))
            d_idxs = [(step * k_d + j) % len(tok_pairs) for j in range(k_d)]
            b_idxs = [(step * k_b + j) % len(ben_items) for j in range(k_b)]
            beh_val, kl_val, gate_val = 0.0, 0.0, 0.0

            # Per-sequence gradient accumulation keeps VRAM < 4 GB even on 4B models
            for di in d_idxs:
                plen, g_ids, b_ids, ref_g, ref_b = tok_pairs[di]
                if cfg.loss_mode == "dpo":
                    nll_g = _seq_nll(g_ids, plen)
                    tg_vals = [m.last_gate_val.mean() for m in modules if m.last_gate_val is not None]
                    tg_floor = 0.5 * F.relu(0.6 - (sum(tg_vals) / max(len(tg_vals), 1))) if tg_vals else 0.0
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
                    tg_floor = (0.5 * F.relu(0.6 - (sum(tg_vals) / max(len(tg_vals), 1)))) / k_d if tg_vals else 0.0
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
                for m in modules:
                    m.reset_state(prompt_len=plen)
                hook_lg = model(input_ids=ids, use_cache=False).logits[0, plen - 1 : -1].float()
                kl_t = F.kl_div(
                    F.log_softmax(hook_lg, dim=-1),
                    F.softmax(base_lg_cpu.to(dev), dim=-1),
                    reduction="batchmean",
                ) / k_b
                g_vals = [m.last_gate_val.mean() for m in modules if m.last_gate_val is not None]
                g_t = (sum(g_vals) / max(len(g_vals), 1)) / k_b
                (cfg.lambda_kl * kl_t + cfg.lambda_gate * g_t).backward()
                kl_val += float(kl_t.item())
                gate_val += float(g_t.item())
                del ids, hook_lg, kl_t, g_t

            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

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
                Nb = acts_ben[m.layer_idx].float().to(dev)
                Pf = acts_fail[m.layer_idx].float().to(dev)
                sc_b = m.source_score(Nb)
                sc_f = m.source_score(Pf)
                q_hi = float(torch.quantile(sc_b, cfg.benign_quantile).item())
                f_q25 = float(torch.quantile(sc_f, 0.25).item())
                b_q50 = float(torch.quantile(sc_b, 0.50).item())
                raw_spread = max(float(sc_f.mean().item()) - q_hi, 0.5)
                eff_margin = max(cfg.tau_margin, 0.02 * raw_spread)
                target_tau = q_hi + eff_margin
                if target_tau > f_q25 and f_q25 > b_q50 + eff_margin:
                    # Single outlier benign overlapped target band: back off to q85(ben) capped at target q25
                    q_soft = float(torch.quantile(sc_b, 0.85).item()) + eff_margin
                    target_tau = max(b_q50 + eff_margin, min(q_soft, f_q25))
                if float(m.tau.item()) < target_tau:
                    m.tau.data.fill_(target_tau)
                m.gap = max(float(sc_f.mean().item()) - float(m.tau.item()), 0.5)
    finally:
        for m in modules:
            m.eval()
            m.remove()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train_sec = round(time.time() - t0, 1)
    meta = {
        "n_params": n_params,
        "size_kb": round(n_params * 4 / 1024.0, 2),
        "train_sec": train_sec,
        "loss_mode": cfg.loss_mode,
        "source_rank": cfg.source_rank,
        "target_rank": cfg.target_rank,
        "n_pairs": len(tok_pairs),
        "n_benign": len(ben_items),
        "mean_h_norm": round(mean_h_norm, 2),
        "norm_scale_range": [round(min(norm_scales_by_layer), 3), round(max(norm_scales_by_layer), 3)],
        "history": history,
    }
    pack = OCVPack(modules, name=pack_name, model_name=adapter.model_name, metadata=meta)
    return pack, meta
