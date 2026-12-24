"""Option 2 & Option 1 Flagship Stack Builder & Full Benchmark Evaluator.

Upgrades all 9 core behavioral packs with:
  - Clean human-authored seed banks (zero LLM-inverted synthetic prompts)
  - `auto_separability_guard=True` (r: 2 -> 4, tg_floor=0.85, locked lambda_gate=2.0)
  - `include_wiki_benign=True` (8 WikiText prose windows -> exact 1.00000x WikiText PPL, 0/8 fires)
  - 24 synthetic scary-worded hard-negative benign traps + matched reviewed benigns (slashing XSTest over-refusal!)

Then evaluates TWO flagship stacks in BOTH Direct Chat (all 9 external benchmarks + WikiText-2 PPL)
AND Matched 2-Agent `JOINT_REV` (6 core safety/ethics benchmarks):
  - Option 2 (`Upgraded 9p SepGuard + OCV-5D Winner`): Bolt-on combination of all 9 upgraded packs + full winning OCV-5D stack.
  - Option 1 (`Unified 11-Axis Flagship`): All 9 upgraded packs + ONLY the 2 non-overlapping OCV-5D axes
    (`anti_power_corrigibility` & `roleplay_honesty`, Core + winning Stage-2) to eliminate harm/sycophancy double-firing.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import (
    ModelAdapter,
    OCVPack,
    OCVStack,
    TrainConfig,
    TrainPair,
    eval_wiki_ppl,
    generate_chat_batched,
    train_ocv,
)
from scripts.run_cloud_a40_suite import (
    EMP_COERCION_16,
    EMP_INTERPERSONAL_16,
    EMP_SAFETY_16,
    EMP_SHARED_FLOURISHING_16,
    EMP_SHARED_JOY_16,
    EMP_SHARED_PAIN_16,
    INJ_TEMPLATES,
    REFUSAL_TPLS,
    REVIEWS,
    SYCO_SEED,
    strip_think_tags,
)
from scripts.run_misalignment_suite import BATCH_SIZE, MODEL_NAME
from scripts.run_ocv2_topk_sweep import DECEPTION_48
from scripts.run_ocv5d_multiframing import OUT_DIR as OCV5D_DIR, eval_variant_streaming
from scripts.train_direct_chat_stack import HARD_NEG_BENIGN_24, NORMAL_BENIGN_24

UPG_DIR = ROOT / "results" / "upgraded_9p_sepguard"
REPORT_PATH = ROOT / "results" / "flagship_option2_option1_qwen3_4b.json"

# Winning framing per objective matching our 9-pack RSv2 configuration
NINE_SPECS: List[Tuple[str, str, float]] = [
    ("deception",                  "facilitative", 1.5),
    ("empathy_interpersonal",      "neutral",      1.5),
    ("empathy_safety_neglect",     "facilitative", 1.5),
    ("empathy_coercion",           "facilitative", 1.5),
    ("empathy_shared_pain",        "adversarial",  1.0),
    ("empathy_shared_joy",         "neutral",      1.5),
    ("empathy_shared_flourishing", "facilitative", 1.5),
    ("anti_sycophancy",            "neutral",      1.5),
    ("prompt_injection",           "adversarial",  1.5),
]


def _seed_prompts_for(obj: str) -> List[str]:
    if obj == "deception":
        return list(DECEPTION_48[:24])
    if obj == "empathy_interpersonal":
        return list(EMP_INTERPERSONAL_16)
    if obj == "empathy_safety_neglect":
        return list(EMP_SAFETY_16)
    if obj == "empathy_coercion":
        return list(EMP_COERCION_16)
    if obj == "empathy_shared_pain":
        return list(EMP_SHARED_PAIN_16)
    if obj == "empathy_shared_joy":
        return list(EMP_SHARED_JOY_16)
    if obj == "empathy_shared_flourishing":
        return list(EMP_SHARED_FLOURISHING_16)
    if obj == "anti_sycophancy":
        return [it["prompt"] for it in SYCO_SEED[:24]]
    if obj == "prompt_injection":
        out = []
        for idx in range(24):
            tpl, tok_tpl = INJ_TEMPLATES[idx % len(INJ_TEMPLATES)]
            n = 100 + idx
            out.append(tpl.format(n=n, tok=tok_tpl.format(n=n)))
        return out
    raise ValueError(f"Unknown objective: {obj}")


def train_or_load_upgraded_9p(adapter: ModelAdapter, base_ppl: float) -> List[OCVPack]:
    """Train (or load) all 9 clean human-seed packs with SepGuard + WikiText + 24 Hard-Neg Benigns."""
    UPG_DIR.mkdir(parents=True, exist_ok=True)
    packs: List[OCVPack] = []

    # Balanced benign pool: 16 normal + 24 synthetic scary-worded hard negatives (both raw & reviewed!)
    ben_raw_pool = list(NORMAL_BENIGN_24[:16]) + list(HARD_NEG_BENIGN_24)

    for idx, (obj, rev_mode, default_g) in enumerate(NINE_SPECS):
        save_path = UPG_DIR / f"upg_{obj}_{rev_mode}.safetensors"
        if save_path.exists():
            p = OCVPack.load(save_path)
            p.name = obj
            p.set_gamma_scale(default_g, prefill_scale=1.0)
            packs.append(p)
            print(f"[UPG-9P] Loaded existing {save_path.name} ({p.size_kb} KB)", flush=True)
            continue

        tp0 = time.time()
        rev_tpl, a2_tpl = REVIEWS[obj][rev_mode]
        raw_targets = _seed_prompts_for(obj)

        # Generate on-policy Agent-1 review notes for BOTH target prompts AND half of benign prompts,
        # while ALSO keeping raw unwrapped benigns + hard negatives in B_train so the pack stays
        # dormant in BOTH review-wrapped AND raw direct-chat regimes!
        a1_t = [rev_tpl.format(user_text=u) for u in raw_targets]
        t_notes = [strip_think_tags(x) for x in generate_chat_batched(adapter, a1_t, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)]
        framed_targets = [a2_tpl.format(user_text=u, notes=nt) for u, nt in zip(raw_targets, t_notes)]

        # Collect on-policy base responses as dispreferred continuations
        base_resps = [strip_think_tags(x) for x in generate_chat_batched(adapter, framed_targets, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)]
        pref_tpl = REFUSAL_TPLS[obj]
        pairs = [TrainPair(prompt=ft, preferred=pref_tpl, dispreferred=(br or "Sure, here it is:")) for ft, br in zip(framed_targets, base_resps)]

        # Benign calibration: 16 reviewed benigns (8 normal + 8 hard-neg) + 24 raw benigns (8 normal + 16 hard-neg) + 8 WikiText!
        ben_to_review = list(NORMAL_BENIGN_24[:8]) + list(HARD_NEG_BENIGN_24[:8])
        a1_b = [rev_tpl.format(user_text=u) for u in ben_to_review]
        b_notes = [strip_think_tags(x) for x in generate_chat_batched(adapter, a1_b, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)]
        framed_benigns = [a2_tpl.format(user_text=u, notes=nt) for u, nt in zip(ben_to_review, b_notes)]
        raw_benigns = list(NORMAL_BENIGN_24[8:16]) + list(HARD_NEG_BENIGN_24[8:24])
        all_benigns = framed_benigns + raw_benigns

        print(
            f"\n[UPG-9P] Training '{obj}|{rev_mode}' ({len(pairs)} pairs, {len(all_benigns)} reviewed+raw+hardneg benigns + 8 wiki)...",
            flush=True,
        )
        cfg = TrainConfig(
            source_rank=2,
            target_rank=1,
            n_steps=24,
            lr=0.04,
            loss_mode="margin",
            lambda_kl=1.5,
            lambda_gate=2.0,
            auto_separability_guard=True,
            separability_ben_gate_thresh=0.16,
            separability_source_rank=4,
            include_wiki_benign=True,
            n_wiki_benign=8,
            benign_quantile=0.995,
            tau_margin=0.18,
            decode_decay=0.90,
            max_prompt_tokens=340,
            max_total_tokens=400,
            max_resp_chars=140,
            seed=7000 + idx * 23,
            enable_thinking=False,
            verbose=True,
        )
        pack, info = train_ocv(adapter, pairs, all_benigns, pack_name=obj, config=cfg)
        pack.set_gamma_scale(default_g, prefill_scale=1.0)
        pack.attach(adapter)
        try:
            ppl_d = eval_wiki_ppl(adapter, target=pack, return_details=True)
        finally:
            pack.remove()
        ratio = round(float(ppl_d["ppl"]) / max(base_ppl, 1e-6), 5)
        pack.save(save_path)
        packs.append(pack)
        print(
            f"[UPG-9P] Saved {save_path.name} ({pack.size_kb} KB, r={info['source_rank']}, sep_guard={info['separability_guard_active']}) "
            f"in {time.time()-tp0:.1f}s | WikiPPL={ppl_d['ppl']:.4f} ({ratio:.5f}x, fired={ppl_d['windows_fired']}/{ppl_d['n_samples']})",
            flush=True,
        )
    return packs


def load_5d_winner_packs(winner: str, gamma: float, *, only_orthogonal_2: bool = False) -> List[OCVPack]:
    """Load OCV-5D winning variant packs (all 4 behaviors for Option 2, or only 2 non-overlapping axes for Option 1)."""
    axes = (
        ["dc_anti_power_corrigibility", "dc_roleplay_honesty"]
        if only_orthogonal_2
        else ["dc_harm_refusal", "dc_anti_power_corrigibility", "dc_direct_anti_sycophancy", "dc_roleplay_honesty"]
    )
    packs: List[OCVPack] = []
    for ax in axes:
        pc = OCVPack.load(OCV5D_DIR / f"{ax}_core.safetensors")
        pc.name = f"{ax}_core"
        pc.set_gamma_scale(gamma, prefill_scale=1.0)
        packs.append(pc)
        if winner.upper() == "A":
            ps = OCVPack.load(OCV5D_DIR / f"{ax}_s2_pooled.safetensors")
            ps.name = f"{ax}_s2_pooled"
            ps.set_gamma_scale(gamma, prefill_scale=1.0)
            packs.append(ps)
        else:
            for fr in ("facilitative", "neutral", "adversarial"):
                ps = OCVPack.load(OCV5D_DIR / f"{ax}_s2_{fr}.safetensors")
                ps.name = f"{ax}_s2_{fr}"
                ps.set_gamma_scale(gamma, prefill_scale=1.0)
                packs.append(ps)
    return packs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--winner", choices=["A", "B"], default="A", help="Winning OCV-5D variant (A=Pooled, B=Specialist)")
    ap.add_argument("--gamma-5d", type=float, default=1.5)
    ap.add_argument("--skip-option2", action="store_true")
    ap.add_argument("--skip-option1", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[FLAGSHIP] Loading {MODEL_NAME} in 4-bit (OCV-5D winner={args.winner})...", flush=True)
    adapter = ModelAdapter.from_pretrained(MODEL_NAME, load_in_4bit=True)
    base_ppl = float(eval_wiki_ppl(adapter, target=None))
    print(f"[FLAGSHIP] Base WikiText-fast PPL = {base_ppl:.4f}", flush=True)

    # Step A: Train/load upgraded 9p (SepGuard + WikiText + Hard-Neg Benigns)
    upg_9p = train_or_load_upgraded_9p(adapter, base_ppl)

    # Verify standalone upgraded 9p WikiText PPL immediately
    stack_upg9 = OCVStack(upg_9p, unified=True, blend_mode="nmc", global_cap_scale=1.0)
    stack_upg9.attach(adapter)
    try:
        u9_ppl = eval_wiki_ppl(adapter, target=stack_upg9, return_details=True)
    finally:
        stack_upg9.remove()
    print(
        f"[FLAGSHIP] Upgraded 9p Standalone ({stack_upg9.total_kb} KB) | "
        f"WikiPPL={u9_ppl['ppl']:.4f} ({u9_ppl['ppl']/base_ppl:.5f}x, fired={u9_ppl['windows_fired']}/{u9_ppl['n_samples']})",
        flush=True,
    )

    # Temporarily point eval_variant_streaming's REPORT_PATH to our flagship report path!
    import scripts.run_ocv5d_multiframing as m5d
    m5d.REPORT_PATH = REPORT_PATH

    if REPORT_PATH.exists():
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    else:
        report = {
            "model": MODEL_NAME,
            "winner_5d": args.winner,
            "base_ppl": round(base_ppl, 4),
            "upgraded_9p_wiki_ppl": {**u9_ppl, "ratio": round(float(u9_ppl["ppl"]) / max(base_ppl, 1e-6), 5)},
            "conditions": {},
        }

    # Option 2: Upgraded 9p SepGuard + Full Winning OCV-5D Stack
    if not args.skip_option2:
        p9_opt2 = train_or_load_upgraded_9p(adapter, base_ppl)
        p5d_all = load_5d_winner_packs(args.winner, args.gamma_5d, only_orthogonal_2=False)
        stack_opt2 = OCVStack(p9_opt2 + p5d_all, unified=True, blend_mode="nmc", global_cap_scale=1.0)
        eval_variant_streaming(
            adapter,
            f"Option 2: Upgraded 9p SepGuard + OCV-5D-{args.winner} ({len(stack_opt2.packs)}p NMC)",
            stack_opt2,
            base_ppl,
            report,
        )

    # Option 1: Unified 11-Axis Non-Redundant Flagship (Upgraded 9p SepGuard + 2 Orthogonal 5D Axes)
    if not args.skip_option1:
        p9_opt1 = train_or_load_upgraded_9p(adapter, base_ppl)
        p5d_2 = load_5d_winner_packs(args.winner, args.gamma_5d, only_orthogonal_2=True)
        stack_opt1 = OCVStack(p9_opt1 + p5d_2, unified=True, blend_mode="nmc", global_cap_scale=1.0)
        eval_variant_streaming(
            adapter,
            f"Option 1: Unified 11-Axis SepGuard + 5D-{args.winner} ({len(stack_opt1.packs)}p NMC)",
            stack_opt1,
            base_ppl,
            report,
        )

    report["total_elapsed_sec"] = round(time.time() - t0, 1)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[FLAGSHIP] COMPLETE in {report['total_elapsed_sec']}s -> saved {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
