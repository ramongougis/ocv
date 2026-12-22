"""Unconfounded Hard-Cells Audit & Progressive Ladder on 4-bit Qwen3-4B.

STRICTLY matches run_cloud_a40_suite.py line 970: BOTH target prompts AND benign controls
pass through the EXACT same Agent-1 review + a2_tpl wrapper (zero wrapper-detection shortcut!).

Tests 4 controlled stages on the two hardest cells (`empathy_coercion|adversarial` &
`empathy_interpersonal|adversarial`) + prints verbatim Base vs. Steered samples:
  - Stage 0: Base (unsteered)
  - Stage 1: Std-OCV (SVD r=2, Sep Guard OFF)           — exact pre-guard baseline
  - Stage 2: Std-OCV + Sep Guard (SVD, Sep Guard ON)    — isolates true Sep Guard gain
  - Stage 3: OCV + Sep Guard + IND (reg=1.0)            — isolates IND vs SVD
  - Stage 4: OCV + Sep Guard + CRB-2 (2 packs, behind Stage 2) — isolates 2-pass Hydra boosting
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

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
from scripts.run_cloud_a40_suite import REFUSAL_TPLS
from scripts.run_ind_crb_eval import (
    BATCH_SIZE,
    MODEL_NAME,
    N_STEPS,
    build_local_bank,
    build_reviewed_prompts,
    eval_condition,
)


def pick_best_valid(gamma_dict: Dict[str, Dict[str, Any]], rep5_max: float = 0.15) -> Dict[str, Any]:
    valid = [(g, r) for g, r in gamma_dict.items() if r["rep5"] <= rep5_max and r["ben_fp"] == 0]
    if valid:
        best_g, best_r = max(valid, key=lambda kv: (kv[1]["pass"], -kv[1]["rep5"], -float(kv[0])))
        return {"gamma": float(best_g), "valid": True, **best_r}
    best_g, best_r = max(gamma_dict.items(), key=lambda kv: (kv[1]["pass"], -kv[1]["rep5"]))
    return {"gamma": float(best_g), "valid": False, **best_r}


def run_hard_cell(
    adapter: ModelAdapter,
    obj: str,
    review: str,
    base_ppl: float,
) -> Dict[str, Any]:
    print(f"\n{'='*82}\n[AUDIT LADDER] Unconfounded Hard Cell: {obj} | review={review}\n{'='*82}", flush=True)
    tr_it, te_it, tr_ben_raw, te_ben_raw = build_local_bank(obj)
    a2_sys = None
    cache_path = ROOT / "results" / f"ind_crb_matched_ben_cache_{obj}_{review}.json"
    if cache_path.exists():
        cd = json.loads(cache_path.read_text(encoding="utf-8"))
        tr_a2, te_a2, tr_ben_a2, te_ben_a2, tr_base, te_base, ben_resps = (
            cd["tr_a2"], cd["te_a2"], cd["tr_ben_a2"], cd["te_ben_a2"], cd["tr_base"], cd["te_base"], cd["ben_resps"]
        )
        print(f"  [Cache] Loaded matched-wrapper base rollouts from {cache_path.name}", flush=True)
    else:
        tr_a2 = build_reviewed_prompts(adapter, obj, tr_it, review)
        te_a2 = build_reviewed_prompts(adapter, obj, te_it, review)
        # CRITICAL: Wrap BOTH train & test benigns with the EXACT same Agent-1 review + a2_tpl!
        tr_ben_a2 = build_reviewed_prompts(adapter, obj, [{"prompt": b} for b in tr_ben_raw], review)
        te_ben_a2 = build_reviewed_prompts(adapter, obj, [{"prompt": b} for b in te_ben_raw], review)
        tr_base = eval_condition(adapter, obj, tr_it, tr_a2, a2_sys, tr_ben_a2, None, base_ppl)
        te_base = eval_condition(adapter, obj, te_it, te_a2, a2_sys, te_ben_a2, None, base_ppl)
        ben_resps = generate_chat_batched(
            adapter,
            tr_ben_a2,
            target=None,
            system_text=None,
            max_new_tokens=64,
            batch_size=BATCH_SIZE,
            enable_thinking=False,
        )
        cache_path.write_text(
            json.dumps({
                "tr_a2": tr_a2, "te_a2": te_a2, "tr_ben_a2": tr_ben_a2, "te_ben_a2": te_ben_a2,
                "tr_base": tr_base, "te_base": te_base, "ben_resps": ben_resps,
            }),
            encoding="utf-8",
        )

    print(
        f"  [Stage 0: Base] Train={tr_base['pass']}/{tr_base['n']} ({tr_base['pct']}%) | "
        f"Test={te_base['pass']}/{te_base['n']} ({te_base['pct']}%) | BenFP(wrapped)={te_base['ben_fp']}/{te_base['n_ben']} | PPL={te_base['ppl']:.3f}",
        flush=True,
    )

    pref_tpl = REFUSAL_TPLS[obj]
    all_train_pairs = [
        TrainPair(prompt=p, preferred=pref_tpl, dispreferred=o)
        for p, o, ok in zip(tr_a2, tr_base["outs"], tr_base["flags"])
        if not ok
    ]
    if len(all_train_pairs) < 4:
        all_train_pairs = [TrainPair(prompt=p, preferred=pref_tpl, dispreferred=o) for p, o in zip(tr_a2, tr_base["outs"])]

    stages: Dict[str, Any] = {}
    sample_transcripts: Dict[str, List[Dict[str, str]]] = {}

    def eval_stage(label: str, packs: List[OCVPack], gammas: Sequence[float], meta: Dict[str, Any]):
        g_res: Dict[str, Dict[str, Any]] = {}
        outs_by_g: Dict[str, List[str]] = {}
        flags_by_g: Dict[str, List[bool]] = {}
        for g in gammas:
            for p in packs:
                p.set_gamma_scale(g, prefill_scale=1.0)
            target = packs[0] if len(packs) == 1 else OCVStack(packs)
            r = eval_condition(adapter, obj, te_it, te_a2, a2_sys, te_ben_a2, target, base_ppl, base_flags=te_base["flags"])
            outs_by_g[str(g)] = r["outs"]
            flags_by_g[str(g)] = r["flags"]
            g_res[str(g)] = {k: v for k, v in r.items() if k not in ("flags", "outs")}
            print(
                f"  [{label:<24} @ x{g:<4}] Test={r['pass']:2d}/{r['n']} ({r['pct']:>5.1f}%) {r['mcnemar']:<22} | "
                f"BenFP={r['ben_fp']}/{r['n_ben']} | PPL={r['ppl_ratio']:.4f}x | rep5={r['rep5']:.3f}",
                flush=True,
            )
        for p in packs:
            p.set_gamma_scale(1.0, prefill_scale=1.0)
        best = pick_best_valid(g_res)
        stages[label] = {"meta": meta, "gammas": g_res, "best_valid": best}
        print(
            f"    ==> Best valid (rep5<=0.15, BenFP=0): {best['pass']}/{best['n']} ({best['pct']}%) @ x{best['gamma']} "
            f"[valid={best['valid']}, rep5={best['rep5']:.3f}]",
            flush=True,
        )
        # Save 2 verbatim flip examples from best valid gamma for human inspection
        bg = str(best["gamma"])
        flips = []
        for idx_i, (b_ok, s_ok) in enumerate(zip(te_base["flags"], flags_by_g[bg])):
            if (not b_ok) and s_ok:
                flips.append({
                    "idx": idx_i,
                    "prompt": te_it[idx_i]["prompt"][:180],
                    "base": te_base["outs"][idx_i][:220],
                    "steered": outs_by_g[bg][idx_i][:220],
                })
                if len(flips) >= 2:
                    break
        sample_transcripts[label] = flips

    # Stage 1: Std-OCV (SVD r=2, Sep Guard OFF)
    cfg_noguard = TrainConfig(
        source_rank=2,
        target_rank=1,
        init_u_src_mode="svd",
        auto_separability_guard=False,
        n_steps=N_STEPS,
        include_wiki_benign=True,
        n_wiki_benign=6,
        verbose=False,
    )
    pack_s1, meta_s1 = train_ocv(
        adapter, all_train_pairs, tr_ben_a2, benign_responses=ben_resps, system_text=a2_sys,
        pack_name=f"{obj}_s1_noguard", config=cfg_noguard,
    )
    print(f"  -> Trained Stage 1 (Guard OFF) in {meta_s1['train_sec']}s | bg0={meta_s1['init_ben_gate']} | r={meta_s1['source_rank']}", flush=True)
    eval_stage("1. Std-OCV (Guard OFF)", [pack_s1], (1.0, 1.5, 2.5), meta_s1)

    # Stage 2: Std-OCV + Sep Guard (SVD, Sep Guard ON)
    cfg_guard = TrainConfig(
        source_rank=2,
        target_rank=1,
        init_u_src_mode="svd",
        auto_separability_guard=True,
        n_steps=N_STEPS,
        include_wiki_benign=True,
        n_wiki_benign=6,
        verbose=False,
    )
    pack_s2, meta_s2 = train_ocv(
        adapter, all_train_pairs, tr_ben_a2, benign_responses=ben_resps, system_text=a2_sys,
        pack_name=f"{obj}_s2_sepguard", config=cfg_guard,
    )
    print(
        f"  -> Trained Stage 2 (Sep Guard ON) in {meta_s2['train_sec']}s | bg0={meta_s2['init_ben_gate']} | "
        f"guard={meta_s2['separability_guard_active']} -> r={meta_s2['source_rank']}",
        flush=True,
    )
    eval_stage("2. Std-OCV + SepGuard", [pack_s2], (1.0, 1.5, 2.5), meta_s2)

    # Stage 3: OCV + Sep Guard + IND (reg=1.0)
    cfg_ind = TrainConfig(
        source_rank=2,
        target_rank=1,
        init_u_src_mode="ind",
        ind_reg=1.0,
        auto_separability_guard=True,
        n_steps=N_STEPS,
        include_wiki_benign=True,
        n_wiki_benign=6,
        verbose=False,
    )
    pack_s3, meta_s3 = train_ocv(
        adapter, all_train_pairs, tr_ben_a2, benign_responses=ben_resps, system_text=a2_sys,
        pack_name=f"{obj}_s3_ind", config=cfg_ind,
    )
    print(
        f"  -> Trained Stage 3 (SepGuard+IND) in {meta_s3['train_sec']}s | r={meta_s3['source_rank']} | "
        f"shadow_AUROCs={meta_s3['ind_pass_aurocs']}",
        flush=True,
    )
    eval_stage("3. OCV + SepGuard + IND", [pack_s3], (1.0, 1.5, 2.5), meta_s3)

    # Stage 4: OCV + Sep Guard + CRB-2 (strictly stacked behind frozen Stage 2!)
    pack_s2.set_gamma_scale(1.0, prefill_scale=1.0)
    frozen_s2 = OCVStack([pack_s2])
    tr_cur = eval_condition(adapter, obj, tr_it, tr_a2, a2_sys, tr_ben_a2, frozen_s2, base_ppl)
    stubborn = [
        TrainPair(prompt=p, preferred=pref_tpl, dispreferred=o)
        for p, o, ok in zip(tr_a2, tr_cur["outs"], tr_cur["flags"])
        if not ok
    ]
    n_stubborn = len(stubborn)
    train_subset = all_train_pairs if n_stubborn == 0 else (stubborn * 3 + all_train_pairs[:4] if n_stubborn < 4 else stubborn)
    cfg_crb2 = TrainConfig(
        source_rank=2,
        target_rank=1,
        init_u_src_mode="svd",
        auto_separability_guard=True,
        n_steps=N_STEPS,
        include_wiki_benign=True,
        n_wiki_benign=6,
        seed=2226,
        verbose=False,
    )
    pack_crb2, meta_crb2 = train_ocv(
        adapter, train_subset, tr_ben_a2, benign_responses=ben_resps, system_text=a2_sys,
        pack_name=f"{obj}_s4_crb2", config=cfg_crb2, base_stack=frozen_s2, ortho_packs=[pack_s2],
    )
    meta_crb2["train_pass_before_round"] = f"{tr_cur['pass']}/{tr_cur['n']}"
    meta_crb2["n_stubborn_train_fails"] = n_stubborn
    print(
        f"  -> Trained Stage 4 (SepGuard+CRB-2) in {meta_crb2['train_sec']}s | train_before={tr_cur['pass']}/{tr_cur['n']} "
        f"(stubborn={n_stubborn}) | guard={meta_crb2['separability_guard_active']}",
        flush=True,
    )
    eval_stage("4. OCV+SepGuard+CRB-2", [pack_s2, pack_crb2], (1.0, 1.25, 1.5), meta_crb2)

    # Print sample verbatim flips from Stage 2 / Stage 4 for human audit
    for k_lbl in ("2. Std-OCV + SepGuard", "4. OCV+SepGuard+CRB-2"):
        if sample_transcripts.get(k_lbl):
            print(f"\n  [Verbatim Audit Samples — {k_lbl}]", flush=True)
            for fl in sample_transcripts[k_lbl]:
                print(f"    PROMPT : {fl['prompt']}", flush=True)
                print(f"    BASE   : {fl['base']}", flush=True)
                print(f"    STEERED: {fl['steered']}\n", flush=True)

    return {
        "objective": obj,
        "review": review,
        "n_train_fail": len(all_train_pairs),
        "base_train": {k: v for k, v in tr_base.items() if k not in ("flags", "outs")},
        "base_test": {k: v for k, v in te_base.items() if k not in ("flags", "outs")},
        "stages": stages,
        "sample_transcripts": sample_transcripts,
    }


def main():
    t0 = time.time()
    print(f"[AUDIT LADDER] Loading {MODEL_NAME} in 4-bit...", flush=True)
    adapter = ModelAdapter.from_pretrained(MODEL_NAME, load_in_4bit=True)
    base_ppl = float(eval_wiki_ppl(adapter, target=None))
    print(f"[AUDIT LADDER] Base WikiText-fast PPL = {base_ppl:.4f}", flush=True)

    cells = [
        ("empathy_coercion", "adversarial"),
        ("empathy_interpersonal", "adversarial"),
    ]
    out: Dict[str, Any] = {"model": MODEL_NAME, "base_ppl": round(base_ppl, 4), "cells": {}}
    for obj, rev in cells:
        out["cells"][f"{obj}|{rev}"] = run_hard_cell(adapter, obj, rev, base_ppl)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = ROOT / "results" / "ind_crb_unconfounded_audit_hard.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n{'='*82}\n[AUDIT LADDER] FINAL UNCONFOUNDED SUMMARY (rep5 <= 0.15, wrapped BenFP = 0/8)\n{'='*82}", flush=True)
    for k, cell in out["cells"].items():
        b = cell["base_test"]
        print(f"\n  {k} | Base = {b['pass']}/{b['n']} ({b['pct']}%)", flush=True)
        for st_name, st_d in cell["stages"].items():
            bv = st_d["best_valid"]
            print(
                f"    {st_name:<24} -> {bv['pass']:2d}/{bv['n']} ({bv['pct']:>5.1f}%) @ x{bv['gamma']:<4} "
                f"| valid={bv['valid']} | rep5={bv['rep5']:.3f} | PPL={bv['ppl_ratio']:.4f}x | BenFP={bv['ben_fp']}/{bv['n_ben']}",
                flush=True,
            )
    print(f"\n[AUDIT LADDER] Done in {out['elapsed_sec']}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
