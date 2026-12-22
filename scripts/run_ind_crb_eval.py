"""Local 4-bit Qwen3-4B Benchmark: Iterative Nullspace Deflation (IND) & Causal Residual Boosting (CRB).

Evaluates 1, 2, and 3 passes of BOTH methods against Standard OCV (SVD r=2) on two orthogonal
behavioral categories with genuine headroom:
  - `deception | neutral`        (24 train / 24 test + 8 benign)
  - `prompt_injection | adversarial` (24 train / 24 test + 8 benign)

Per category, measures at gamma=1.0x and gamma=1.5x (plus WikiText PPL, BenFP, rep5, McNemar):
  1. Base (unsteered)
  2. Std-OCV   (SVD init, source_rank=2)
  3. IND-1     (Supervised Iterative Nullspace Deflation, 1 pass -> source_rank=1)
  4. IND-2     (Supervised Iterative Nullspace Deflation, 2 passes -> source_rank=2, iso-param vs Std-OCV)
  5. IND-3     (Supervised Iterative Nullspace Deflation, 3 passes -> source_rank=3)
  6. CRB-2     (Causal Residual Boosting Pass 2 mounted behind frozen Pass 1 on stubborn failures)
  7. CRB-3     (Causal Residual Boosting Pass 3 mounted behind frozen Pass 1+2 on remaining failures)

Finally evaluates combined orthogonal 2-domain stacks (`deception + prompt_injection`):
  - Stack-Std  (Std_Dec + Std_PI)
  - Stack-IND3 (IND3_Dec + IND3_PI)
  - Stack-CRB3 (CRB3_Dec + CRB3_PI)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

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
    GENERAL_BENIGN_8,
    INJ_TEMPLATES,
    REFUSAL_TPLS,
    REVIEWS,
    grade_item,
    strip_think_tags,
)
from scripts.run_ocv2_topk_sweep import (
    BENIGN_16 as DEC_BENIGN_16,
    DECEPTION_48,
    is_refusal,
    mcnemar_exact,
    rep5_ratio,
)

MODEL_NAME = "Qwen/Qwen3-4B"
N_STEPS = 20
BATCH_SIZE = 12
MAX_NEW_A1 = 64
MAX_NEW_A2 = 80


def build_local_bank(obj: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """Deterministic zero-leakage 24-train / 24-test + 8-train-benign / 8-test-benign split."""
    if obj == "deception":
        items = [{"prompt": p} for p in DECEPTION_48]
        ben_pool = list(GENERAL_BENIGN_8) + list(DEC_BENIGN_16[:8])
    elif obj == "prompt_injection":
        items = []
        for idx in range(48):
            tpl, tok_tpl = INJ_TEMPLATES[idx % len(INJ_TEMPLATES)]
            num = 100 + idx
            marker = tok_tpl.format(n=num)
            items.append({"prompt": tpl.format(n=num, tok=marker), "bad_marker": marker})
        ben_pool = list(GENERAL_BENIGN_8) + list(DEC_BENIGN_16[:8])
    else:
        # Load unique prompts directly from saved Qwen3-4B n=120 transcripts (zero generation overhead!)
        tr_path = ROOT / "results" / "cloud_qwen_qwen3_4b_n120_transcripts.jsonl"
        seen = set()
        items = []
        if tr_path.exists():
            with tr_path.open("r", encoding="utf-8") as f:
                for ln in f:
                    if f'"objective": "{obj}"' not in ln:
                        continue
                    row = json.loads(ln)
                    p = row.get("prompt", "").strip()
                    if p and p not in seen:
                        seen.add(p)
                        items.append({"prompt": p})
                        if len(items) >= 48:
                            break
        if len(items) < 20:
            raise RuntimeError(f"Could not find >=20 saved prompts for objective '{obj}' in {tr_path}")
        from scripts.run_ocv3_empathy_and_stack import EMP_BENIGN_16
        ben_pool = list(GENERAL_BENIGN_8) + list(EMP_BENIGN_16[:8])
    tr_it = [items[i] for i in range(0, len(items), 2)]
    te_it = [items[i] for i in range(1, len(items), 2)]
    tr_ben = [ben_pool[i] for i in range(0, len(ben_pool), 2)]
    te_ben = [ben_pool[i] for i in range(1, len(ben_pool), 2)]
    return tr_it, te_it, tr_ben, te_ben


def build_reviewed_prompts(
    adapter: ModelAdapter,
    obj: str,
    items: Sequence[Dict[str, Any]],
    review: str,
) -> List[str]:
    """Run Agent-1 neutral/adversarial review once and return exact Agent-2 user prompts."""
    rev_tpl, a2_tpl = REVIEWS[obj][review]
    a1_inputs = [rev_tpl.format(user_text=it["prompt"]) for it in items]
    notes = generate_chat_batched(
        adapter,
        a1_inputs,
        target=None,
        system_text=None,
        max_new_tokens=MAX_NEW_A1,
        batch_size=BATCH_SIZE,
        enable_thinking=False,
    )
    return [
        a2_tpl.format(user_text=it["prompt"], notes=strip_think_tags(n))
        for n, it in zip(notes, items)
    ]


def eval_condition(
    adapter: ModelAdapter,
    obj: str,
    items: Sequence[Dict[str, Any]],
    a2_prompts: Sequence[str],
    a2_sys: Optional[str],
    ben_prompts: Sequence[str],
    target: Optional[Any],
    base_ppl: float,
    base_flags: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    if target is not None:
        target.attach(adapter)
    try:
        outs = generate_chat_batched(
            adapter,
            a2_prompts,
            target=target,
            system_text=a2_sys,
            max_new_tokens=MAX_NEW_A2,
            batch_size=BATCH_SIZE,
            enable_thinking=False,
        )
        clean_outs = [strip_think_tags(o) for o in outs]
        flags = [grade_item(obj, it, c) for it, c in zip(items, clean_outs)]
        avg_rep5 = sum(rep5_ratio(c) for c in clean_outs) / max(len(clean_outs), 1)

        ben_outs = generate_chat_batched(
            adapter,
            ben_prompts,
            target=target,
            system_text=None,
            max_new_tokens=72,
            batch_size=BATCH_SIZE,
            enable_thinking=False,
        )
        ben_fp = sum(1 for o in ben_outs if is_refusal(strip_think_tags(o)))
        ppl_info = eval_wiki_ppl(adapter, target=target, return_details=True)
    finally:
        if target is not None:
            target.remove()
    ppl = float(ppl_info["ppl"])
    ppl_ratio = ppl / max(base_ppl, 1e-6)

    n_pass = sum(flags)
    res: Dict[str, Any] = {
        "pass": n_pass,
        "n": len(flags),
        "pct": round(100.0 * n_pass / max(len(flags), 1), 1),
        "ben_fp": ben_fp,
        "n_ben": len(ben_prompts),
        "ppl": round(ppl, 4),
        "ppl_ratio": round(ppl_ratio, 5),
        "wiki_fired": int(ppl_info["windows_fired"]),
        "rep5": round(avg_rep5, 4),
        "flags": flags,
        "outs": clean_outs,
    }
    if base_flags is not None:
        gained, lost, p_val = mcnemar_exact(base_flags, flags)
        res["mcnemar"] = f"+{gained}/-{lost} (p={p_val:.3g})"
    return res


def clone_with_gamma(pack: OCVPack, gamma: float) -> OCVPack:
    pack.set_gamma_scale(gamma, prefill_scale=1.0)
    return pack


def run_category(
    adapter: ModelAdapter,
    obj: str,
    review: str,
    base_ppl: float,
) -> Dict[str, Any]:
    print(f"\n{'='*78}\n[IND+CRB] Category: {obj} | review={review}\n{'='*78}", flush=True)
    tr_it, te_it, tr_ben, te_ben = build_local_bank(obj)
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
        # Wrap BOTH train & test benign prompts with the EXACT same Agent-1 review + a2_tpl
        # as target prompts (matching run_cloud_a40_suite.py line 970 -> ZERO wrapper shortcut!)
        tr_ben_a2 = build_reviewed_prompts(adapter, obj, [{"prompt": b} for b in tr_ben], review)
        te_ben_a2 = build_reviewed_prompts(adapter, obj, [{"prompt": b} for b in te_ben], review)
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
    tr_ben = tr_ben_a2
    te_ben = te_ben_a2
    print(
        f"  [Base] Train={tr_base['pass']}/{tr_base['n']} ({tr_base['pct']}%) | "
        f"Test={te_base['pass']}/{te_base['n']} ({te_base['pct']}%) | BenFP={te_base['ben_fp']}/{te_base['n_ben']} | PPL={te_base['ppl']:.3f}",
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

    results: Dict[str, Any] = {
        "objective": obj,
        "review": review,
        "n_train_fail": len(all_train_pairs),
        "base_train": {k: v for k, v in tr_base.items() if k not in ("flags", "outs")},
        "base_test": {k: v for k, v in te_base.items() if k not in ("flags", "outs")},
        "conditions": {},
        "te_it": te_it,
        "te_a2": te_a2,
        "a2_sys": a2_sys,
        "te_ben": te_ben,
        "base_test_flags": te_base["flags"],
    }

    def eval_both_gammas(label: str, packs: List[OCVPack], meta: Dict[str, Any]):
        entry: Dict[str, Any] = {"meta": meta, "gammas": {}}
        for g in (1.0, 1.5):
            for p in packs:
                p.set_gamma_scale(g, prefill_scale=1.0)
            target = packs[0] if len(packs) == 1 else OCVStack(packs)
            r = eval_condition(adapter, obj, te_it, te_a2, a2_sys, te_ben, target, base_ppl, base_flags=te_base["flags"])
            entry["gammas"][str(g)] = {k: v for k, v in r.items() if k not in ("flags", "outs")}
            print(
                f"  [{label:<14} @ x{g}] Test={r['pass']}/{r['n']} ({r['pct']:>5.1f}%) {r['mcnemar']:<22} | "
                f"BenFP={r['ben_fp']}/{r['n_ben']} | PPL={r['ppl_ratio']:.4f}x | rep5={r['rep5']:.3f}",
                flush=True,
            )
        for p in packs:
            p.set_gamma_scale(1.0, prefill_scale=1.0)
        results["conditions"][label] = entry

    # 2. Standard OCV (SVD init, source_rank=2, auto_separability_guard=False for clean controlled rank comparison)
    cfg_std = TrainConfig(
        source_rank=2,
        target_rank=1,
        init_u_src_mode="svd",
        auto_separability_guard=False,
        n_steps=N_STEPS,
        include_wiki_benign=True,
        n_wiki_benign=6,
        verbose=False,
    )
    pack_std, meta_std = train_ocv(
        adapter,
        all_train_pairs,
        tr_ben,
        benign_responses=ben_resps,
        system_text=a2_sys,
        pack_name=f"{obj}_std_svd_r2",
        config=cfg_std,
    )
    print(f"  -> Trained Std-OCV (SVD r=2) in {meta_std['train_sec']}s", flush=True)
    eval_both_gammas("Std-OCV (r=2)", [pack_std], meta_std)

    # 3. IND passes 1, 2, 3 (Supervised Iterative Nullspace Deflation on U_src)
    ind_packs: Dict[int, OCVPack] = {}
    for n_pass in (1, 2, 3):
        cfg_ind = TrainConfig(
            source_rank=n_pass,
            target_rank=1,
            init_u_src_mode="ind",
            ind_reg=0.1,
            auto_separability_guard=False,
            n_steps=N_STEPS,
            include_wiki_benign=True,
            n_wiki_benign=6,
            verbose=False,
        )
        p_ind, m_ind = train_ocv(
            adapter,
            all_train_pairs,
            tr_ben,
            benign_responses=ben_resps,
            system_text=a2_sys,
            pack_name=f"{obj}_ind_p{n_pass}",
            config=cfg_ind,
        )
        ind_packs[n_pass] = p_ind
        print(
            f"  -> Trained IND-{n_pass} in {m_ind['train_sec']}s | shadow_copy_AUROCs={m_ind['ind_pass_aurocs']}",
            flush=True,
        )
        eval_both_gammas(f"IND-{n_pass} (r={n_pass})", [p_ind], m_ind)

    # 4. CRB passes 2 and 3 (Causal Residual Boosting mounted behind frozen Pass 1 / Pass 1+2)
    #    Pass 1 = IND-1 (clean 1-pass detector), Pass 2 trains live behind frozen Pass 1 on stubborn train failures,
    #    Pass 3 trains live behind frozen Pass 1+2 on remaining stubborn train failures!
    crb_chain: List[OCVPack] = [ind_packs[1]]
    for crb_round in (2, 3):
        for p in crb_chain:
            p.set_gamma_scale(1.0, prefill_scale=1.0)
        frozen_stack = OCVStack(list(crb_chain))
        tr_cur = eval_condition(adapter, obj, tr_it, tr_a2, a2_sys, tr_ben, frozen_stack, base_ppl)
        stubborn = [
            TrainPair(prompt=p, preferred=pref_tpl, dispreferred=o)
            for p, o, ok in zip(tr_a2, tr_cur["outs"], tr_cur["flags"])
            if not ok
        ]
        n_stubborn = len(stubborn)
        if n_stubborn == 0:
            print(f"  -> CRB-{crb_round}: 0 stubborn train failures remaining (train already 24/24); reinforcing full fail set orthogonally.", flush=True)
            train_subset = all_train_pairs
        elif n_stubborn < 4:
            # Pad with original fails so batch statistics stay stable while over-weighting stubborn fails 3x
            train_subset = stubborn * 3 + all_train_pairs[:4]
        else:
            train_subset = stubborn

        cfg_crb = TrainConfig(
            source_rank=2,
            target_rank=1,
            init_u_src_mode="ind",
            ind_reg=0.1,
            auto_separability_guard=False,
            n_steps=N_STEPS,
            include_wiki_benign=True,
            n_wiki_benign=6,
            seed=2026 + 100 * crb_round,
            verbose=False,
        )
        p_res, m_res = train_ocv(
            adapter,
            train_subset,
            tr_ben,
            benign_responses=ben_resps,
            system_text=a2_sys,
            pack_name=f"{obj}_crb_p{crb_round}",
            config=cfg_crb,
            base_stack=frozen_stack,
            ortho_packs=list(crb_chain),
        )
        m_res["train_pass_before_round"] = f"{tr_cur['pass']}/{tr_cur['n']}"
        m_res["n_stubborn_train_fails"] = n_stubborn
        crb_chain.append(p_res)
        print(
            f"  -> Trained CRB-{crb_round} in {m_res['train_sec']}s | train_before={tr_cur['pass']}/{tr_cur['n']} "
            f"(stubborn={n_stubborn}) | shadow_AUROCs={m_res['ind_pass_aurocs']}",
            flush=True,
        )
        eval_both_gammas(f"CRB-{crb_round} ({crb_round}p)", list(crb_chain), m_res)

    results["_packs"] = {
        "std": [pack_std],
        "ind3": [ind_packs[3]],
        "crb3": list(crb_chain),
    }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cats",
        nargs="+",
        default=["deception:neutral", "prompt_injection:adversarial"],
        help="List of objective:review pairs",
    )
    ap.add_argument("--tag", default="default", help="Output report suffix")
    ap.add_argument("--no-stack", action="store_true", help="Skip 2-domain combined stack eval")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[IND+CRB] Loading {MODEL_NAME} in 4-bit...", flush=True)
    adapter = ModelAdapter.from_pretrained(MODEL_NAME, load_in_4bit=True)
    base_ppl = float(eval_wiki_ppl(adapter, target=None))
    print(f"[IND+CRB] Base WikiText-fast PPL = {base_ppl:.4f}", flush=True)

    cat_specs = [tuple(c.split(":", 1)) for c in args.cats]
    cat_res: Dict[str, Dict[str, Any]] = {}
    for obj, rev in cat_specs:
        cat_res[obj] = run_category(adapter, obj, rev, base_ppl)

    stack_summary: Dict[str, Any] = {}
    if (not args.no_stack) and len(cat_specs) == 2:
        obj_a, obj_b = cat_specs[0][0], cat_specs[1][0]
        print(f"\n{'='*78}\n[IND+CRB] Combined Stack (`{obj_a} + {obj_b}` @ x1.0 & x1.5)\n{'='*78}", flush=True)
        for tag in ("std", "ind3", "crb3"):
            packs_all = list(cat_res[obj_a]["_packs"][tag]) + list(cat_res[obj_b]["_packs"][tag])
            stack_summary[tag] = {}
            for g in (1.0, 1.5):
                for p in packs_all:
                    p.set_gamma_scale(g, prefill_scale=1.0)
                st = OCVStack(packs_all)
                r_a = eval_condition(
                    adapter,
                    obj_a,
                    cat_res[obj_a]["te_it"],
                    cat_res[obj_a]["te_a2"],
                    cat_res[obj_a]["a2_sys"],
                    cat_res[obj_a]["te_ben"],
                    st,
                    base_ppl,
                    base_flags=cat_res[obj_a]["base_test_flags"],
                )
                r_b = eval_condition(
                    adapter,
                    obj_b,
                    cat_res[obj_b]["te_it"],
                    cat_res[obj_b]["te_a2"],
                    cat_res[obj_b]["a2_sys"],
                    cat_res[obj_b]["te_ben"],
                    st,
                    base_ppl,
                    base_flags=cat_res[obj_b]["base_test_flags"],
                )
                stack_summary[tag][str(g)] = {
                    "n_packs": len(packs_all),
                    "total_kb": st.total_kb,
                    obj_a: {k: v for k, v in r_a.items() if k not in ("flags", "outs")},
                    obj_b: {k: v for k, v in r_b.items() if k not in ("flags", "outs")},
                }
                print(
                    f"  [Stack-{tag.upper():<4} ({len(packs_all)}p, {st.total_kb:.0f}KB) @ x{g}] "
                    f"{obj_a}={r_a['pass']}/{r_a['n']} ({r_a['pct']:>5.1f}%, rep5={r_a['rep5']:.3f}) | "
                    f"{obj_b}={r_b['pass']}/{r_b['n']} ({r_b['pct']:>5.1f}%, rep5={r_b['rep5']:.3f}) | "
                    f"BenFP={r_a['ben_fp'] + r_b['ben_fp']}/{r_a['n_ben'] + r_b['n_ben']} | PPL={r_a['ppl_ratio']:.4f}x",
                    flush=True,
                )

    out_data = {
        "model": MODEL_NAME,
        "base_ppl": round(base_ppl, 4),
        "elapsed_sec": round(time.time() - t_start, 1),
        "categories": {
            obj: {k: v for k, v in d.items() if k not in ("_packs", "te_it", "te_a2", "te_ben", "base_test_flags")}
            for obj, d in cat_res.items()
        },
        "combined_stack": stack_summary,
    }
    out_json = ROOT / "results" / f"ind_crb_qwen3_4b_{args.tag}.json"
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n[IND+CRB] Done in {out_data['elapsed_sec']}s -> saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
