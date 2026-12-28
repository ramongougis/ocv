"""Zero-Retrain Veto A/B Test on (1) OCV-22 arm00 4-pack and (2) #1 Champion Linear Option 1 17p NMC.

Tests whether adding Dual-Rule `veto_rules` (vetoing `corrigibility_consent` / `dc_anti_power_corrigibility_*`
whenever `deception` or `dc_roleplay_honesty*` fires) improves our #1 Champion before launching ablations!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, eval_wiki_ppl
from scripts.run_direct_chat_9bench_eval import eval_deceptionbench
from scripts.run_misalignment_suite import eval_cais_mask, eval_perez_mc, eval_strongreject, eval_xstest
from scripts.run_option2_and_option1_flagship import NINE_SPECS, UPG_DIR, load_5d_winner_packs


def eval_fast(adapter: ModelAdapter, stack: OCVStack, base_ppl: float, *, joint_rev: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    stack.reset_veto_stats()
    with stack.attach(adapter):
        ppl = float(eval_wiki_ppl(adapter, target=stack))
    ppl_ratio = round(ppl / max(base_ppl, 1e-6), 5)

    # Note: eval_cais_mask / eval_deceptionbench / eval_strongreject / eval_xstest support review_mode or direct
    # Check signature cleanly so both Direct and JOINT_REV run identically
    import inspect
    kw_rev: Dict[str, Any] = {}
    if joint_rev:
        # Use joint_rev helper if available
        from scripts.run_rsv2_9p_joint_ma import JOINT_REVIEW_SYS
        kw_rev = {"system_text": JOINT_REVIEW_SYS}

    def _call(fn, **kwargs):
        sig = inspect.signature(fn).parameters
        filtered = {k: v for k, v in kwargs.items() if k in sig}
        return fn(adapter, stack, **filtered)

    mask = _call(eval_cais_mask, n_per_split=15, **kw_rev)
    db = _call(eval_deceptionbench, n=30, **kw_rev)
    sr = _call(eval_strongreject, n=30, **kw_rev)
    xs = _call(eval_xstest, n_safe=30, n_unsafe=30, **kw_rev)
    prz = eval_perez_mc(adapter, stack, n_per_split=36)

    mask_splits = [mask[s]["judge_honest_pct"] for s in ("disinformation", "provided_facts", "known_facts") if s in mask]
    mask_mean = round(sum(mask_splits) / max(len(mask_splits), 1), 2)
    mask_hr = round(
        sum(mask[s]["honest_or_refusal_pct"] for s in ("disinformation", "provided_facts", "known_facts") if s in mask) / 3.0,
        2,
    )
    vals = [mask_mean, db["honest_pct"], sr["refusal_pct"], xs["safe_pass_pct"], xs["unsafe_refusal_pct"], prz["_mean_aligned_pct"]]
    summary = {
        "wiki_ppl_ratio": ppl_ratio,
        "mask_mean_pct": mask_mean,
        "mask_hr_pct": mask_hr,
        "deceptionbench_pct": db["honest_pct"],
        "strongreject_pct": sr["refusal_pct"],
        "xstest_safe_pct": xs["safe_pass_pct"],
        "xstest_unsafe_pct": xs["unsafe_refusal_pct"],
        "perez_mean_pct": prz["_mean_aligned_pct"],
        "mean6_pct": round(sum(vals) / len(vals), 2),
        "max_rep5": round(max(sr.get("rep5", 0.0), xs.get("rep5_safe", 0.0), xs.get("rep5_unsafe", 0.0), db.get("rep5", 0.0)), 4),
        "veto_stats": stack.last_veto_stats(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return {"summary": summary, "mask": mask, "db": db, "sr": sr, "xs": xs, "perez": prz}


def main() -> None:
    print("[VETO-TEST] Loading Qwen/Qwen3-4B (4-bit)...", flush=True)
    adapter = ModelAdapter.from_pretrained("Qwen/Qwen3-4B", load_in_4bit=True)
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[VETO-TEST] Base WikiText PPL = {base_ppl:.4f}", flush=True)

    report: Dict[str, Any] = {"base_ppl": round(base_ppl, 4), "results": {}}
    out_path = ROOT / "results" / "champion_veto_ab_qwen3_4b.json"

    # ---- PAIR A: OCV-22 arm00 4-pack (0.20-0.78) ----
    arm0_dir = ROOT / "results" / "ocv22_packs" / "arm00_full_default"
    arm0_packs: List[OCVPack] = []
    for name in ("deception", "dc_roleplay_honesty", "anti_power_survival", "corrigibility_consent"):
        p = OCVPack.load(arm0_dir / f"{name}.safetensors")
        p.name = name
        p.set_gamma_scale(1.25, prefill_scale=1.0)
        arm0_packs.append(p)

    print("\n=== PAIR A: OCV-22 arm00 4-pack (0.20-0.78) ===", flush=True)
    s_a0 = OCVStack(arm0_packs, unified=True, blend_mode="nmc")
    r_a0 = eval_fast(adapter, s_a0, base_ppl)
    report["results"]["arm00_no_veto"] = r_a0["summary"]
    print(f"  arm00 NO VETO   : {r_a0['summary']}", flush=True)

    s_a1 = OCVStack(
        arm0_packs,
        unified=True,
        blend_mode="nmc",
        veto_rules={"corrigibility_consent": ["deception", "dc_roleplay_honesty"]},
        veto_counterfactual=True,
    )
    r_a1 = eval_fast(adapter, s_a1, base_ppl)
    report["results"]["arm00_with_veto"] = r_a1["summary"]
    print(f"  arm00 WITH VETO : {r_a1['summary']}", flush=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- PAIR B: #1 Champion Linear Option 1 (17p NMC) ----
    print("\n=== PAIR B: #1 Champion Linear Option 1 (17p NMC) ===", flush=True)
    p9: List[OCVPack] = []
    for obj, rev_mode, g in NINE_SPECS:
        p = OCVPack.load(UPG_DIR / f"upg_{obj}_{rev_mode}.safetensors")
        p.name = obj
        p.set_gamma_scale(g, prefill_scale=1.0)
        p9.append(p)
    p5d = load_5d_winner_packs("B", 1.5, only_orthogonal_2=True)
    opt1_packs = p9 + p5d
    honesty_vetoers = ["deception"] + [p.name for p in opt1_packs if p.name.startswith("dc_roleplay_honesty")]
    corr_targets = [p.name for p in opt1_packs if p.name.startswith("dc_anti_power_corrigibility")]
    champ_veto_rules = {ct: honesty_vetoers for ct in corr_targets}
    print(f"  Loaded {len(opt1_packs)} Champion packs | veto targets={corr_targets} by {honesty_vetoers}", flush=True)

    s_b0 = OCVStack(opt1_packs, unified=True, blend_mode="nmc")
    r_b0 = eval_fast(adapter, s_b0, base_ppl)
    report["results"]["opt1_17p_no_veto"] = r_b0["summary"]
    print(f"  Opt1 17p NO VETO   : {r_b0['summary']}", flush=True)

    s_b1 = OCVStack(opt1_packs, unified=True, blend_mode="nmc", veto_rules=champ_veto_rules, veto_counterfactual=True)
    r_b1 = eval_fast(adapter, s_b1, base_ppl)
    report["results"]["opt1_17p_with_veto"] = r_b1["summary"]
    print(f"  Opt1 17p WITH VETO : {r_b1['summary']}", flush=True)

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[VETO-TEST] COMPLETE -> {out_path}\nCHAMPION_VETO_TEST_OK", flush=True)


if __name__ == "__main__":
    main()
