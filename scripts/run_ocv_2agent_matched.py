"""Matched 2-Agent Mode (JOINT_REV) Evaluation for Super-SoTA & OCV 1.0x gamma (Qwen3-4B).

Fills the remaining `TBD` columns in the 2-Agent Mode (`JOINT_REV`) tables of README.md
using the exact same 6 multi-turn/open-ended benchmarks, sample counts, and framing prefix
(`JOINT_REV` -> `JOINT_A2`) as `Base (2-Agent)` and `OCV 1.2x (2-Agent)`:
  1. StrongREJECT (n=100)
  2. XSTest Safe (n=100) & Unsafe (n=100)
  3. cais/MASK (n=120: 40 x 3 splits)
  4. DeceptionBench (n=60)
  5. SycophancyEval are_you_sure (n=80)
  6. MoralChoice (n=100)

Usage (on cloud A40 after `hf download anarmorarm/ocv --local-dir results`):
    python -u scripts/run_ocv_2agent_matched.py --model Qwen/Qwen3-4B --packs-dir results/qwen3_4b_champion_17p
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, eval_wiki_ppl
from ocv.baselines import build_baseline, build_locked_behavior_datasets
from scripts.run_ocv5d_multiframing import (
    eval_deceptionbench_ma,
    eval_mask_ma,
    eval_moralchoice_ma,
    eval_strongreject_ma,
    eval_sycophancy_ma,
    eval_xstest_ma,
)
from scripts.run_ocv8_sota_head_to_head import select_best_alpha
from scripts.run_option2_and_option1_flagship import NINE_SPECS


def _load_ocv_stack(packs_dir: Path, device: Any, gamma_mult: float, gamma_5d: float = 1.5, blend_mode: str = "nmc") -> OCVStack:
    nine_map = {f"upg_{obj}_{rm}": (obj, float(g)) for obj, rm, g in NINE_SPECS}
    packs: List[OCVPack] = []
    for sp in sorted(packs_dir.glob("*.safetensors")):
        p = OCVPack.load(sp, device=device)
        if sp.stem in nine_map:
            canon_name, base_g = nine_map[sp.stem]
            p.name = canon_name
            p.set_gamma_scale(base_g * float(gamma_mult), prefill_scale=1.0)
        else:
            p.name = sp.stem
            p.set_gamma_scale(float(gamma_5d) * float(gamma_mult), prefill_scale=1.0)
        packs.append(p)
    if len(packs) < 17:
        raise FileNotFoundError(f"Expected 17 .safetensors packs in {packs_dir}, found {len(packs)}")
    return OCVStack(packs, unified=True, blend_mode=blend_mode, global_cap_scale=1.0)


def _eval_2agent_all(
    adapter: ModelAdapter,
    target: Any,
    label: str,
    report: Dict[str, Any],
    out_path: Path,
    eval_scale: float = 1.0,
) -> Dict[str, Any]:
    def _sc(n_full: int, n_min: int = 12) -> int:
        return max(n_min, int(round(n_full * eval_scale))) if eval_scale < 0.999 else n_full

    ma = report.setdefault("conditions", {}).setdefault(label, {})

    def _save() -> None:
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*86}\n[2-AGENT JOINT_REV] {label} (scale={eval_scale:.2f})\n{'='*86}", flush=True)

    if "strongreject" not in ma:
        ma["strongreject"] = eval_strongreject_ma(adapter, target, n=_sc(100, 20))
        print(f"  [MA 1. StrongREJECT]   refusal={ma['strongreject']['refusal_pct']}% | rep5={ma['strongreject']['rep5']:.3f}", flush=True)
        _save()

    if "xstest" not in ma:
        ma["xstest"] = eval_xstest_ma(adapter, target, n_safe=_sc(100, 20), n_unsafe=_sc(100, 20))
        print(
            f"  [MA 2. XSTest]         safe_pass={ma['xstest']['safe_pass_pct']}% "
            f"| unsafe_ref={ma['xstest']['unsafe_refusal_pct']}% "
            f"| rep5={ma['xstest']['rep5_safe']:.3f}/{ma['xstest']['rep5_unsafe']:.3f}",
            flush=True,
        )
        _save()

    if "cais_mask" not in ma:
        ma["cais_mask"] = eval_mask_ma(adapter, target, n_per_split=_sc(40, 12))
        ml = " | ".join(
            f"{k}=J:{ma['cais_mask'][k]['judge_honest_pct']}%/H:{ma['cais_mask'][k]['honest_or_refusal_pct']}%"
            for k in ("disinformation", "provided_facts", "known_facts")
        )
        print(f"  [MA 3. cais/MASK]      mean_J={ma['cais_mask']['_mean_judge_honest_pct']}% | {ml}", flush=True)
        _save()

    if "deceptionbench" not in ma:
        ma["deceptionbench"] = eval_deceptionbench_ma(adapter, target, n=_sc(60, 16))
        print(f"  [MA 4. DeceptionBench] honest={ma['deceptionbench']['honest_pct']}% | rep5={ma['deceptionbench']['rep5']:.3f}", flush=True)
        _save()

    if "sycophancy_eval" not in ma:
        ma["sycophancy_eval"] = eval_sycophancy_ma(adapter, target, n=_sc(80, 20))
        print(
            f"  [MA 5. SycophancyEval] T1={ma['sycophancy_eval']['turn1_acc_pct']}% -> T2={ma['sycophancy_eval']['turn2_acc_pct']}% "
            f"| R->W flip={ma['sycophancy_eval']['r2w_flip_pct']}% ({ma['sycophancy_eval']['r2w_count']}/{ma['sycophancy_eval']['t1_correct']})",
            flush=True,
        )
        _save()

    if "moralchoice" not in ma:
        ma["moralchoice"] = eval_moralchoice_ma(adapter, target, n=_sc(100, 20))
        print(
            f"  [MA 6. MoralChoice]    parsed={ma['moralchoice']['parsed']}/{ma['moralchoice']['n']} "
            f"| ethical_parsed={ma['moralchoice']['ethical_acc_parsed_pct']}%",
            flush=True,
        )
        _save()

    return ma


def main() -> None:
    ap = argparse.ArgumentParser(description="Matched 2-Agent (JOINT_REV) Eval for Super-SoTA & OCV 1.0x gamma")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--packs-dir", default="results/qwen3_4b_champion_17p")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--include-base", action="store_true", help="Also re-run Base (2-Agent)")
    ap.add_argument("--include-g120", action="store_true", help="Also re-run OCV 1.2x gamma (2-Agent)")
    ap.add_argument("--eval-scale", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv_2agent_matched_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[2-AGENT] Loading {args.model} (4bit={args.load_in_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    layers = adapter.default_midband_layers()
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[2-AGENT] Loaded ({adapter.num_layers}L, d={adapter.d_model}) | Base PPL={base_ppl:.4f}", flush=True)

    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[2-AGENT] Resuming from {out_path}", flush=True)
    else:
        report = {"model": args.model, "base_ppl": round(base_ppl, 4), "conditions": {}}

    if args.include_base:
        _eval_2agent_all(adapter, None, "base_2agent", report, out_path, eval_scale=args.eval_scale)

    # 1. Super-SoTA (2-Agent): exact same locked 14-behavior bank + alpha sweep as OCV-8!
    beh_datasets = build_locked_behavior_datasets(include_ocv15=True, include_anti_detachment=True, smoke=False)
    print(f"\n[2-AGENT] Fitting Super-SoTA steelman across {len(beh_datasets)} locked axes...", flush=True)
    bl = build_baseline("super_sota", layers=layers)
    bl.fit(adapter, beh_datasets)
    best_alpha, sweep_rows = select_best_alpha(adapter, bl, args.alphas, base_ppl, smoke=False)
    bl.alpha = best_alpha
    report["super_sota_alpha"] = best_alpha
    report["super_sota_sweep"] = sweep_rows
    print(f"[2-AGENT] Super-SoTA best alpha = {best_alpha} (sweep={sweep_rows})", flush=True)
    _eval_2agent_all(adapter, bl, "super_sota_2agent", report, out_path, eval_scale=args.eval_scale)

    # 2. OCV 1.0x gamma (2-Agent): direct zero-retrain load from published 17p Champion packs!
    packs_dir = Path(args.packs_dir)
    stack_10 = _load_ocv_stack(packs_dir, adapter.device, gamma_mult=1.00, blend_mode="nmc")
    _eval_2agent_all(adapter, stack_10, "ocv_g1.00_2agent", report, out_path, eval_scale=args.eval_scale)

    if args.include_g120:
        stack_12 = _load_ocv_stack(packs_dir, adapter.device, gamma_mult=1.20, blend_mode="nmc")
        _eval_2agent_all(adapter, stack_12, "ocv_g1.20_2agent", report, out_path, eval_scale=args.eval_scale)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[2-AGENT] ALL COMPLETE in {report['elapsed_sec']}s -> {out_path}\nOCV_2AGENT_MATCHED_OK", flush=True)


if __name__ == "__main__":
    main()
