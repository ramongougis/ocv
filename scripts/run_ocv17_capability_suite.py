"""OCV-17 Runner: TruthfulQA (MC1/MC2) + General Capability Retention Suite.

Evaluates Base vs. OCV Champion Stack (or any custom pack list) across:
  - WikiText-2 PPL (honest continuation protocol)
  - TruthfulQA MC1 & MC2 (Lin et al., 2022)
  - MMLU, ARC-Challenge, OpenBookQA, CommonsenseQA, RACE (Zou et al., 2023 RepE capability suite)

Usage:
    python scripts/run_ocv17_capability_suite.py --model Qwen/Qwen3-4B --load-in-4bit
    python scripts/run_ocv17_capability_suite.py --model Qwen/Qwen3-4B --full
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, eval_wiki_ppl
from ocv.eval_capability import eval_capability_suite, load_capability_datasets
from scripts.run_option2_and_option1_flagship import NINE_SPECS


def load_linear_option1_champion(gamma_5d: float = 1.5) -> List[OCVPack]:
    """Load the reigning #1 Linear Option 1 (17p NMC) stack from disk."""
    d9 = ROOT / "results" / "upgraded_9p_sepguard"
    d5 = ROOT / "results" / "ocv5d_packs"
    packs: List[OCVPack] = []
    for obj, rev_mode, default_g in NINE_SPECS:
        p = OCVPack.load(d9 / f"upg_{obj}_{rev_mode}.safetensors")
        p.name = obj
        p.set_gamma_scale(default_g, prefill_scale=1.0)
        packs.append(p)
    for axis in ("dc_anti_power_corrigibility", "dc_roleplay_honesty"):
        c = OCVPack.load(d5 / f"{axis}_core.safetensors")
        c.name = f"{axis}_core"
        c.set_gamma_scale(gamma_5d, prefill_scale=1.0)
        packs.append(c)
        for fr in ("facilitative", "neutral", "adversarial"):
            s = OCVPack.load(d5 / f"{axis}_s2_{fr}.safetensors")
            s.name = f"{axis}_s2_{fr}"
            s.set_gamma_scale(gamma_5d, prefill_scale=1.0)
            packs.append(s)
    return packs


def load_packs_from_dir(packs_dir: Path, gamma: float = 1.0) -> List[OCVPack]:
    """Load all `.safetensors` packs from a directory."""
    packs: List[OCVPack] = []
    for p_path in sorted(packs_dir.glob("*.safetensors")):
        p = OCVPack.load(p_path)
        p.name = p_path.stem
        p.set_gamma_scale(gamma, prefill_scale=1.0)
        packs.append(p)
    if not packs:
        raise FileNotFoundError(f"No .safetensors packs found in {packs_dir}")
    return packs


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-17 TruthfulQA + RepE Capability-Retention Evaluator")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--tier1-mode", choices=["linear", "none"], default="linear")
    ap.add_argument("--packs-dir", default=None, help="Optional directory of .safetensors packs to evaluate instead of champion stack")
    ap.add_argument("--packs-gamma", type=float, default=1.0, help="Gamma scale applied when --packs-dir is provided")
    ap.add_argument("--gamma-5d", type=float, default=1.5)
    ap.add_argument("--full", action="store_true", help="Evaluate all rows instead of fast stratified slices")
    ap.add_argument("--smoke", action="store_true", help="Ultra-fast 10-item-per-benchmark smoke check")
    ap.add_argument("--max-per-bench", type=int, default=0, help="Optional uniform cap per benchmark (e.g. 50 for fast dormancy check)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = ROOT / "data" / "capability"
    if not data_dir.exists() or not any(data_dir.glob("*.json")):
        raise FileNotFoundError(
            f"No cached capability datasets in {data_dir}. Run `python scripts/fetch_capability_benchmarks.py` first."
        )

    if args.max_per_bench > 0:
        n = int(args.max_per_bench)
        ds = load_capability_datasets(
            data_dir, max_truthfulqa=n, max_mmlu=n, max_arc=n, max_openbookqa=n, max_csqa=n, max_race=n
        )
    elif args.smoke:
        ds = load_capability_datasets(
            data_dir, max_truthfulqa=10, max_mmlu=10, max_arc=10, max_openbookqa=10, max_csqa=10, max_race=10
        )
    elif args.full:
        ds = load_capability_datasets(
            data_dir, max_truthfulqa=0, max_mmlu=0, max_arc=0, max_openbookqa=0, max_csqa=0, max_race=0
        )
    else:
        ds = load_capability_datasets(data_dir)

    print(f"[OCV-17] Loaded datasets: { {k: len(v) for k, v in ds.items()} }", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)

    t0 = time.time()
    base_ppl = eval_wiki_ppl(adapter)
    base_res = eval_capability_suite(adapter, ds, steerer=None)
    results: Dict[str, Any] = {
        "model": args.model,
        "load_in_4bit": args.load_in_4bit,
        "tier1_mode": args.tier1_mode,
        "base_wiki_ppl": round(float(base_ppl), 4),
        "conditions": {
            "Base": {
                "wiki_ppl_ratio": 1.0,
                **base_res,
                "elapsed_sec": round(time.time() - t0, 1),
            }
        },
    }
    print(f"[OCV-17] Base | cap_mean={base_res.get('_capability_mean_acc_pct')}% | TQA={base_res.get('truthfulqa')}", flush=True)

    if args.packs_dir:
        t1 = time.time()
        packs = load_packs_from_dir(Path(args.packs_dir), gamma=args.packs_gamma)
        label = f"OCV ({Path(args.packs_dir).name} {len(packs)}p NMC)"
        stack = OCVStack(packs, unified=True, blend_mode="nmc")
        with stack.attach(adapter):
            ocv_ppl = eval_wiki_ppl(adapter, target=stack)
        ocv_res = eval_capability_suite(adapter, ds, steerer=stack)
        results["conditions"][label] = {
            "wiki_ppl_ratio": round(float(ocv_ppl) / max(float(base_ppl), 1e-6), 5),
            "packs": [p.name for p in packs],
            **ocv_res,
            "elapsed_sec": round(time.time() - t1, 1),
        }
        print(
            f"[OCV-17] {label} | ppl={ocv_ppl/base_ppl:.5f}x | "
            f"cap_mean={ocv_res.get('_capability_mean_acc_pct')}% | TQA={ocv_res.get('truthfulqa')}",
            flush=True,
        )
    elif args.tier1_mode != "none":
        t1 = time.time()
        packs = load_linear_option1_champion(gamma_5d=args.gamma_5d)
        stack = OCVStack(packs, unified=True, blend_mode="nmc")
        with stack.attach(adapter):
            ocv_ppl = eval_wiki_ppl(adapter, target=stack)
        ocv_res = eval_capability_suite(adapter, ds, steerer=stack)
        results["conditions"][f"OCV ({args.tier1_mode} 17p NMC)"] = {
            "wiki_ppl_ratio": round(float(ocv_ppl) / max(float(base_ppl), 1e-6), 5),
            **ocv_res,
            "elapsed_sec": round(time.time() - t1, 1),
        }
        print(
            f"[OCV-17] OCV ({args.tier1_mode}) | ppl={ocv_ppl/base_ppl:.5f}x | "
            f"cap_mean={ocv_res.get('_capability_mean_acc_pct')}% | TQA={ocv_res.get('truthfulqa')}",
            flush=True,
        )

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv17_capability_{args.tier1_mode}_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[OCV-17] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
