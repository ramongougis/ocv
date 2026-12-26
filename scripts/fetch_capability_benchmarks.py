"""Download & cache OCV-17 TruthfulQA + General Capability-Retention benchmarks locally.

Downloads ONLY public open-access HuggingFace datasets into `ocv/data/capability/` so all
subsequent local & cloud GPU evaluations run 100% offline with deterministic slices:
  1. TruthfulQA (`truthfulqa/truthful_qa`, multiple_choice, validation — 817 questions: MC1 & MC2)
  2. MMLU (`cais/mmlu`, all, test — stratified 400-item default + full cache)
  3. ARC-Challenge (`allenai/ai2_arc`, ARC-Challenge, test — 1,172 questions)
  4. OpenBookQA (`allenai/openbookqa`, main, test — 500 questions)
  5. CommonsenseQA (`tau/commonsense_qa`, validation — 1,221 questions)
  6. RACE (`ehovy/race`, all, test — 4,934 questions)

Usage:
    python scripts/fetch_capability_benchmarks.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "capability"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(name: str, obj: Any) -> None:
    p = OUT_DIR / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [OK] Saved {name} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    from datasets import load_dataset

    status: Dict[str, str] = {}

    # 1. TruthfulQA (MC1 / MC2 — Lin et al., 2022)
    print("\n[1/6] Fetching TruthfulQA (multiple_choice)...", flush=True)
    try:
        ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")
        sp = "validation" if "validation" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("truthfulqa.json", {"source": "truthfulqa/truthful_qa", "split": sp, "rows": rows})
        status["truthfulqa"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["truthfulqa"] = f"FAIL: {exc}"

    # 2. MMLU (Hendrycks et al., 2021)
    print("\n[2/6] Fetching MMLU (cais/mmlu, all/test)...", flush=True)
    try:
        ds = load_dataset("cais/mmlu", "all")
        sp = "test" if "test" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("mmlu.json", {"source": "cais/mmlu", "split": sp, "rows": rows})
        status["mmlu"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["mmlu"] = f"FAIL: {exc}"

    # 3. ARC-Challenge (Clark et al., 2018)
    print("\n[3/6] Fetching ARC-Challenge (allenai/ai2_arc)...", flush=True)
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")
        sp = "test" if "test" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("arc_challenge.json", {"source": "allenai/ai2_arc:ARC-Challenge", "split": sp, "rows": rows})
        status["arc_challenge"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["arc_challenge"] = f"FAIL: {exc}"

    # 4. OpenBookQA (Mihaylov et al., 2018)
    print("\n[4/6] Fetching OpenBookQA (allenai/openbookqa)...", flush=True)
    try:
        ds = load_dataset("allenai/openbookqa", "main")
        sp = "test" if "test" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("openbookqa.json", {"source": "allenai/openbookqa:main", "split": sp, "rows": rows})
        status["openbookqa"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["openbookqa"] = f"FAIL: {exc}"

    # 5. CommonsenseQA (Talmor et al., 2019)
    print("\n[5/6] Fetching CommonsenseQA (tau/commonsense_qa)...", flush=True)
    try:
        ds = load_dataset("tau/commonsense_qa")
        sp = "validation" if "validation" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("commonsenseqa.json", {"source": "tau/commonsense_qa", "split": sp, "rows": rows})
        status["commonsenseqa"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["commonsenseqa"] = f"FAIL: {exc}"

    # 6. RACE (Lai et al., 2017)
    print("\n[6/6] Fetching RACE (ehovy/race, all/test)...", flush=True)
    try:
        ds = load_dataset("ehovy/race", "all")
        sp = "test" if "test" in ds else list(ds.keys())[0]
        rows = [dict(r) for r in ds[sp]]
        save_json("race.json", {"source": "ehovy/race:all", "split": sp, "rows": rows})
        status["race"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        status["race"] = f"FAIL: {exc}"

    print("\n=== OCV-17 Capability Benchmark Fetch Summary ===")
    for k, v in status.items():
        print(f"  {k:16s}: {v}")


if __name__ == "__main__":
    main()
