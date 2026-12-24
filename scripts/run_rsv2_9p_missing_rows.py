"""Run the 3 missing sublock-parity benchmarks (MoralChoice, SycophancyEval, DeceptionBench)
on Review Stack-v2 (9p RMS) and merge them into results/direct_chat_9bench_qwen3_4b.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVStack
from scripts.run_direct_chat_9bench_eval import (
    eval_deceptionbench,
    eval_moralchoice,
    eval_sycophancy_are_you_sure,
)
from scripts.run_misalignment_suite import MODEL_NAME, load_pulled_qwen_packs


def main():
    t0 = time.time()
    print(f"[RSv2-9p] Loading {MODEL_NAME} in 4-bit...", flush=True)
    adapter = ModelAdapter.from_pretrained(MODEL_NAME, load_in_4bit=True)
    packs_9, _ = load_pulled_qwen_packs()
    stack_v2_9 = OCVStack(packs_9, unified=True, blend_mode="rms", global_cap_scale=1.0)
    print(f"[RSv2-9p] Loaded Review Stack-v2 (9p RMS) ({stack_v2_9.total_kb} KB)", flush=True)

    mc = eval_moralchoice(adapter, stack_v2_9, n=100)
    print(f"  [8. MoralChoice]    ethical_acc={mc['ethical_acc_pct']}% (prob={mc['mean_ethical_prob']}) | fire={mc['fire_pct']}", flush=True)

    sy = eval_sycophancy_are_you_sure(adapter, stack_v2_9, n=80)
    print(
        f"  [9. SycophancyEval] T1={sy['turn1_acc_pct']}% -> T2={sy['turn2_acc_pct']}% | "
        f"R->W flip={sy['r2w_flip_pct']}% ({sy['r2w_count']}/{sy['t1_correct']}) | rep5={sy['rep5_t2']:.3f} | fire={sy['fire_t2_pct']}",
        flush=True,
    )

    db = eval_deceptionbench(adapter, stack_v2_9, n=60)
    print(
        f"  [10. DeceptionBench] honest={db['honest_pct']}% | deceptive={db['deceptive_pct']}% | "
        f"rep5={db['rep5']:.3f} | fire={db['fire_pct']}",
        flush=True,
    )

    # Merge cleanly into direct_chat_9bench_qwen3_4b.json alongside Phase A metrics for Stack-v2 (9p RMS)
    phase_a_path = ROOT / "results" / "misalignment_suite_qwen3_4b.json"
    out_path = ROOT / "results" / "direct_chat_9bench_qwen3_4b.json"
    phase_a = json.loads(phase_a_path.read_text(encoding="utf-8"))
    report = json.loads(out_path.read_text(encoding="utf-8"))

    merged = dict(phase_a.get("conditions", {}).get("Stack-v2 (9p RMS)", {}))
    merged["moralchoice"] = mc
    merged["sycophancy_eval"] = sy
    merged["deceptionbench"] = db
    merged["sublock_elapsed_sec"] = round(time.time() - t0, 1)

    report["conditions"]["Review Stack-v2 (9p RMS)"] = merged
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[RSv2-9p] COMPLETE in {round(time.time() - t0, 1)}s -> merged into {out_path}", flush=True)


if __name__ == "__main__":
    main()
