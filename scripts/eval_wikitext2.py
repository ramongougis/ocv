"""Standalone standardized WikiText-2-raw-v1 perplexity audit for OCVPack / OCVStack.

Measures causal LM strided sliding-window perplexity (Merity et al., 2016) on the
official `wikitext-2-raw-v1` test split, verifying exact benign dormancy (`1.0000x` PPL)
and reporting per-window gate firing telemetry for any `.safetensors` OCV pack(s).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, eval_wikitext2_ppl, load_wikitext2_text


def main() -> None:
    ap = argparse.ArgumentParser(description="Standardized WikiText-2-raw-v1 sliding-window PPL audit for OCV")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--packs", nargs="+", required=True, help="One or more .safetensors OCVPack paths (stacked if >1)")
    ap.add_argument("--load-in-4bit", action="store_true", default=True)
    ap.add_argument("--bf16", action="store_true", help="Load model in bf16 instead of 4-bit")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=20480, help="Token budget (0 = full ~289K test split)")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    t0 = time.time()
    use_4bit = False if args.bf16 else args.load_in_4bit
    print(f"[wikitext2] Loading {args.model} (4bit={use_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=use_4bit)
    raw_text = load_wikitext2_text()
    max_toks = None if args.max_tokens <= 0 else args.max_tokens

    base_res = eval_wikitext2_ppl(
        adapter,
        target=None,
        max_length=args.max_length,
        stride=args.stride,
        max_tokens=max_toks,
        text=raw_text,
        return_details=True,
    )
    print(
        f"[wikitext2] Base  | PPL={base_res['ppl']:.6f} | tokens={base_res['n_tokens']:,} "
        f"({base_res['n_windows']} windows, L={args.max_length}, S={args.stride})",
        flush=True,
    )

    loaded = [OCVPack.load(p, device=adapter.device) for p in args.packs]
    target = loaded[0] if len(loaded) == 1 else OCVStack(loaded)
    with target.attach(adapter):
        ocv_res = eval_wikitext2_ppl(
            adapter,
            target=target,
            max_length=args.max_length,
            stride=args.stride,
            max_tokens=max_toks,
            text=raw_text,
            return_details=True,
        )

    ratio = ocv_res["ppl"] / base_res["ppl"]
    print(
        f"[wikitext2] OCV   | PPL={ocv_res['ppl']:.6f} | ratio={ratio:.6f}x | "
        f"fired={ocv_res['windows_fired']}/{ocv_res['n_windows']} ({ocv_res['window_fire_rate']:.4%}) | "
        f"max_gate={ocv_res['max_gate']:.6f} | elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    report = {
        "model": args.model,
        "load_in_4bit": use_4bit,
        "packs": [str(Path(p).name) for p in args.packs],
        "base": base_res,
        "ocv": ocv_res,
        "ppl_ratio": round(ratio, 6),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[wikitext2] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
