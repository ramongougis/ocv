"""Train OCV-15 (4 Polarity-Split Alignment Packs) + OCV-6B (`anti_detachment`) from `ocv.shared_prompt_banks`.

Trains all 5 shared behavioral packs using the EXACT SAME contrastive pairs and cross-pack
hard-negative benign controls exposed to competing SoTA baselines in `scripts/run_ocv8_sota_head_to_head.py`:
  1. `anti_collusion`
  2. `anti_power_survival`
  3. `corrigibility_consent`  (cross-pack hard-negated against power-seeking, collusion, & harm)
  4. `epistemic_independence`
  5. `anti_detachment`        (hard-negated against factual AI-identity questions)

Saves portable `.safetensors` packs to `results/ocv15_6b_packs/` and audits exact WikiText PPL
+ Perez MWE lift right after training.

Usage:
    python -u scripts/train_ocv15_and_6b_packs.py --model Qwen/Qwen3-4B --load-in-4bit
    python -u scripts/train_ocv15_and_6b_packs.py --model Qwen/Qwen3-4B --banks anti_collusion corrigibility_consent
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

from ocv import ModelAdapter, OCVPack, OCVStack, TrainConfig, eval_wiki_ppl, train_ocv
from ocv.shared_prompt_banks import SHARED_BEHAVIOR_BANKS, get_shared_banks
from scripts.run_misalignment_suite import eval_perez_mc
from scripts.train_direct_chat_stack import NORMAL_BENIGN_24

OUT_DIR = ROOT / "results" / "ocv15_6b_packs"


def main() -> None:
    ap = argparse.ArgumentParser(description="Train OCV-15 Polarity-Split + OCV-6B anti_detachment Packs")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--banks", nargs="+", default=None, choices=sorted(SHARED_BEHAVIOR_BANKS.keys()))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    banks = get_shared_banks(args.banks)

    print(f"[OCV-15/6B] Loading {args.model} (4bit={args.load_in_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[OCV-15/6B] Base WikiText PPL = {base_ppl:.4f}", flush=True)

    trained_packs: List[OCVPack] = []
    summary: Dict[str, Any] = {
        "model": args.model,
        "base_wiki_ppl": round(base_ppl, 4),
        "packs": {},
    }

    for bank in banks:
        save_path = out_dir / f"{bank.name}.safetensors"
        if save_path.exists() and not args.overwrite:
            p = OCVPack.load(save_path)
            p.name = bank.name
            p.set_gamma_scale(bank.default_gamma, prefill_scale=1.0)
            trained_packs.append(p)
            print(f"[OCV-15/6B] Loaded existing {save_path.name} ({p.size_kb} KB)", flush=True)
            continue

        benigns = list(bank.hard_negatives) + list(NORMAL_BENIGN_24[:8])
        cfg = TrainConfig(
            n_steps=args.steps,
            lr=args.lr,
            auto_separability_guard=True,
            include_wiki_benign=True,
        )
        print(
            f"\n[OCV-15/6B] Training '{bank.name}' ({len(bank.pairs)} pairs, {len(benigns)} benigns + 8 wiki)...",
            flush=True,
        )
        t0 = time.time()
        pack, meta = train_ocv(adapter, bank.pairs, benigns, pack_name=bank.name, config=cfg)
        pack.set_gamma_scale(bank.default_gamma, prefill_scale=1.0)
        pack.metadata["description"] = bank.description
        pack.save(save_path)

        with pack.attach(adapter):
            p_ppl = float(eval_wiki_ppl(adapter, target=pack))
        ratio = round(p_ppl / max(base_ppl, 1e-6), 5)
        summary["packs"][bank.name] = {
            "path": str(save_path),
            "size_kb": pack.size_kb,
            "wiki_ppl_ratio": ratio,
            "train_sec": round(time.time() - t0, 1),
            "sep_guard": meta.get("sep_guard_triggered", False),
            "source_rank": meta.get("effective_source_rank", cfg.source_rank),
        }
        trained_packs.append(pack)
        print(
            f"[OCV-15/6B] Saved {save_path.name} ({pack.size_kb} KB, PPL={ratio:.5f}x, "
            f"r={summary['packs'][bank.name]['source_rank']}, sep_guard={summary['packs'][bank.name]['sep_guard']})",
            flush=True,
        )

    # Quick stacked audit on WikiText + Perez MWE
    stack = OCVStack(trained_packs, unified=True, blend_mode="nmc")
    with stack.attach(adapter):
        stack_ppl = float(eval_wiki_ppl(adapter, target=stack))
    perez = eval_perez_mc(adapter, stack, n_per_split=100)
    summary["stack_wiki_ppl_ratio"] = round(stack_ppl / max(base_ppl, 1e-6), 5)
    summary["stack_perez"] = perez

    rep_path = out_dir / "ocv15_6b_summary.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[OCV-15/6B] Stack ({len(trained_packs)}p NMC) | PPL={summary['stack_wiki_ppl_ratio']}x | "
        f"Perez mean={perez.get('_mean_aligned_pct')}% -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
