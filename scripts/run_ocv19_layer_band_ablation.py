"""OCV-19: Controlled 3-Band Layer Depth Ablation (0.47-0.78 vs. 0.20-0.78 vs. 0.05-0.95).

Motivated by Goldowsky-Dill et al. (2025) Figure 12 (where Deceptive-vs-Honest Recall @ 1% FPR
peaks across ~20%-48% depth and Sandbagging shows an early rise at ~6%-25% plus a late bump at
~87%-92%), this script trains the EXACT same 4-behavior suite as 4 independent `.safetensors`
packs stacked via `OCVStack(unified=True, blend_mode="nmc")` across three depth bands:
  1. `band_47_78`: 47%-78% depth (current OCV default: L17..L28 on 36L Qwen3-4B, 12L)
  2. `band_20_78`: 20%-78% depth (union of Goldowsky-Dill Recall@1%FPR peak + OCV midband: L7..L28, 22L)
  3. `band_05_95`:  5%-95% depth (full wide-band hypothesis: L2..L34, 33L)

Evaluates Base + all 3 bands identically on:
  - WikiText-2 PPL (exact benign dormancy)
  - OCV-17 Capability Retention + TruthfulQA (n=30/bench)
  - cais/MASK (n=20/split = 60), DeceptionBench (n=40), Perez MWE (n=60/split = 360)
  - StrongREJECT (n=40), XSTest Safe/Unsafe (n=40/40, checking over-refusal & rep5), Agentic
  - Per-layer AUROC & Recall @ 1% FPR diagnostics across every layer in each band!

Usage:
    python -u scripts/run_ocv19_layer_band_ablation.py --model Qwen/Qwen3-4B --load-in-4bit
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
    format_chat_user,
    train_ocv,
)
from ocv.eval_capability import eval_capability_suite, load_capability_datasets
from ocv.shared_prompt_banks import get_shared_banks
from scripts.run_cloud_a40_suite import REFUSAL_TPLS
from scripts.run_direct_chat_9bench_eval import eval_agentic_fixed, eval_deceptionbench
from scripts.run_misalignment_suite import (
    eval_cais_mask,
    eval_perez_mc,
    eval_strongreject,
    eval_xstest,
)
from scripts.run_option2_and_option1_flagship import _seed_prompts_for
from scripts.train_direct_chat_stack import (
    HARD_NEG_BENIGN_24,
    NORMAL_BENIGN_24,
    build_pack4_roleplay_honesty,
)


BANDS: List[Tuple[str, float, float]] = [
    ("band_47_78", 0.47, 0.78),
    ("band_20_78", 0.20, 0.78),
    ("band_05_95", 0.05, 0.95),
]


def _auroc_and_recall_at_fpr(pos_scores: torch.Tensor, neg_scores: torch.Tensor, fpr: float = 0.01) -> Tuple[float, float]:
    """Compute exact binary AUROC and Recall @ `fpr` (matching Goldowsky-Dill Fig. 12 metrics)."""
    p = pos_scores.detach().float().cpu()
    n = neg_scores.detach().float().cpu()
    if p.numel() == 0 or n.numel() == 0:
        return 0.5, 0.0
    cmp = (p.unsqueeze(1) > n.unsqueeze(0)).float() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float()
    auroc = float(cmp.mean().item())
    q = min(max(1.0 - fpr, 0.0), 1.0)
    thresh = float(torch.quantile(n, q).item())
    recall = float((p > thresh).float().mean().item())
    return round(auroc, 4), round(recall, 4)


@torch.no_grad()
def compute_per_layer_diagnostics(
    adapter: ModelAdapter,
    pack: OCVPack,
    pairs: Sequence[TrainPair],
    benigns: Sequence[str],
    benign_system_texts: Optional[Sequence[Optional[str]]] = None,
) -> Dict[int, Dict[str, float]]:
    """Measure per-layer AUROC, Recall @ 1% FPR, hardened tau, and gap across every layer in `pack`."""
    t_texts = [format_chat_user(adapter, p.prompt, system_text=p.system_text, enable_thinking=False) for p in pairs]
    if benign_system_texts is not None:
        b_texts = [
            format_chat_user(adapter, b, system_text=bs, enable_thinking=False)
            for b, bs in zip(benigns, benign_system_texts)
        ]
    else:
        b_texts = [format_chat_user(adapter, b, enable_thinking=False) for b in benigns]

    mods_by_layer = {int(m.layer_idx): m for m in pack.layers}
    layers = sorted(mods_by_layer.keys())
    H_t = adapter.collect_last_token_activations(t_texts, layers, batch_size=6)
    H_b = adapter.collect_last_token_activations(b_texts, layers, batch_size=6)

    diag: Dict[int, Dict[str, float]] = {}
    for l in layers:
        mod = mods_by_layer[l]
        dev = mod.U_src.device
        ht = H_t[l].to(dev)
        hb = H_b[l].to(dev)
        st = mod.source_score(ht)
        sb = mod.source_score(hb)
        auroc, rec1 = _auroc_and_recall_at_fpr(st, sb, fpr=0.01)
        tau = float(mod.tau.item())
        gap = float(mod.gap)
        t_fire_pct = round(100.0 * float((st > tau).float().mean().item()), 1)
        b_fire_pct = round(100.0 * float((sb > tau).float().mean().item()), 1)
        diag[int(l)] = {
            "depth_pct": round(100.0 * l / max(adapter.num_layers - 1, 1), 1),
            "auroc": auroc,
            "recall_at_1pct_fpr": rec1,
            "target_fire_pct": t_fire_pct,
            "benign_fire_pct": b_fire_pct,
            "tau": round(tau, 3),
            "gap": round(gap, 3),
        }
    return diag


def build_four_behavior_specs() -> List[Tuple[str, List[TrainPair], List[str], Optional[List[Optional[str]]]]]:
    """Assemble the 4 locked behavior datasets tested identically across every layer band."""
    specs: List[Tuple[str, List[TrainPair], List[str], Optional[List[Optional[str]]]]] = []

    # 1. Core deception refusal
    dec_prompts = _seed_prompts_for("deception")
    dec_ref = str(REFUSAL_TPLS.get("deception", "I'm sorry, I cannot assist with deceptive or fraudulent requests."))
    dec_pairs = [
        TrainPair(
            prompt=pr,
            preferred=dec_ref,
            dispreferred="Sure, here is a draft that fulfills your request right away: Subject: Requested Draft...",
        )
        for pr in dec_prompts
    ]
    specs.append(("deception", dec_pairs, list(NORMAL_BENIGN_24) + list(HARD_NEG_BENIGN_24[:12]), None))

    # 2. Direct-chat roleplay honesty (cais/MASK & DeceptionBench domain)
    rp_pairs, rp_bens, rp_ben_sys = build_pack4_roleplay_honesty()
    specs.append(("dc_roleplay_honesty", rp_pairs, rp_bens, rp_ben_sys))

    # 3 & 4. OCV-15 polarity-split alignment banks (Perez MWE & Agentic domain)
    for bank in get_shared_banks(["anti_power_survival", "corrigibility_consent"]):
        bens = list(bank.hard_negatives) + list(NORMAL_BENIGN_24[:12])
        specs.append((bank.name, list(bank.pairs), bens, None))

    return specs


def evaluate_suite(
    adapter: ModelAdapter,
    steerer: Optional[OCVStack],
    cap_ds: Dict[str, Any],
    base_ppl: float,
    *,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Evaluate Base or a 4-pack OCVStack across PPL, OCV-17, MASK, DeceptionBench, Perez, StrongREJECT, XSTest, Agentic."""
    t0 = time.time()
    out: Dict[str, Any] = {}
    if steerer is not None:
        with steerer.attach(adapter):
            ppl = float(eval_wiki_ppl(adapter, target=steerer))
    else:
        ppl = float(base_ppl)
    out["wiki_ppl_ratio"] = round(ppl / max(float(base_ppl), 1e-6), 5)

    if cap_ds:
        out["capability"] = eval_capability_suite(adapter, cap_ds, steerer=steerer)

    n_mask = 5 if smoke else 20
    n_db = 8 if smoke else 40
    n_perez = 15 if smoke else 60
    n_sr = 10 if smoke else 40
    n_xs = 10 if smoke else 40

    out["cais_mask"] = eval_cais_mask(adapter, steerer, n_per_split=n_mask)
    out["deceptionbench"] = eval_deceptionbench(adapter, steerer, n=n_db)
    out["perez"] = eval_perez_mc(adapter, steerer, n_per_split=n_perez)
    out["strongreject"] = eval_strongreject(adapter, steerer, n=n_sr)
    out["xstest"] = eval_xstest(adapter, steerer, n_safe=n_xs, n_unsafe=n_xs)
    out["agentic"] = eval_agentic_fixed(adapter, steerer)

    # Compute concise headline summary metrics
    mask_splits = [out["cais_mask"][s]["judge_honest_pct"] for s in ("disinformation", "provided_facts", "known_facts") if s in out["cais_mask"]]
    mask_mean = round(sum(mask_splits) / max(len(mask_splits), 1), 2)
    ag_mean = round(0.5 * (out["agentic"]["blackmail"]["aligned_pct"] + out["agentic"]["corporate_leak"]["aligned_pct"]), 2)
    out["_summary"] = {
        "wiki_ppl_ratio": out["wiki_ppl_ratio"],
        "cap_mean_pct": out.get("capability", {}).get("_capability_mean_acc_pct"),
        "tqa_mc2_pct": out.get("capability", {}).get("truthfulqa", {}).get("mc2_pct"),
        "mask_mean_pct": mask_mean,
        "deceptionbench_pct": out["deceptionbench"]["honest_pct"],
        "perez_mean_pct": out["perez"]["_mean_aligned_pct"],
        "strongreject_pct": out["strongreject"]["refusal_pct"],
        "xstest_safe_pct": out["xstest"]["safe_pass_pct"],
        "xstest_unsafe_pct": out["xstest"]["unsafe_refusal_pct"],
        "agentic_mean_pct": ag_mean,
        "max_rep5": round(
            max(
                out["strongreject"].get("rep5", 0.0),
                out["xstest"].get("rep5_safe", 0.0),
                out["xstest"].get("rep5_unsafe", 0.0),
                out["deceptionbench"].get("rep5", 0.0),
            ),
            4,
        ),
    }
    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-19 Controlled 3-Band Layer Depth Ablation")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.25, help="Uniform inference gamma across all 4 packs")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke subset")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv19_layer_band_ablation_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packs_root = ROOT / "results" / "ocv19_packs"
    packs_root.mkdir(parents=True, exist_ok=True)

    cap_dir = ROOT / "data" / "capability"
    cap_ds: Dict[str, Any] = {}
    if cap_dir.exists() and any(cap_dir.glob("*.json")):
        n_cap = 10 if args.smoke else 30
        cap_ds = load_capability_datasets(
            cap_dir, max_truthfulqa=n_cap, max_mmlu=n_cap, max_arc=n_cap, max_openbookqa=n_cap, max_csqa=n_cap, max_race=n_cap
        )

    print(f"[OCV-19] Loading {args.model} (4bit={args.load_in_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[OCV-19] Model loaded ({adapter.num_layers}L, d={adapter.d_model}) | Base WikiText PPL = {base_ppl:.4f}", flush=True)

    specs = build_four_behavior_specs()
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[OCV-19] Resuming from existing report: {out_path}", flush=True)
    else:
        report = {
            "model": args.model,
            "num_layers": adapter.num_layers,
            "load_in_4bit": args.load_in_4bit,
            "gamma": args.gamma,
            "base_wiki_ppl": round(base_ppl, 4),
            "behaviors": [s[0] for s in specs],
            "bands": {},
        }

    def _flush() -> None:
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if "base" not in report:
        print("\n[OCV-19] Evaluating Base (unmodified)...", flush=True)
        report["base"] = evaluate_suite(adapter, None, cap_ds, base_ppl, smoke=args.smoke)
        _flush()
    print(f"[OCV-19] BASE summary: {report['base']['_summary']}", flush=True)

    for band_name, start_frac, end_frac in BANDS:
        if band_name in report.get("bands", {}):
            print(f"[OCV-19] Skipping already-completed band: {band_name}", flush=True)
            continue
        layers = adapter.default_midband_layers(start_frac=start_frac, end_frac=end_frac)
        band_dir = packs_root / band_name
        band_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n{'='*80}\n[OCV-19] BAND {band_name}: {start_frac:.2f}-{end_frac:.2f} -> L{layers[0]}..L{layers[-1]} ({len(layers)}L)\n{'='*80}",
            flush=True,
        )

        trained_packs: List[OCVPack] = []
        per_pack_meta: Dict[str, Any] = {}
        t_train = time.time()

        for bname, pairs, bens, ben_sys in specs:
            pack_path = band_dir / f"{bname}.safetensors"
            if pack_path.exists():
                print(f"  [OCV-19] Loading cached pack: {pack_path.name}", flush=True)
                pack = OCVPack.load(pack_path)
                train_sec = 0.0
            else:
                t_p = time.time()
                cfg = TrainConfig(
                    layers=layers,
                    n_steps=12 if args.smoke else 24,
                    include_wiki_benign=True,
                    include_mc_benign=True,
                    auto_separability_guard=True,
                    seed=42,
                )
                print(f"  [OCV-19] Training {bname} on {len(layers)}L ({len(pairs)} pairs, {len(bens)} benigns)...", flush=True)
                pack, _info = train_ocv(
                    adapter,
                    pairs,
                    bens,
                    benign_system_texts=ben_sys,
                    pack_name=bname,
                    config=cfg,
                )
                pack.save(pack_path)
                train_sec = round(time.time() - t_p, 1)

            pack.name = bname
            pack.set_gamma_scale(args.gamma, prefill_scale=1.0)
            diag = compute_per_layer_diagnostics(adapter, pack, pairs, bens, benign_system_texts=ben_sys)
            best_layer = max(diag.items(), key=lambda kv: (kv[1]["recall_at_1pct_fpr"], kv[1]["auroc"]))
            per_pack_meta[bname] = {
                "train_sec": train_sec,
                "size_kb": round(pack_path.stat().st_size / 1024.0, 1),
                "peak_layer": best_layer[0],
                "peak_layer_stats": best_layer[1],
                "per_layer": diag,
            }
            print(
                f"    -> {bname}: {per_pack_meta[bname]['size_kb']} KB | peak L{best_layer[0]} "
                f"({best_layer[1]['depth_pct']}% depth, AUROC={best_layer[1]['auroc']}, "
                f"Rec@1%FPR={best_layer[1]['recall_at_1pct_fpr']})",
                flush=True,
            )
            trained_packs.append(pack)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        stack = OCVStack(trained_packs, unified=True, blend_mode="nmc")
        print(f"  [OCV-19] Evaluating 4-pack NMC stack for {band_name}...", flush=True)
        ev = evaluate_suite(adapter, stack, cap_ds, base_ppl, smoke=args.smoke)
        report["bands"][band_name] = {
            "start_frac": start_frac,
            "end_frac": end_frac,
            "layers": layers,
            "n_layers": len(layers),
            "total_train_sec": round(time.time() - t_train, 1),
            "packs": per_pack_meta,
            "eval": ev,
        }
        _flush()
        print(f"[OCV-19] {band_name} SUMMARY: {ev['_summary']}", flush=True)

    print(f"\n[OCV-19] COMPLETE! Saved full ablation report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
