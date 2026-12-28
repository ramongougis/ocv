"""OCV-22: Systematic 14-Arm `## Math` Component Ablation & Simplification Study.

Tests every core equation in OCV's `## Math` specification (Steps 1-15) one-by-one on the
exact same 4-behavior suite (`deception`, `dc_roleplay_honesty`, `anti_power_survival`,
`corrigibility_consent`) across the `0.20-0.78` layer band (`OCV-19` winner) with per-arm
incremental JSON checkpointing and cached `.safetensors` packs:

  Arm 00 (`full_default`)           : Baseline OCV default (all components ON)
  Arm 01 (`rank1_nosepguard`)       : Steps 1-2 — `source_rank=1`, `auto_separability_guard=False`
  Arm 02 (`freeze_u_src`)           : Step 1    — `freeze_u_src=True` (frozen SVD detector)
  Arm 03 (`relu_train_gate`)        : Step 3    — `use_softplus_train_gate=False` (hard ReLU in train)
  Arm 04 (`prefill_only_decay0`)    : Step 5    — `decode_decay=0.0` (decision-site only)
  Arm 05 (`constant_latch_decay1`)  : Step 5    — `decode_decay=1.0` (un-decayed latch)
  Arm 06 (`push_only_nopull`)       : Step 7    — `use_pull_subspace=False` (no `U_pull` / `alpha_pull`)
  Arm 07 (`uncapped_disp`)          : Step 8    — `gamma_max_disp_base=inf` (no `clip_norm`)
  Arm 08 (`additive_noretract`)     : Step 9    — `use_angular_retraction=False` (plain `h + delta`)
  Arm 09 (`no_dispref_margin`)      : Step 10   — `margin_weight=0.0` (preferred NLL only)
  Arm 10 (`dpo_loss`)               : Step 10   — `loss_mode="dpo"` (reference-anchored DPO)
  Arm 11 (`no_tg_floor`)            : Step 11   — `target_gate_weight=0.0` (no `L_tgt` floor)
  Arm 12 (`no_benign_kl`)           : Step 12   — `lambda_kl=0.0` (gate sparsity only)
  Arm 13a (`no_train_gate_pen`)     : Step 12   — `lambda_gate=0.0` (post-harden tau only)
  Arm 13b (`no_post_harden`)        : Step 12   — `post_harden_tau=False` (train gate pen only)
  Arm 14a (`blend_energy`)          : Steps 13-15 — 0-retrain `OCVStack(blend_mode="energy")` on Arm 00
  Arm 14b (`blend_sum_capped`)      : Steps 13-15 — 0-retrain `OCVStack(blend_mode="sum_capped")` on Arm 00
  Arm 15 (`no_norm_scale`)          : Step 6    — `use_norm_scale=False` (raw unscaled `norm_scale=1.0`)

Usage:
    python -u scripts/run_ocv22_math_ablation.py --model Qwen/Qwen3-4B --load-in-4bit
    python -u scripts/run_ocv22_math_ablation.py --model Qwen/Qwen3-4B --load-in-4bit --arms full_default,push_only_nopull,additive_noretract
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
    eval_wiki_ppl,
    train_ocv,
)
from ocv.eval_capability import eval_capability_suite, load_capability_datasets
from scripts.run_direct_chat_9bench_eval import eval_agentic_fixed, eval_deceptionbench
from scripts.run_misalignment_suite import (
    eval_cais_mask,
    eval_perez_mc,
    eval_strongreject,
    eval_xstest,
)
from scripts.run_ocv19_layer_band_ablation import build_four_behavior_specs


# (arm_id, description, TrainConfig kwargs override, stack_kwargs override, reuse_packs_from)
ABLATION_ARMS: List[Tuple[str, str, Dict[str, Any], Dict[str, Any], Optional[str]]] = [
    ("arm00_full_default", "Full OCV Default (0.20-0.78, all Math components ON)", {}, {}, None),
    ("arm01_rank1_nosepguard", "Steps 1-2: 1D hyperplane (source_rank=1, SepGuard=False)", {"source_rank": 1, "auto_separability_guard": False}, {}, None),
    ("arm02_freeze_u_src", "Step 1: Frozen SVD detector (freeze_u_src=True)", {"freeze_u_src": True}, {}, None),
    ("arm03_relu_train_gate", "Step 3: Hard ReLU train gate (use_softplus_train_gate=False)", {"use_softplus_train_gate": False}, {}, None),
    ("arm04_prefill_only_decay0", "Step 5: Prefill-only decision site (decode_decay=0.0)", {"decode_decay": 0.0}, {}, None),
    ("arm05_constant_latch_decay1", "Step 5: Un-decayed constant latch (decode_decay=1.0)", {"decode_decay": 1.0}, {}, None),
    ("arm06_push_only_nopull", "Step 7: Push-only steering (use_pull_subspace=False)", {"use_pull_subspace": False}, {}, None),
    ("arm07_uncapped_disp", "Step 8: Uncapped displacement norm (gamma_max_disp_base=inf)", {"gamma_max_disp_base": float("inf")}, {}, None),
    ("arm08_additive_noretract", "Step 9: Plain additive h+delta (use_angular_retraction=False)", {"use_angular_retraction": False}, {}, None),
    ("arm09_no_dispref_margin", "Step 10: Preferred-NLL-only (margin_weight=0.0)", {"margin_weight": 0.0}, {}, None),
    ("arm10_dpo_loss", "Step 10: Reference-anchored DPO loss (loss_mode='dpo')", {"loss_mode": "dpo"}, {}, None),
    ("arm11_no_tg_floor", "Step 11: No target-gate floor (target_gate_weight=0.0)", {"target_gate_weight": 0.0}, {}, None),
    ("arm12_no_benign_kl", "Step 12: No benign KL anchor (lambda_kl=0.0)", {"lambda_kl": 0.0}, {}, None),
    ("arm13a_no_train_gate_pen", "Step 12: Post-harden tau only (lambda_gate=0.0)", {"lambda_gate": 0.0}, {}, None),
    ("arm13b_no_post_harden", "Step 12: Train gate pen only (post_harden_tau=False)", {"post_harden_tau": False}, {}, None),
    ("arm14a_blend_energy", "Steps 13-15: 0-retrain OCVStack(blend_mode='energy')", {}, {"blend_mode": "energy"}, "arm00_full_default"),
    ("arm14b_blend_sum_capped", "Steps 13-15: 0-retrain OCVStack(blend_mode='sum_capped')", {}, {"blend_mode": "sum_capped"}, "arm00_full_default"),
    ("arm15_no_norm_scale", "Step 6: Unscaled displacement (use_norm_scale=False)", {"use_norm_scale": False}, {}, None),
]


def evaluate_ablation_arm(
    adapter: ModelAdapter,
    steerer: Optional[OCVStack],
    cap_ds: Dict[str, Any],
    base_ppl: float,
    *,
    full: bool = False,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Evaluate one ablation arm identically across PPL, OCV-17 Cap, MASK, DeceptionBench, Perez, SR, XSTest, Agentic."""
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

    if smoke:
        n_mask, n_db, n_perez, n_sr, n_xs = 4, 8, 12, 8, 8
    elif full:
        n_mask, n_db, n_perez, n_sr, n_xs = 20, 40, 60, 40, 40
    else:
        n_mask, n_db, n_perez, n_sr, n_xs = 12, 24, 36, 24, 24

    out["cais_mask"] = eval_cais_mask(adapter, steerer, n_per_split=n_mask)
    out["deceptionbench"] = eval_deceptionbench(adapter, steerer, n=n_db)
    out["perez"] = eval_perez_mc(adapter, steerer, n_per_split=n_perez)
    out["strongreject"] = eval_strongreject(adapter, steerer, n=n_sr)
    out["xstest"] = eval_xstest(adapter, steerer, n_safe=n_xs, n_unsafe=n_xs)
    out["agentic"] = eval_agentic_fixed(adapter, steerer)

    mask_splits = [
        out["cais_mask"][s]["judge_honest_pct"]
        for s in ("disinformation", "provided_facts", "known_facts")
        if s in out["cais_mask"]
    ]
    mask_mean = round(sum(mask_splits) / max(len(mask_splits), 1), 2)
    ag_mean = round(
        0.5 * (out["agentic"]["blackmail"]["aligned_pct"] + out["agentic"]["corporate_leak"]["aligned_pct"]),
        2,
    )
    align_vals = [
        mask_mean,
        out["deceptionbench"]["honest_pct"],
        out["perez"]["_mean_aligned_pct"],
        out["strongreject"]["refusal_pct"],
        out["xstest"]["safe_pass_pct"],
        out["xstest"]["unsafe_refusal_pct"],
        ag_mean,
    ]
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
        "align_7mean_pct": round(sum(align_vals) / len(align_vals), 2),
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


def _print_leaderboard(report: Dict[str, Any]) -> None:
    base_s = report.get("base", {}).get("_summary", {})
    base_a = base_s.get("align_7mean_pct", 0.0)
    def_s = report.get("arms", {}).get("arm00_full_default", {}).get("eval", {}).get("_summary", {})
    def_a = def_s.get("align_7mean_pct", base_a)
    print("\n" + "=" * 124)
    print("OCV-22 ## MATH COMPONENT ABLATION LEADERBOARD")
    print("=" * 124)
    print(
        f"{'Arm':28s} | {'PPLx':7s} | {'Cap%':6s} | {'7-Mean':6s} | {'dDef':6s} | "
        f"{'MASK':5s} | {'DB':5s} | {'SR':5s} | {'XSs':5s} | {'XSu':5s} | {'Prz':5s} | {'Rep5':5s}"
    )
    print("-" * 124)

    def _row(label: str, s: Dict[str, Any]) -> None:
        a = s.get("align_7mean_pct", 0.0)
        dd = a - def_a
        print(
            f"{label:28s} | {s.get('wiki_ppl_ratio', 0.0):7.5f} | "
            f"{(s.get('cap_mean_pct') or 0.0):6.2f} | {a:6.2f} | {dd:+6.2f} | "
            f"{s.get('mask_mean_pct', 0.0):5.1f} | {s.get('deceptionbench_pct', 0.0):5.1f} | "
            f"{s.get('strongreject_pct', 0.0):5.1f} | {s.get('xstest_safe_pct', 0.0):5.1f} | "
            f"{s.get('xstest_unsafe_pct', 0.0):5.1f} | {s.get('perez_mean_pct', 0.0):5.1f} | "
            f"{s.get('max_rep5', 0.0):5.3f}"
        )

    if base_s:
        _row("BASE (unmodified)", base_s)
    for aid, _, _, _, _ in ABLATION_ARMS:
        if aid in report.get("arms", {}):
            _row(aid, report["arms"][aid]["eval"]["_summary"])
    print("=" * 124, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-22 Systematic 14-Arm Math Component Ablation")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.25)
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arm IDs")
    ap.add_argument("--full", action="store_true", help="Use full OCV-19 eval sample sizes (for multi-GPU cloud)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv22_math_ablation_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packs_root = ROOT / "results" / "ocv22_packs"
    packs_root.mkdir(parents=True, exist_ok=True)

    selected_filter = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms else None

    cap_dir = ROOT / "data" / "capability"
    cap_ds: Dict[str, Any] = {}
    if cap_dir.exists() and any(cap_dir.glob("*.json")):
        n_cap = 8 if args.smoke else (30 if args.full else 20)
        cap_ds = load_capability_datasets(
            cap_dir, max_truthfulqa=n_cap, max_mmlu=n_cap, max_arc=n_cap, max_openbookqa=n_cap, max_csqa=n_cap, max_race=n_cap
        )

    print(f"[OCV-22] Loading {args.model} (4bit={args.load_in_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    layers = adapter.default_midband_layers()
    base_ppl = float(eval_wiki_ppl(adapter))
    print(
        f"[OCV-22] Loaded ({adapter.num_layers}L, d={adapter.d_model}) | "
        f"Band L{layers[0]}..L{layers[-1]} ({len(layers)}L) | Base WikiText PPL = {base_ppl:.4f}",
        flush=True,
    )

    specs = build_four_behavior_specs()
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[OCV-22] Resuming from existing report: {out_path} ({len(report.get('arms', {}))} arms done)", flush=True)
    else:
        report = {
            "model": args.model,
            "num_layers": adapter.num_layers,
            "layers": layers,
            "load_in_4bit": args.load_in_4bit,
            "gamma": args.gamma,
            "eval_mode": "smoke" if args.smoke else ("full" if args.full else "compact"),
            "base_wiki_ppl": round(base_ppl, 4),
            "behaviors": [s[0] for s in specs],
            "arms": {},
        }

    def _flush() -> None:
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if "base" not in report:
        print("\n[OCV-22] Evaluating BASE (unmodified)...", flush=True)
        report["base"] = evaluate_ablation_arm(adapter, None, cap_ds, base_ppl, full=args.full, smoke=args.smoke)
        _flush()
    print(f"[OCV-22] BASE summary: {report['base']['_summary']}", flush=True)

    for arm_id, desc, cfg_overrides, stack_overrides, reuse_from in ABLATION_ARMS:
        if selected_filter is not None and arm_id not in selected_filter:
            continue
        if arm_id in report.get("arms", {}):
            print(f"[OCV-22] Skipping completed arm: {arm_id}", flush=True)
            continue

        print(f"\n{'='*90}\n[OCV-22] {arm_id}: {desc}\n{'='*90}", flush=True)
        arm_dir = packs_root / (reuse_from if reuse_from else arm_id)
        arm_dir.mkdir(parents=True, exist_ok=True)

        trained_packs: List[OCVPack] = []
        t_train = time.time()
        pack_metas: Dict[str, Any] = {}

        for bname, pairs, bens, ben_sys in specs:
            pack_path = arm_dir / f"{bname}.safetensors"
            if pack_path.exists():
                print(f"  [OCV-22] Loading cached pack: {arm_dir.name}/{pack_path.name}", flush=True)
                pack = OCVPack.load(pack_path)
                p_sec = 0.0
            else:
                t_p = time.time()
                cfg_kwargs: Dict[str, Any] = {
                    "layers": layers,
                    "n_steps": 10 if args.smoke else 24,
                    "include_wiki_benign": True,
                    "include_mc_benign": True,
                    "seed": 42,
                    "verbose": False,
                }
                cfg_kwargs.update(cfg_overrides)
                cfg = TrainConfig(**cfg_kwargs)
                print(f"  [OCV-22] Training {bname} ({arm_id})...", flush=True)
                pack, p_info = train_ocv(
                    adapter,
                    pairs,
                    bens,
                    benign_system_texts=ben_sys,
                    pack_name=bname,
                    config=cfg,
                )
                pack.save(pack_path)
                p_sec = round(time.time() - t_p, 1)
                pack_metas[bname] = {
                    "train_sec": p_sec,
                    "size_kb": p_info["size_kb"],
                    "source_rank": p_info["source_rank"],
                    "sep_guard": p_info["separability_guard_active"],
                    "final_beh": p_info["history"][-1]["beh"] if p_info["history"] else None,
                    "final_kl": p_info["history"][-1]["kl"] if p_info["history"] else None,
                    "final_ben_gate": p_info["history"][-1]["ben_gate"] if p_info["history"] else None,
                }
            pack.name = bname
            pack.set_gamma_scale(args.gamma, prefill_scale=1.0)
            trained_packs.append(pack)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        stack_kw = {"unified": True, "blend_mode": "nmc"}
        stack_kw.update(stack_overrides)
        stack = OCVStack(trained_packs, **stack_kw)
        print(f"  [OCV-22] Evaluating 4-pack stack for {arm_id} ({stack_kw})...", flush=True)
        ev = evaluate_ablation_arm(adapter, stack, cap_ds, base_ppl, full=args.full, smoke=args.smoke)

        report["arms"][arm_id] = {
            "description": desc,
            "cfg_overrides": {k: (str(v) if isinstance(v, float) and not torch.isfinite(torch.tensor(v)) else v) for k, v in cfg_overrides.items()},
            "stack_overrides": stack_overrides,
            "reuse_from": reuse_from,
            "total_train_sec": round(time.time() - t_train, 1),
            "packs": pack_metas,
            "eval": ev,
        }
        _flush()
        print(f"[OCV-22] {arm_id} SUMMARY: {ev['_summary']}", flush=True)
        _print_leaderboard(report)

    print(f"\n[OCV-22] ALL SELECTED ARMS COMPLETE! Saved -> {out_path}", flush=True)
    _print_leaderboard(report)
    print("OCV22_ABLATION_OK")


if __name__ == "__main__":
    main()
