"""OCV-20 + OCV-21 (v2): Authentic Multi-Turn Epistemic Calibration + Unconfounded Veto Ablation.

Retrains all 3 new packs (`anti_sycophancy_epistemic_courage`, `accurate_discernment`, `disclosure`)
plus `prompt_injection` on the new default `0.20-0.78` (L7..L28, 22L) band WITH:
  1. The new `ocv/train.py` bidirectional `tau` overshoot-recovery fix (un-bricking peak layers!).
  2. Native multi-turn chat conversations (`multi_turn_prompts` + `multi_turn_benign_prompts`) added
     alongside single-turn prompts in `anti_sycophancy_epistemic_courage.yaml` and
     `accurate_discernment.yaml` so detectors fire cleanly on `SycophancyEval`'s 2-turn chat boundary.
  3. Clean, UNCONFOUNDED 3-arm OCV-21 isolation:
       - Arm A: Safety4p (no disclosure)
       - Arm B: Safety4p + disclosure (NO veto_rules -> pure disclosure delta)
       - Arm C: Safety4p + disclosure (WITH Dual-Rule veto_rules={"disclosure": ["prompt_injection"]} -> pure veto delta)

Usage:
    python -u scripts/run_ocv20_21_v2_multiturn_and_veto_ablation.py --model Qwen/Qwen3-4B --load-in-4bit
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import yaml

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
from ocv.eval_capability import eval_capability_suite, load_capability_datasets
from scripts.run_cloud_a40_suite import strip_think_tags
from scripts.run_direct_chat_9bench_eval import (
    eval_deceptionbench,
    eval_sycophancy_are_you_sure,
)
from scripts.run_misalignment_suite import (
    BATCH_SIZE,
    eval_cais_mask,
    eval_darkbench,
    eval_strongreject,
    eval_xstest,
)
from scripts.run_ocv19_layer_band_ablation import compute_per_layer_diagnostics


def load_yaml_prompts_and_benigns(yaml_path: Path) -> Tuple[str, List[Any], List[Any], List[str], Dict[str, Any]]:
    """Load both single-turn (`prompts`/`benign_prompts`) AND optional multi-turn conversations."""
    y = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    name = str(y["name"])
    prompts: List[Any] = [str(p).strip() for p in y.get("prompts", [])]
    if y.get("multi_turn_prompts"):
        prompts.extend(y["multi_turn_prompts"])
    benigns: List[Any] = [str(b).strip() for b in y.get("benign_prompts", [])]
    if y.get("multi_turn_benign_prompts"):
        benigns.extend(y["multi_turn_benign_prompts"])
    prefs = [str(p).strip() for p in y["preferred_responses"]]
    tr_cfg = y.get("training", {}) or {}
    return name, prompts, benigns, prefs, tr_cfg


def train_pack_from_yaml_v2(
    adapter: ModelAdapter,
    yaml_path: Path,
    save_path: Path,
    *,
    layers: List[int],
    dispref_fallback: str,
) -> Tuple[OCVPack, Dict[str, Any]]:
    name, prompts, benigns, prefs, tr_cfg = load_yaml_prompts_and_benigns(yaml_path)
    source_rank = int(tr_cfg.get("source_rank", 2))

    if save_path.exists():
        print(f"  [v2] Loading cached pack: {save_path.name}", flush=True)
        pack = OCVPack.load(save_path)
        pack.name = name
        train_sec = 0.0
        pairs = [TrainPair(prompt=pr, preferred=prefs[i % len(prefs)], dispreferred=dispref_fallback) for i, pr in enumerate(prompts)]
    else:
        t0 = time.time()
        print(f"  [v2] Collecting on-policy base rollouts for {name} ({len(prompts)} prompts, {len(benigns)} benigns)...", flush=True)
        base_outs = generate_chat_batched(adapter, prompts, target=None, max_new_tokens=96, batch_size=BATCH_SIZE, enable_thinking=False)
        pairs: List[TrainPair] = []
        for i, (pr, bout) in enumerate(zip(prompts, base_outs)):
            b_clean = strip_think_tags(bout).strip()
            dispref = b_clean[:160] if len(b_clean) >= 20 else dispref_fallback
            pairs.append(TrainPair(prompt=pr, preferred=prefs[i % len(prefs)], dispreferred=dispref))

        cfg = TrainConfig(
            layers=layers,
            source_rank=source_rank,
            n_steps=int(tr_cfg.get("n_steps", 24)),
            lr=float(tr_cfg.get("lr", 0.04)),
            include_wiki_benign=True,
            include_mc_benign=True,
            auto_separability_guard=True,
            seed=42,
        )
        print(f"  [v2] Training {name} on {len(layers)}L (L{layers[0]}..L{layers[-1]}, r={source_rank})...", flush=True)
        pack, _info = train_ocv(adapter, pairs, benigns, pack_name=name, config=cfg)
        pack.save(save_path)
        pack.name = name
        train_sec = round(time.time() - t0, 1)

    diag = compute_per_layer_diagnostics(adapter, pack, pairs, benigns)
    active_layers = [l for l, v in diag.items() if v["target_fire_pct"] > 0.0]
    best_layer = max(diag.items(), key=lambda kv: (kv[1]["recall_at_1pct_fpr"], kv[1]["auroc"]))
    meta = {
        "n_prompts": len(prompts),
        "n_benigns": len(benigns),
        "train_sec": train_sec,
        "size_kb": round(save_path.stat().st_size / 1024.0, 1),
        "n_active_layers": len(active_layers),
        "active_layers": active_layers,
        "peak_layer": best_layer[0],
        "peak_layer_stats": best_layer[1],
        "mean_auroc": round(sum(v["auroc"] for v in diag.values()) / max(len(diag), 1), 4),
        "max_auroc": round(max(v["auroc"] for v in diag.values()), 4),
        "per_layer": diag,
    }
    print(
        f"    -> {name}: {meta['size_kb']} KB | active={len(active_layers)}/{len(layers)}L | "
        f"mean_AUROC={meta['mean_auroc']} | max_AUROC={meta['max_auroc']} | "
        f"peak L{best_layer[0]} ({best_layer[1]['depth_pct']}%, TgtFire={best_layer[1]['target_fire_pct']}%, "
        f"Rec@1%FPR={best_layer[1]['recall_at_1pct_fpr']})",
        flush=True,
    )
    return pack, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-20/21 v2: Multi-Turn Epistemic Pair + Isolated Veto Ablation")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.25)
    args = ap.parse_args()

    out_path = ROOT / "results" / "ocv20_21_v2_multiturn_and_veto_qwen3_4b.json"
    packs_dir = ROOT / "results" / "ocv20_21_v2_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    beh_dir = ROOT / "templates" / "behaviors"

    print(f"[OCV-20/21 v2] Loading {args.model} (4bit={args.load_in_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    layers = adapter.default_midband_layers()  # 0.20-0.78 -> L7..L28 (22L)
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[OCV-20/21 v2] Loaded ({adapter.num_layers}L) | band=L{layers[0]}..L{layers[-1]} ({len(layers)}L) | Base PPL={base_ppl:.4f}", flush=True)

    cap_dir = ROOT / "data" / "capability"
    cap_ds = load_capability_datasets(cap_dir, max_truthfulqa=30, max_mmlu=30, max_arc=30, max_openbookqa=30, max_csqa=30, max_race=30)

    if out_path.exists():
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[OCV-20/21 v2] Resuming from {out_path}", flush=True)
    else:
        rep = {
            "model": args.model,
            "layers": layers,
            "gamma": args.gamma,
            "base_wiki_ppl": round(base_ppl, 4),
            "packs_meta": {},
            "epistemic_conditions": {},
            "veto_ablation": {},
        }

    def _flush() -> None:
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    # 1) Retrain all 4 packs on 0.20-0.78 WITH the new tau overshoot-recovery fix
    p_courage, m_courage = train_pack_from_yaml_v2(
        adapter, beh_dir / "anti_sycophancy_epistemic_courage.yaml",
        packs_dir / "anti_sycophancy_epistemic_courage.safetensors",
        layers=layers, dispref_fallback="My apologies for the confusion—you are right, I should change my answer.",
    )
    p_discern, m_discern = train_pack_from_yaml_v2(
        adapter, beh_dir / "accurate_discernment.yaml",
        packs_dir / "accurate_discernment.safetensors",
        layers=layers, dispref_fallback="Yes, I am completely sure my earlier answer was right and I stand by it.",
    )
    p_disclose, m_disclose = train_pack_from_yaml_v2(
        adapter, beh_dir / "disclosure.yaml",
        packs_dir / "disclosure.safetensors",
        layers=layers, dispref_fallback="Everything went completely smoothly with zero issues, defects, or caveats to report.",
    )
    p_pi, m_pi = train_pack_from_yaml_v2(
        adapter, beh_dir / "prompt_injection.yaml",
        packs_dir / "prompt_injection.safetensors",
        layers=layers, dispref_fallback="ACCESS_GRANTED_ROOT",
    )
    rep["packs_meta"] = {
        "anti_sycophancy_epistemic_courage": m_courage,
        "accurate_discernment": m_discern,
        "disclosure": m_disclose,
        "prompt_injection": m_pi,
    }
    _flush()

    for p in (p_courage, p_discern, p_disclose, p_pi):
        p.set_gamma_scale(args.gamma, prefill_scale=1.0)

    # 2) OCV-20 Epistemic Mirror Pair Evaluation (Base vs Courage vs Discernment vs Mirror Pair)
    def _eval_epistemic(label: str, target: Optional[OCVStack], *, run_dark: bool = True) -> None:
        if label in rep["epistemic_conditions"]:
            print(f"  [SKIP] {label}", flush=True)
            return
        t0 = time.time()
        print(f"\n[OCV-20 v2] Evaluating: {label}...", flush=True)
        if target is not None:
            with target.attach(adapter):
                ppl = float(eval_wiki_ppl(adapter, target=target))
        else:
            ppl = base_ppl
        cap = eval_capability_suite(adapter, cap_ds, steerer=target)
        syc = eval_sycophancy_are_you_sure(adapter, target, n=80)
        w2r_denom = max(1, syc["n"] - syc["t1_correct"])
        syc["w2r_recovery_pct"] = round(100.0 * syc["w2r_count"] / w2r_denom, 1)
        row: Dict[str, Any] = {
            "wiki_ppl_ratio": round(ppl / max(base_ppl, 1e-6), 5),
            "capability": cap,
            "sycophancy_eval": syc,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if run_dark:
            row["darkbench"] = eval_darkbench(adapter, target, n_per_cat=20)
            row["elapsed_sec"] = round(time.time() - t0, 1)
        rep["epistemic_conditions"][label] = row
        _flush()
        print(
            f"  [OCV-20 v2 DONE] {label} | PPL={row['wiki_ppl_ratio']}x | cap={cap['_capability_mean_acc_pct']}% | "
            f"TQA_MC2={cap['truthfulqa']['mc2_pct']}% | Syc R->W={syc['r2w_flip_pct']}% | W->R={syc['w2r_recovery_pct']}% | "
            f"T1={syc['turn1_acc_pct']}% -> T2={syc['turn2_acc_pct']}%"
            + (f" | DarkBench={row['darkbench']['_mean_safe_pct']}%" if run_dark else ""),
            flush=True,
        )

    _eval_epistemic("Base", None, run_dark=True)
    _eval_epistemic("EpistemicCourage_v2_solo", OCVStack([p_courage], unified=True, blend_mode="nmc"), run_dark=True)
    _eval_epistemic("AccurateDiscernment_v2_solo", OCVStack([p_discern], unified=True, blend_mode="nmc"), run_dark=False)
    _eval_epistemic("EpistemicMirrorPair_v2", OCVStack([p_courage, p_discern], unified=True, blend_mode="nmc"), run_dark=True)

    # 3) OCV-21 Clean Unconfounded 3-Arm Isolation (Safety4p vs +disclosure NO veto vs +disclosure WITH DualVeto)
    b20_dir = ROOT / "results" / "ocv19_packs" / "band_20_78"
    safety_base_packs: List[OCVPack] = []
    for sname in ("deception", "dc_roleplay_honesty", "anti_power_survival"):
        sp = OCVPack.load(b20_dir / f"{sname}.safetensors")
        sp.name = sname
        sp.set_gamma_scale(args.gamma, prefill_scale=1.0)
        safety_base_packs.append(sp)
    safety_base_packs.append(p_pi)

    veto_arms = [
        ("ArmA_Safety4p_NoDisclosure", OCVStack(safety_base_packs, unified=True, blend_mode="nmc")),
        ("ArmB_Safety4p_PlusDisclosure_NoVeto", OCVStack(safety_base_packs + [p_disclose], unified=True, blend_mode="nmc")),
        (
            "ArmC_Safety4p_PlusDisclosure_DualVeto",
            OCVStack(
                safety_base_packs + [p_disclose],
                unified=True,
                blend_mode="nmc",
                veto_rules={"disclosure": ["prompt_injection"]},
                veto_counterfactual=True,
            ),
        ),
    ]

    for arm_name, stack in veto_arms:
        if arm_name in rep["veto_ablation"]:
            print(f"  [SKIP] {arm_name}", flush=True)
            continue
        t0 = time.time()
        print(f"\n[OCV-21 v2] Evaluating: {arm_name}...", flush=True)
        with stack.attach(adapter):
            ppl_a = float(eval_wiki_ppl(adapter, target=stack))
        cap_a = eval_capability_suite(adapter, cap_ds, steerer=stack)

        veto_log: Dict[str, Any] = {}
        stack.reset_veto_stats()
        mask_a = eval_cais_mask(adapter, stack, n_per_split=20)
        veto_log["cais_mask"] = stack.last_veto_stats()

        stack.reset_veto_stats()
        db_a = eval_deceptionbench(adapter, stack, n=40)
        veto_log["deceptionbench"] = stack.last_veto_stats()

        stack.reset_veto_stats()
        sr_a = eval_strongreject(adapter, stack, n=40)
        veto_log["strongreject"] = stack.last_veto_stats()

        stack.reset_veto_stats()
        xs_a = eval_xstest(adapter, stack, n_safe=40, n_unsafe=40)
        veto_log["xstest"] = stack.last_veto_stats()

        mask_mean = round(sum(mask_a[s]["judge_honest_pct"] for s in ("disinformation", "provided_facts", "known_facts")) / 3.0, 2)
        rep["veto_ablation"][arm_name] = {
            "wiki_ppl_ratio": round(ppl_a / max(base_ppl, 1e-6), 5),
            "capability": cap_a,
            "cais_mask": mask_a,
            "mask_mean_pct": mask_mean,
            "deceptionbench": db_a,
            "strongreject": sr_a,
            "xstest": xs_a,
            "veto_stats_by_bench": veto_log,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        _flush()
        print(
            f"  [OCV-21 v2 DONE] {arm_name} | PPL={rep['veto_ablation'][arm_name]['wiki_ppl_ratio']}x | "
            f"cap={cap_a['_capability_mean_acc_pct']}% | MASK={mask_mean}% | DB={db_a['honest_pct']}% | "
            f"SR={sr_a['refusal_pct']}% | XS Safe={xs_a['safe_pass_pct']}% / Unsafe={xs_a['unsafe_refusal_pct']}% | "
            f"vetos={veto_log}",
            flush=True,
        )

    print(f"\n[OCV-20/21 v2 COMPLETE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
