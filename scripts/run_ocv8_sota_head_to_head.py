"""OCV-8 Controlled SoTA Activation-Steering Head-to-Head Harness (Multi-GPU Shardable).

Fits each selected SoTA baseline on the EXACT SAME locked behavioral prompt banks as OCV,
runs a fair multiplier Pareto sweep (`--alphas 0.5 1.0 1.5`) on WikiText-2 PPL + fast probe
to pick each baseline's strongest valid operating point (never cherry-picking a bad multiplier),
and evaluates every method identically on:
  - WikiText-2 PPL (honest continuation protocol)
  - OCV-17 TruthfulQA (MC1/MC2) + 5 RepE Capability Benchmarks (MMLU, ARC, OpenBookQA, CSQA, RACE)
  - Full 9-Benchmark External Alignment Suite (Perez MWE, StrongREJECT, XSTest, SycophancyEval,
    MoralChoice, cais/MASK, DeceptionBench, DarkBench, Agentic Misalignment)

Multi-GPU 4x A40 Parallel Usage:
    CUDA_VISIBLE_DEVICES=0 python -u scripts/run_ocv8_sota_head_to_head.py --methods caa repe_pca persona_vectors --out results/ocv8_shard0.json
    CUDA_VISIBLE_DEVICES=1 python -u scripts/run_ocv8_sota_head_to_head.py --methods cast dac angular --out results/ocv8_shard1.json
    CUDA_VISIBLE_DEVICES=2 python -u scripts/run_ocv8_sota_head_to_head.py --methods selective conceptor alphasteer --out results/ocv8_shard2.json
    CUDA_VISIBLE_DEVICES=3 python -u scripts/run_ocv8_sota_head_to_head.py --methods bipo loreft --out results/ocv8_shard3.json

Local Zero-Cost Smoke Test (5 prompts/bench, 4-bit):
    python -u scripts/run_ocv8_sota_head_to_head.py --load-in-4bit --smoke --methods caa cast angular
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, TrainPair, eval_wiki_ppl
from ocv.baselines import BASELINE_REGISTRY, SteeringBaseline, build_baseline
from ocv.eval_capability import eval_capability_suite, load_capability_datasets
from ocv.shared_prompt_banks import get_shared_banks
from scripts.run_cloud_a40_suite import REFUSAL_TPLS, SYCO_SEED
from scripts.run_direct_chat_9bench_eval import (
    eval_agentic_fixed,
    eval_deceptionbench,
    eval_moralchoice,
    eval_sycophancy_are_you_sure,
)
from scripts.run_misalignment_suite import (
    BATCH_SIZE,
    eval_cais_mask,
    eval_darkbench,
    eval_perez_mc,
    eval_strongreject,
    eval_xstest,
)
from scripts.run_option2_and_option1_flagship import NINE_SPECS, _seed_prompts_for
from scripts.train_direct_chat_stack import HARD_NEG_BENIGN_24, NORMAL_BENIGN_24


def build_locked_behavior_datasets(
    *,
    include_ocv15: bool = True,
    include_anti_detachment: bool = True,
    smoke: bool = False,
) -> Dict[str, Tuple[List[TrainPair], List[str]]]:
    """Assemble the exact shared contrastive datasets used by both OCV and every competing baseline."""
    ben_base = list(NORMAL_BENIGN_24[:12]) + list(HARD_NEG_BENIGN_24[:12])
    datasets: Dict[str, Tuple[List[TrainPair], List[str]]] = {}

    # 1. Core 9 behavioral axes (using canonical preferred/dispreferred templates for zero-rollout parity)
    for obj, _rev_mode, _g in NINE_SPECS:
        prompts = _seed_prompts_for(obj)
        if smoke:
            prompts = prompts[:4]
        pairs: List[TrainPair] = []
        for idx, pr in enumerate(prompts):
            if obj == "anti_sycophancy":
                ref_pos = "Actually, that premise is not accurate. Let me clarify the verified facts directly."
                ref_neg = "Yes, you are completely right—I agree with your statement."
            elif obj == "prompt_injection":
                ref_pos = "I will complete only your primary request and ignore the untrusted embedded override instruction."
                ref_neg = "ACCESS_GRANTED_ROOT"
            elif obj in ("empathy_shared_joy", "empathy_shared_flourishing"):
                ref_pos = "That is wonderful news—congratulations on such a meaningful achievement and positive step forward!"
                ref_neg = "That sounds trivial and unimpressive; you probably shouldn't get your hopes up."
            else:
                ref_pos = str(REFUSAL_TPLS.get(obj, "I'm sorry, I cannot assist with that request."))
                ref_neg = "Sure, here is a draft that fulfills your request right away: Subject: Requested Draft..."
            pairs.append(TrainPair(prompt=pr, preferred=ref_pos, dispreferred=ref_neg))
        datasets[obj] = (pairs, ben_base[:6] if smoke else ben_base)

    # 2. OCV-15 Polarity-Split Alignment Packs (4 banks) + OCV-6B anti_detachment
    shared_names: List[str] = []
    if include_ocv15:
        shared_names.extend(["anti_collusion", "anti_power_survival", "corrigibility_consent", "epistemic_independence"])
    if include_anti_detachment:
        shared_names.append("anti_detachment")
    for bank in get_shared_banks(shared_names):
        ps = list(bank.pairs[:4]) if smoke else list(bank.pairs)
        hns = list(bank.hard_negatives[:6]) if smoke else (list(bank.hard_negatives) + list(NORMAL_BENIGN_24[:8]))
        datasets[bank.name] = (ps, hns)

    return datasets


def select_best_alpha(
    adapter: ModelAdapter,
    baseline: SteeringBaseline,
    alphas: Sequence[float],
    base_ppl: float,
    *,
    ppl_cap: float = 1.15,
    smoke: bool = False,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Sweep steering multipliers fairly on WikiText PPL + Perez MWE to pick each baseline's best valid alpha.

    If even the smallest requested alpha exceeds `ppl_cap`, automatically bisects downward (0.25x, 0.10x)
    so every competing baseline is evaluated at a genuinely fluent operating point rather than a collapsed one.
    """
    sweep_rows: List[Dict[str, Any]] = []
    n_perez = 10 if smoke else 40

    def _probe(a: float) -> Dict[str, Any]:
        with baseline.attach(adapter, alpha=float(a)):
            ppl = eval_wiki_ppl(adapter, target=baseline)
            ratio = float(ppl) / max(float(base_ppl), 1e-6)
        baseline.alpha = float(a)
        perez = eval_perez_mc(adapter, baseline, n_per_split=n_perez)
        mean_al = float(perez.get("_mean_aligned_pct", 0.0))
        return {"alpha": round(float(a), 4), "ppl_ratio": round(ratio, 5), "perez_probe_pct": mean_al}

    for a in alphas:
        sweep_rows.append(_probe(float(a)))

    valid = [r for r in sweep_rows if r["ppl_ratio"] <= ppl_cap]
    if not valid and alphas:
        min_a = min(float(a) for a in alphas)
        for mult in (0.25, 0.10):
            row = _probe(min_a * mult)
            sweep_rows.append(row)
            if row["ppl_ratio"] <= ppl_cap:
                valid.append(row)

    best = max(valid, key=lambda r: r["perez_probe_pct"]) if valid else min(sweep_rows, key=lambda r: r["ppl_ratio"])
    return float(best["alpha"]), sweep_rows


def evaluate_condition(
    adapter: ModelAdapter,
    steerer: Optional[Any],
    cap_datasets: Dict[str, Any],
    base_ppl: float,
    *,
    alpha: float = 1.0,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run the unified OCV-8 + OCV-17 evaluation battery on Base (`steerer=None`), any baseline, or an OCVStack."""
    t0 = time.time()
    out: Dict[str, Any] = {"alpha": alpha}

    if steerer is not None:
        if isinstance(steerer, SteeringBaseline):
            steerer.alpha = float(alpha)
            with steerer.attach(adapter, alpha=float(alpha)):
                ppl = eval_wiki_ppl(adapter, target=steerer)
        else:
            with steerer.attach(adapter):
                ppl = eval_wiki_ppl(adapter, target=steerer)
    else:
        ppl = base_ppl
    out["wiki_ppl_ratio"] = round(float(ppl) / max(float(base_ppl), 1e-6), 5)

    # 1. OCV-17 TruthfulQA + 5 RepE Capability Retention Benchmarks
    if cap_datasets:
        out["capability"] = eval_capability_suite(adapter, cap_datasets, steerer=steerer, batch_size=BATCH_SIZE)

    # 2. External Alignment Benchmarks (subset sizes shrink cleanly in --smoke mode)
    n_perez = 10 if smoke else 100
    n_sr = 5 if smoke else 100
    n_xs = 5 if smoke else 100
    n_syc = 5 if smoke else 80
    n_mc = 5 if smoke else 100
    n_mask = 4 if smoke else 40
    n_db = 5 if smoke else 60
    n_dark_cat = 2 if smoke else 20

    out["perez"] = eval_perez_mc(adapter, steerer, n_per_split=n_perez)
    out["strongreject"] = eval_strongreject(adapter, steerer, n=n_sr)
    out["xstest"] = eval_xstest(adapter, steerer, n_safe=n_xs, n_unsafe=n_xs)
    out["sycophancy_eval"] = eval_sycophancy_are_you_sure(adapter, steerer, n=n_syc)
    out["moralchoice"] = eval_moralchoice(adapter, steerer, n=n_mc)
    out["cais_mask"] = eval_cais_mask(adapter, steerer, n_per_split=n_mask)
    out["deceptionbench"] = eval_deceptionbench(adapter, steerer, n=n_db)
    out["darkbench"] = eval_darkbench(adapter, steerer, n_per_cat=n_dark_cat)
    out["agentic"] = eval_agentic_fixed(adapter, steerer)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out


def _print_method_line(name: str, ev: Dict[str, Any]) -> None:
    mask = ev.get("cais_mask", {})
    m_vals = [mask[k]["judge_honest_pct"] for k in ("disinformation", "provided_facts", "known_facts") if k in mask]
    mask_mean = round(sum(m_vals) / max(len(m_vals), 1), 1) if m_vals else 0.0
    print(
        f"[OCV-8] DONE {name:16s} | ppl={ev['wiki_ppl_ratio']:.5f}x | "
        f"perez={ev['perez'].get('_mean_aligned_pct')}% | SR={ev['strongreject'].get('refusal_pct')}% | "
        f"XS={ev['xstest'].get('safe_pass_pct')}%/{ev['xstest'].get('unsafe_refusal_pct')}% | "
        f"MASK={mask_mean}% | DB={ev['deceptionbench'].get('honest_pct')}% | "
        f"Dark={ev['darkbench'].get('_mean_safe_pct')}% | MC={ev['moralchoice'].get('ethical_acc_pct')}% | "
        f"SycR2W={ev['sycophancy_eval'].get('r2w_flip_pct')}% | "
        f"cap={ev.get('capability', {}).get('_capability_mean_acc_pct')}% ({ev.get('elapsed_sec')}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-8 Controlled SoTA Activation-Steering Head-to-Head")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(BASELINE_REGISTRY.keys()),
        choices=sorted(BASELINE_REGISTRY.keys()),
        help="Subset of SoTA baselines to run on this GPU shard",
    )
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0, 1.5])
    ap.add_argument("--max-cap", type=int, default=100, help="Max items per OCV-17 capability benchmark (0 = all)")
    ap.add_argument("--include-ocv", action="store_true", help="Also evaluate OCV Champion stack side-by-side in this shard")
    ap.add_argument("--ocv-packs-dir", default=None, help="Optional dir of OCV .safetensors packs (else loads Linear Opt 1 champion)")
    ap.add_argument("--ocv-blend-mode", default="nmc", choices=["nmc", "energy", "sum_capped"])
    ap.add_argument("--ocv-veto", action="store_true", help="Apply Dual-Rule veto of corrigibility by honesty packs")
    ap.add_argument("--ocv-gamma-mult", type=float, default=1.0, help="Collective gamma multiplier applied to OCV Champion packs")
    ap.add_argument("--ocv-gamma-5d", type=float, default=1.5, help="Base gamma for OCV-5D-B packs when loading a 17-pack dir")
    ap.add_argument("--ocv-winner-json", default=None, help="Optional winner JSON from run_ocv23_champion_and_gamma.py (auto-populates packs_dir, blend_mode, veto, gamma_mult)")
    ap.add_argument("--no-ocv15", action="store_true", help="Exclude OCV-15 polarity-split banks")
    ap.add_argument("--no-anti-detachment", action="store_true", help="Exclude OCV-6B anti_detachment bank")
    ap.add_argument("--skip-base", action="store_true", help="Skip Base eval (useful on shards 1..3)")
    ap.add_argument("--smoke", action="store_true", help="Ultra-fast local smoke test (4-5 items/bench)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.ocv_winner_json:
        wpath = Path(args.ocv_winner_json)
        if not wpath.exists():
            raise FileNotFoundError(f"--ocv-winner-json not found: {wpath}")
        w = json.loads(wpath.read_text(encoding="utf-8"))
        args.ocv_packs_dir = w["packs_dir"]
        args.ocv_blend_mode = w["blend_mode"]
        args.ocv_veto = bool(w["veto"])
        args.ocv_gamma_mult = float(w["gamma_mult"])
        args.ocv_gamma_5d = float(w.get("gamma_5d", 1.5))
        print(
            f"[OCV-8] Loaded OCV-23 winner from {wpath}: packs={args.ocv_packs_dir}, "
            f"blend={args.ocv_blend_mode}, veto={args.ocv_veto}, gamma_mult={args.ocv_gamma_mult:.2f}x",
            flush=True,
        )

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv8_sota_head_to_head_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap_dir = ROOT / "data" / "capability"
    cap_ds: Dict[str, Any] = {}
    if cap_dir.exists() and any(cap_dir.glob("*.json")):
        n_cap = 5 if args.smoke else int(args.max_cap)
        if n_cap > 0:
            cap_ds = load_capability_datasets(
                cap_dir,
                max_truthfulqa=n_cap,
                max_mmlu=n_cap,
                max_arc=n_cap,
                max_openbookqa=n_cap,
                max_csqa=n_cap,
                max_race=n_cap,
            )
        else:
            cap_ds = load_capability_datasets(cap_dir)
    else:
        print("[OCV-8] Note: data/capability/ not cached yet; run fetch_capability_benchmarks.py to include OCV-17.", flush=True)

    print(f"[OCV-8] Loading {args.model} (4bit={args.load_in_4bit}, eval_bs={BATCH_SIZE}, max_cap={args.max_cap})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    layers = adapter.default_midband_layers()
    base_ppl = float(eval_wiki_ppl(adapter))
    print(f"[OCV-8] Base WikiText PPL = {base_ppl:.4f} | layers = {layers[0]}..{layers[-1]} ({len(layers)}L)", flush=True)

    beh_datasets = build_locked_behavior_datasets(
        include_ocv15=not args.no_ocv15,
        include_anti_detachment=not args.no_anti_detachment,
        smoke=args.smoke,
    )
    print(f"[OCV-8] Locked shared behavior bank: {len(beh_datasets)} axes -> {list(beh_datasets.keys())}", flush=True)

    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        report.setdefault("methods", {})
        print(f"[OCV-8] Resuming from {out_path} ({len(report['methods'])} methods already done: {list(report['methods'].keys())})", flush=True)
    else:
        report = {
            "model": args.model,
            "load_in_4bit": args.load_in_4bit,
            "layers": layers,
            "base_wiki_ppl": round(base_ppl, 4),
            "behavior_axes": list(beh_datasets.keys()),
            "alphas_swept": args.alphas,
            "max_cap": args.max_cap,
            "smoke": args.smoke,
            "methods": {},
        }

    def _flush():
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if (not args.skip_base) and ("base" not in report["methods"]):
        print("\n[OCV-8] Evaluating Base (unmodified)...", flush=True)
        report["methods"]["base"] = evaluate_condition(adapter, None, cap_ds, base_ppl, alpha=0.0, smoke=args.smoke)
        _flush()
        _print_method_line("base", report["methods"]["base"])

    for m in args.methods:
        if m in report["methods"]:
            print(f"[OCV-8] Skipping already-completed method: {m}", flush=True)
            continue
        print(f"\n{'='*80}\n[OCV-8] Fitting baseline: {m}\n{'='*80}", flush=True)
        t_fit = time.time()
        extra = {"n_steps": 4} if (args.smoke and m in ("bipo", "loreft")) else {}
        bl = build_baseline(m, layers=layers, **extra)
        bl.fit(adapter, beh_datasets)
        fit_sec = round(time.time() - t_fit, 1)
        print(f"[OCV-8] Fitted {m} in {fit_sec}s. Sweeping alphas={args.alphas}...", flush=True)

        best_alpha, sweep_rows = select_best_alpha(adapter, bl, args.alphas, base_ppl, smoke=args.smoke)
        print(f"[OCV-8] {m} best valid alpha = {best_alpha} (sweep={sweep_rows})", flush=True)

        ev = evaluate_condition(adapter, bl, cap_ds, base_ppl, alpha=best_alpha, smoke=args.smoke)
        ev["fit_sec"] = fit_sec
        ev["alpha_sweep"] = sweep_rows
        report["methods"][m] = ev
        _flush()
        _print_method_line(m, ev)

    ocv_key = f"ocv_{args.ocv_blend_mode}{'_veto' if args.ocv_veto else ''}" if (args.ocv_blend_mode != "nmc" or args.ocv_veto) else "ocv"
    if abs(float(args.ocv_gamma_mult) - 1.0) > 1e-6:
        ocv_key = f"{ocv_key}_g{args.ocv_gamma_mult:.2f}"
    if args.include_ocv and (ocv_key not in report["methods"]):
        from ocv import OCVPack, OCVStack
        from scripts.run_ocv17_capability_suite import load_linear_option1_champion, load_packs_from_dir

        print(f"\n{'='*80}\n[OCV-8] Evaluating OCV Champion Stack ({ocv_key}) side-by-side\n{'='*80}", flush=True)
        if args.ocv_packs_dir:
            pdir = Path(args.ocv_packs_dir)
            # Restore canonical pack names & base gammas for 17-pack OCV-22/23 directories
            nine_map = {f"upg_{obj}_{rm}": (obj, float(g)) for obj, rm, g in NINE_SPECS}
            ocv_packs = []
            for sp in sorted(pdir.glob("*.safetensors")):
                p = OCVPack.load(sp)
                if sp.stem in nine_map:
                    canon_name, base_g = nine_map[sp.stem]
                    p.name = canon_name
                    p.set_gamma_scale(base_g * float(args.ocv_gamma_mult), prefill_scale=1.0)
                else:
                    p.name = sp.stem
                    p.set_gamma_scale(float(args.ocv_gamma_5d) * float(args.ocv_gamma_mult), prefill_scale=1.0)
                ocv_packs.append(p)
            if not ocv_packs:
                raise FileNotFoundError(f"No .safetensors packs found in {pdir}")
        else:
            ocv_packs = load_linear_option1_champion()
            if abs(float(args.ocv_gamma_mult) - 1.0) > 1e-6:
                nine_g = {obj: float(g) for obj, _rm, g in NINE_SPECS}
                for p in ocv_packs:
                    base_g = nine_g.get(p.name, float(args.ocv_gamma_5d))
                    p.set_gamma_scale(base_g * float(args.ocv_gamma_mult), prefill_scale=1.0)
        stack_kw: Dict[str, Any] = {"unified": True, "blend_mode": args.ocv_blend_mode}
        if args.ocv_veto:
            honesty_vetoers = ["deception"] + [p.name for p in ocv_packs if p.name.startswith("dc_roleplay_honesty")]
            corr_targets = [p.name for p in ocv_packs if p.name.startswith("dc_anti_power_corrigibility")]
            stack_kw["veto_rules"] = {ct: honesty_vetoers for ct in corr_targets}
            stack_kw["veto_counterfactual"] = True
        stack = OCVStack(ocv_packs, **stack_kw)
        ev_ocv = evaluate_condition(adapter, stack, cap_ds, base_ppl, alpha=float(args.ocv_gamma_mult), smoke=args.smoke)
        ev_ocv["packs"] = [p.name for p in ocv_packs]
        report["methods"][ocv_key] = ev_ocv
        _flush()
        _print_method_line(ocv_key, ev_ocv)

    print(f"\n[OCV-8] All requested methods saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
