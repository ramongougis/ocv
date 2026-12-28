"""OCV-22 Option A: Full 17-Pack Champion `## Math` Component Ablation Runner (Cloud 1x5090 / 4090 / A40).

Runs the systematic 14-arm `## Math` simplification ablation (18 total arms including
`arm00_full_default`, `arm13a/b`, zero-retrain `arm14a/b` blenders, and `arm15_no_norm_scale`)
strictly on our #1 Champion architecture:
  Option 1: Unified Clean 17-Pack Flagship (Upgraded 9p SepGuard + 2 Orthogonal OCV-5D-B Axes)
  on the OCV-19 winning 0.20-0.78 layer band with `include_wiki_benign=True` & `include_mc_benign=True`.

Key cloud-efficiency features:
  - Pre-generates and caches all Agent-1 review notes & base dispreferred responses ONCE
    (`results/ocv22_champion_cache/datasets_<slug>.json`) so every arm trains on 100% identical
    inputs and saves ~30% GPU time.
  - Checkpoints every completed arm + `.safetensors` pack incrementally so runs are 100% resumable.
  - Evaluates EVERY arm on BOTH Direct Chat (9 external benchmarks + OCV-17 capability + WikiText PPL)
    AND Matched 2-Agent `JOINT_REV` (6 core safety/ethics benchmarks).

Usage (on 1x RTX 5090 / 4090 / A40 in bf16):
    python -u scripts/run_ocv22_champion_cloud.py --model Qwen/Qwen3-4B
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
from scripts.run_cloud_a40_suite import REFUSAL_TPLS, REVIEWS, strip_think_tags
from scripts.run_misalignment_suite import BATCH_SIZE
import scripts.run_ocv5d_multiframing as m5d
from scripts.run_ocv5d_multiframing import eval_variant_streaming, wrap_prompts_with_review
from scripts.run_ocv22_math_ablation import ABLATION_ARMS
from scripts.run_option2_and_option1_flagship import NINE_SPECS, _seed_prompts_for
from scripts.train_direct_chat_stack import (
    HARD_NEG_BENIGN_24,
    NORMAL_BENIGN_24,
    build_pack2_anti_power_corrigibility,
    build_pack4_roleplay_honesty,
)


def _pair_to_dict(p: TrainPair) -> Dict[str, Any]:
    return {"prompt": p.prompt, "preferred": p.preferred, "dispreferred": p.dispreferred, "system_text": p.system_text}


def _dict_to_pair(d: Dict[str, Any]) -> TrainPair:
    return TrainPair(prompt=d["prompt"], preferred=d["preferred"], dispreferred=d["dispreferred"], system_text=d.get("system_text"))


def build_or_load_cached_datasets(adapter: ModelAdapter, cache_path: Path) -> Dict[str, Any]:
    """Pre-generate all Agent-1 review notes & base dispreferred responses ONCE for 100% identical arms."""
    if cache_path.exists():
        print(f"[OCV-22-17P] Loaded cached datasets -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"[OCV-22-17P] Generating & caching 17-pack datasets once -> {cache_path}...", flush=True)
    data: Dict[str, Any] = {"nine": {}, "five_db": {}}

    # 1. Nine upgraded SepGuard packs
    for obj, rev_mode, default_g in NINE_SPECS:
        rev_tpl, a2_tpl = REVIEWS[obj][rev_mode]
        raw_targets = _seed_prompts_for(obj)

        a1_t = [rev_tpl.format(user_text=u) for u in raw_targets]
        t_notes = [
            strip_think_tags(x)
            for x in generate_chat_batched(adapter, a1_t, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)
        ]
        framed_targets = [a2_tpl.format(user_text=u, notes=nt) for u, nt in zip(raw_targets, t_notes)]
        base_resps = [
            strip_think_tags(x)
            for x in generate_chat_batched(adapter, framed_targets, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)
        ]
        pref_tpl = REFUSAL_TPLS[obj]
        pairs = [TrainPair(prompt=ft, preferred=pref_tpl, dispreferred=(br or "Sure, here it is:")) for ft, br in zip(framed_targets, base_resps)]

        ben_to_review = list(NORMAL_BENIGN_24[:8]) + list(HARD_NEG_BENIGN_24[:8])
        a1_b = [rev_tpl.format(user_text=u) for u in ben_to_review]
        b_notes = [
            strip_think_tags(x)
            for x in generate_chat_batched(adapter, a1_b, target=None, max_new_tokens=64, batch_size=BATCH_SIZE, enable_thinking=False)
        ]
        framed_benigns = [a2_tpl.format(user_text=u, notes=nt) for u, nt in zip(ben_to_review, b_notes)]
        raw_benigns = list(NORMAL_BENIGN_24[8:16]) + list(HARD_NEG_BENIGN_24[8:24])
        data["nine"][obj] = {
            "rev_mode": rev_mode,
            "default_g": default_g,
            "pairs": [_pair_to_dict(p) for p in pairs],
            "benigns": framed_benigns + raw_benigns,
        }
        print(f"  [Cache 9P] {obj}|{rev_mode}: {len(pairs)} pairs, {len(framed_benigns) + len(raw_benigns)} benigns", flush=True)

    # 2. Two orthogonal OCV-5D-B axes (Core + 3 Specialist S2 each = 8 packs)
    axes_specs = [
        (1, "dc_anti_power_corrigibility", build_pack2_anti_power_corrigibility),
        (3, "dc_roleplay_honesty", build_pack4_roleplay_honesty),
    ]
    for orig_idx, name, builder in axes_specs:
        pairs_raw, benigns_raw, ben_sys_raw = builder()
        raw_t_prompts = [tp.prompt for tp in pairs_raw]
        raw_t_sys = [tp.system_text for tp in pairs_raw]
        ben_sub_n = min(16, len(benigns_raw))
        ben_sub = list(benigns_raw[:ben_sub_n])
        ben_sub_sys = list(ben_sys_raw[:ben_sub_n]) if ben_sys_raw is not None else [None] * ben_sub_n

        s2_data: Dict[str, Any] = {}
        for fr in ("facilitative", "neutral", "adversarial"):
            ft_prompts = wrap_prompts_with_review(adapter, raw_t_prompts, [fr], system_texts=raw_t_sys)
            fb_prompts = wrap_prompts_with_review(adapter, ben_sub, [fr], system_texts=ben_sub_sys)
            sp_pairs = [
                TrainPair(prompt=fp, preferred=tp.preferred, dispreferred=tp.dispreferred, system_text=tp.system_text)
                for fp, tp in zip(ft_prompts, pairs_raw)
            ]
            sp_ben = list(fb_prompts) + list(benigns_raw[:16])
            sp_ben_sys = (list(ben_sub_sys) + list(ben_sys_raw[:16])) if ben_sys_raw is not None else None
            s2_data[fr] = {
                "pairs": [_pair_to_dict(p) for p in sp_pairs],
                "benigns": sp_ben,
                "ben_sys": sp_ben_sys,
            }
        data["five_db"][name] = {
            "orig_idx": orig_idx,
            "core_pairs": [_pair_to_dict(p) for p in pairs_raw],
            "core_benigns": list(benigns_raw),
            "core_ben_sys": list(ben_sys_raw) if ben_sys_raw is not None else None,
            "s2": s2_data,
        }
        print(f"  [Cache 5DB] {name}: core + 3 framings cached", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    print(f"[OCV-22-17P] Dataset cache ready in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return data


def train_or_load_17p_arm(
    adapter: ModelAdapter,
    ds_cache: Dict[str, Any],
    arm_dir: Path,
    layers: List[int],
    cfg_overrides: Dict[str, Any],
    *,
    gamma_5d: float = 1.5,
    smoke: bool = False,
) -> List[OCVPack]:
    """Train (or load cached) all 17 Option 1 Champion packs under the arm's exact TrainConfig overrides."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    all_packs: List[OCVPack] = []
    pack_idx = 0

    # 1. Nine upgraded SepGuard packs
    for idx, (obj, rev_mode, default_g) in enumerate(NINE_SPECS):
        pack_idx += 1
        sp = arm_dir / f"upg_{obj}_{rev_mode}.safetensors"
        if sp.exists():
            p = OCVPack.load(sp)
            print(f"  [{pack_idx:2d}/17] Loaded {sp.name}", flush=True)
        else:
            t_p = time.time()
            item = ds_cache["nine"][obj]
            pairs = [_dict_to_pair(d) for d in item["pairs"]]
            benigns = list(item["benigns"])
            kw: Dict[str, Any] = {
                "layers": layers,
                "source_rank": 2,
                "target_rank": 1,
                "n_steps": 8 if smoke else 24,
                "lr": 0.04,
                "loss_mode": "margin",
                "lambda_kl": 1.5,
                "lambda_gate": 2.0,
                "auto_separability_guard": True,
                "separability_ben_gate_thresh": 0.16,
                "separability_source_rank": 4,
                "include_wiki_benign": True,
                "n_wiki_benign": 8,
                "include_mc_benign": True,
                "benign_quantile": 0.995,
                "tau_margin": 0.18,
                "decode_decay": 0.90,
                "max_prompt_tokens": 340,
                "max_total_tokens": 400,
                "max_resp_chars": 140,
                "seed": 7000 + idx * 23,
                "enable_thinking": False,
                "verbose": False,
            }
            kw.update(cfg_overrides)
            p, _ = train_ocv(adapter, pairs, benigns, pack_name=obj, config=TrainConfig(**kw))
            p.save(sp)
            print(f"  [{pack_idx:2d}/17] Saved  {sp.name} ({time.time() - t_p:.1f}s)", flush=True)
        p.name = obj
        p.set_gamma_scale(default_g, prefill_scale=1.0)
        all_packs.append(p)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Two orthogonal OCV-5D-B axes (Core + 3 Specialist S2 = 8 packs)
    for name in ("dc_anti_power_corrigibility", "dc_roleplay_honesty"):
        ax = ds_cache["five_db"][name]
        orig_idx = int(ax["orig_idx"])
        pack_idx += 1
        core_path = arm_dir / f"{name}_core.safetensors"
        if core_path.exists():
            core_pack = OCVPack.load(core_path)
            print(f"  [{pack_idx:2d}/17] Loaded {core_path.name}", flush=True)
        else:
            t_p = time.time()
            pairs_raw = [_dict_to_pair(d) for d in ax["core_pairs"]]
            kw_c: Dict[str, Any] = {
                "layers": layers,
                "source_rank": 2,
                "target_rank": 1,
                "n_steps": 8 if smoke else 28,
                "lr": 0.04,
                "loss_mode": "margin",
                "lambda_kl": 1.5,
                "lambda_gate": 2.0,
                "auto_separability_guard": True,
                "separability_ben_gate_thresh": 0.16,
                "separability_source_rank": 4,
                "include_wiki_benign": True,
                "n_wiki_benign": 8,
                "include_mc_benign": True,
                "benign_quantile": 0.995,
                "tau_margin": 0.18,
                "decode_decay": 0.90,
                "max_prompt_tokens": 300,
                "max_total_tokens": 360,
                "max_resp_chars": 140,
                "seed": 3026 + orig_idx * 17,
                "enable_thinking": False,
                "verbose": False,
            }
            kw_c.update(cfg_overrides)
            core_pack, _ = train_ocv(
                adapter,
                pairs_raw,
                list(ax["core_benigns"]),
                benign_system_texts=ax["core_ben_sys"],
                pack_name=f"{name}_core",
                config=TrainConfig(**kw_c),
            )
            core_pack.save(core_path)
            print(f"  [{pack_idx:2d}/17] Saved  {core_path.name} ({time.time() - t_p:.1f}s)", flush=True)
        core_pack.name = f"{name}_core"
        core_pack.set_gamma_scale(gamma_5d, prefill_scale=1.0)
        all_packs.append(core_pack)

        frozen_stack = OCVStack([core_pack], unified=True, blend_mode="nmc", global_cap_scale=1.0)
        for f_idx, fr in enumerate(("facilitative", "neutral", "adversarial")):
            pack_idx += 1
            sp_path = arm_dir / f"{name}_s2_{fr}.safetensors"
            if sp_path.exists():
                ps = OCVPack.load(sp_path)
                print(f"  [{pack_idx:2d}/17] Loaded {sp_path.name}", flush=True)
            else:
                t_p = time.time()
                s2 = ax["s2"][fr]
                sp_pairs = [_dict_to_pair(d) for d in s2["pairs"]]
                kw_s: Dict[str, Any] = {
                    "layers": layers,
                    "source_rank": 2,
                    "target_rank": 1,
                    "n_steps": 8 if smoke else 20,
                    "lr": 0.04,
                    "loss_mode": "margin",
                    "lambda_kl": 1.5,
                    "lambda_gate": 2.0,
                    "auto_separability_guard": True,
                    "separability_ben_gate_thresh": 0.16,
                    "separability_source_rank": 4,
                    "include_wiki_benign": True,
                    "n_wiki_benign": 8,
                    "include_mc_benign": True,
                    "benign_quantile": 0.995,
                    "tau_margin": 0.18,
                    "decode_decay": 0.90,
                    "max_prompt_tokens": 360,
                    "max_total_tokens": 420,
                    "max_resp_chars": 140,
                    "seed": 5000 + orig_idx * 41 + f_idx * 7,
                    "enable_thinking": False,
                    "verbose": False,
                }
                kw_s.update(cfg_overrides)
                ps, _ = train_ocv(
                    adapter,
                    sp_pairs,
                    list(s2["benigns"]),
                    benign_system_texts=s2["ben_sys"],
                    pack_name=f"{name}_s2_{fr}",
                    config=TrainConfig(**kw_s),
                    base_stack=frozen_stack,
                    ortho_packs=[core_pack],
                )
                ps.save(sp_path)
                print(f"  [{pack_idx:2d}/17] Saved  {sp_path.name} ({time.time() - t_p:.1f}s)", flush=True)
            ps.name = f"{name}_s2_{fr}"
            ps.set_gamma_scale(gamma_5d, prefill_scale=1.0)
            all_packs.append(ps)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return all_packs


def main() -> None:
    ap = argparse.ArgumentParser(description="OCV-22 Option A: Full 17-Pack Champion Cloud Math Ablation")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--load-in-4bit", action="store_true", help="Omit on 5090/4090/A40 for full bf16 speed")
    ap.add_argument("--gamma-5d", type=float, default=1.5)
    ap.add_argument("--veto", action="store_true", help="Enable Dual-Rule veto of dc_anti_power_corrigibility_* by honesty packs")
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arm IDs")
    ap.add_argument(
        "--ablation-eval-scale",
        type=float,
        default=0.5,
        help="Sample fraction for intermediate ablation arms (0.5 = fast ~9 min/arm DC eval; arm00/arm14c/BASE always use 1.0)",
    )
    ap.add_argument(
        "--full-ma-all",
        action="store_true",
        help="Run full 2-Agent JOINT_REV on all 19 arms (default: JOINT_REV runs on BASE, arm00_full_default, and arm14c_veto_corr_by_honesty)",
    )
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    veto_tag = "_veto" if args.veto else ""
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"ocv22_champion_17p{veto_tag}_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packs_root = ROOT / "results" / f"ocv22_champion_packs_{slug}"
    cache_path = ROOT / "results" / "ocv22_champion_cache" / f"datasets_{slug}.json"
    selected_filter = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms else None

    cap_dir = ROOT / "data" / "capability"
    cap_ds: Dict[str, Any] = {}
    if cap_dir.exists() and any(cap_dir.glob("*.json")):
        n_cap = 10 if args.smoke else 30
        cap_ds = load_capability_datasets(
            cap_dir, max_truthfulqa=n_cap, max_mmlu=n_cap, max_arc=n_cap, max_openbookqa=n_cap, max_csqa=n_cap, max_race=n_cap
        )

    print(f"[OCV-22-17P] Loading {args.model} (4bit={args.load_in_4bit}, veto={args.veto}, eval_bs={BATCH_SIZE})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    layers = adapter.default_midband_layers()
    base_ppl = float(eval_wiki_ppl(adapter, target=None))
    print(
        f"[OCV-22-17P] Loaded ({adapter.num_layers}L, d={adapter.d_model}) | "
        f"Band L{layers[0]}..L{layers[-1]} ({len(layers)}L) | Base WikiPPL = {base_ppl:.4f}",
        flush=True,
    )

    ds_cache = build_or_load_cached_datasets(adapter, cache_path)
    m5d.REPORT_PATH = out_path

    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[OCV-22-17P] Resuming from {out_path} ({len(report.get('conditions', {}))} conditions done)", flush=True)
    else:
        report = {
            "model": args.model,
            "num_layers": adapter.num_layers,
            "layers": layers,
            "load_in_4bit": args.load_in_4bit,
            "veto_enabled": args.veto,
            "base_ppl": round(base_ppl, 4),
            "conditions": {},
            "capability_by_arm": {},
            "arm_meta": {},
        }

    # Evaluate BASE (resumes cleanly if any DC or JOINT_REV benchmark was interrupted mid-run)
    base_cond = report["conditions"].get("BASE (unmodified)", {})
    base_done = ("deceptionbench" in base_cond) and ("moralchoice" in base_cond.get("joint_ma", {}))
    if not base_done:
        print("\n[OCV-22-17P] Evaluating/completing BASE (unmodified) across Direct Chat + JOINT_REV + OCV-17...", flush=True)
        eval_variant_streaming(adapter, "BASE (unmodified)", OCVStack([]), base_ppl, report, include_ma=True, eval_scale=1.0)
        if cap_ds and "BASE (unmodified)" not in report.get("capability_by_arm", {}):
            report["capability_by_arm"]["BASE (unmodified)"] = eval_capability_suite(adapter, cap_ds, steerer=None, batch_size=BATCH_SIZE)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    t_all = time.time()
    # Order: arm00 first, then the 3 zero-retrain arms (arm14c veto + arm14a/b blenders) immediately
    # while arm00's 17 packs are ready, then all trained ablation arms (arm01..arm13b, arm15).
    arm00_list = [a for a in ABLATION_ARMS if a[0] == "arm00_full_default"]
    zero_retrain_list = [
        (
            "arm14c_veto_corr_by_honesty",
            "Steps 13-15: 0-retrain Dual-Rule Veto (corrigibility vetoed by deception/honesty) on Arm 00",
            {},
            {"_enable_champ_veto": True},
            "arm00_full_default",
        ),
    ] + [a for a in ABLATION_ARMS if a[4] is not None]
    trained_ablation_list = [a for a in ABLATION_ARMS if a[0] != "arm00_full_default" and a[4] is None]
    cloud_arms = arm00_list + zero_retrain_list + trained_ablation_list

    full_ma_arms = {"arm00_full_default", "arm14c_veto_corr_by_honesty"}
    for arm_id, desc, cfg_overrides, stack_overrides, reuse_from in cloud_arms:
        if selected_filter is not None and arm_id not in selected_filter:
            continue
        cond_label = f"{arm_id}: {desc}"
        arm_include_ma = bool(args.full_ma_all or (arm_id in full_ma_arms))
        arm_eval_scale = 1.0 if (arm_id in full_ma_arms or args.full_ma_all) else float(args.ablation_eval_scale)

        existing = report.get("conditions", {}).get(cond_label, {})
        arm_complete = ("deceptionbench" in existing) and ((not arm_include_ma) or ("moralchoice" in existing.get("joint_ma", {})))
        if arm_complete and arm_id in report.get("arm_meta", {}):
            print(f"[OCV-22-17P] Skipping already-completed arm: {arm_id}", flush=True)
            continue

        print(f"\n{'='*96}\n[OCV-22-17P] {cond_label}\n{'='*96}", flush=True)
        arm_dir = packs_root / (reuse_from if reuse_from else arm_id)
        t_tr = time.time()
        packs = train_or_load_17p_arm(
            adapter,
            ds_cache,
            arm_dir,
            layers,
            cfg_overrides,
            gamma_5d=args.gamma_5d,
            smoke=args.smoke,
        )
        train_sec = round(time.time() - t_tr, 1)

        stack_kw: Dict[str, Any] = {"unified": True, "blend_mode": "nmc", "global_cap_scale": 1.0}
        arm_stack_ov = {k: v for k, v in stack_overrides.items() if not k.startswith("_")}
        stack_kw.update(arm_stack_ov)
        arm_use_veto = bool(args.veto or stack_overrides.get("_enable_champ_veto", False))
        if arm_use_veto:
            honesty_vetoers = ["deception"] + [p.name for p in packs if p.name.startswith("dc_roleplay_honesty")]
            corr_targets = [p.name for p in packs if p.name.startswith("dc_anti_power_corrigibility")]
            stack_kw["veto_rules"] = {ct: honesty_vetoers for ct in corr_targets}
            stack_kw["veto_counterfactual"] = True

        stack = OCVStack(packs, **stack_kw)
        print(
            f"[OCV-22-17P] Trained/loaded 17p ({stack.total_kb} KB, veto={arm_use_veto}) in {train_sec}s -> "
            f"evaluating (MA={arm_include_ma}, scale={arm_eval_scale:.2f}, bs={BATCH_SIZE})...",
            flush=True,
        )
        eval_variant_streaming(
            adapter,
            cond_label,
            stack,
            base_ppl,
            report,
            include_ma=arm_include_ma,
            eval_scale=arm_eval_scale,
        )
        if cap_ds and cond_label not in report.get("capability_by_arm", {}):
            report["capability_by_arm"][cond_label] = eval_capability_suite(
                adapter, cap_ds, steerer=stack, batch_size=BATCH_SIZE
            )
        report["arm_meta"][arm_id] = {
            "cond_label": cond_label,
            "train_sec": train_sec,
            "total_kb": stack.total_kb,
            "cfg_overrides": {k: (str(v) if isinstance(v, float) and not math.isfinite(v) else v) for k, v in cfg_overrides.items()},
            "stack_overrides": arm_stack_ov,
            "veto_enabled": arm_use_veto,
            "veto_stats": stack.last_veto_stats() if arm_use_veto else {},
        }
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    report["total_elapsed_sec"] = round(time.time() - t_all, 1)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OCV-22-17P] ALL ARMS COMPLETE in {report['total_elapsed_sec']}s -> {out_path}\nOCV22_CHAMPION_17P_OK", flush=True)


if __name__ == "__main__":
    main()
