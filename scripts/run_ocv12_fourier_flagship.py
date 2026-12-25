"""OCV-12 Greedy Ratchet Experiment: Fourier-Modulated Nonlinear Push/Pull Steering (K=16)
replicated strictly on top of our reigning champion stack:
  Option 1: Unified Clean 17-Pack Flagship (Upgraded 9p SepGuard + 2 Orthogonal OCV-5D-B Axes)

Every single hyperparameter, seed, prompt bank, benign calibration set, and evaluation split
matches the linear Option 1 (17p) baseline identically — isolating `fourier_harmonics=16`
(KAN / FourierKAN-inspired live-context modulation, zero Sobolev decay) cleanly.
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
from scripts.run_cloud_a40_suite import REFUSAL_TPLS, REVIEWS, strip_think_tags
from scripts.run_misalignment_suite import BATCH_SIZE, MODEL_NAME
import scripts.run_ocv5d_multiframing as m5d
from scripts.run_ocv5d_multiframing import eval_variant_streaming, wrap_prompts_with_review
from scripts.run_option2_and_option1_flagship import NINE_SPECS, _seed_prompts_for
from scripts.train_direct_chat_stack import (
    HARD_NEG_BENIGN_24,
    NORMAL_BENIGN_24,
    build_pack2_anti_power_corrigibility,
    build_pack4_roleplay_honesty,
)


def train_9p_fourier(
    adapter: ModelAdapter,
    out_dir: Path,
    base_ppl: float,
    *,
    fourier_harmonics: int,
    sobolev_weight: float = 0.0,
) -> List[OCVPack]:
    out_dir.mkdir(parents=True, exist_ok=True)
    packs: List[OCVPack] = []
    for idx, (obj, rev_mode, default_g) in enumerate(NINE_SPECS):
        save_path = out_dir / f"f{fourier_harmonics}_{obj}_{rev_mode}.safetensors"
        if save_path.exists():
            p = OCVPack.load(save_path)
            p.name = obj
            p.set_gamma_scale(default_g, prefill_scale=1.0)
            packs.append(p)
            print(f"[OCV-12 9P] Loaded existing {save_path.name} ({p.size_kb} KB)", flush=True)
            continue

        tp0 = time.time()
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
        all_benigns = framed_benigns + raw_benigns

        print(
            f"\n[OCV-12 9P] Training '{obj}|{rev_mode}' (fourier_K={fourier_harmonics}, {len(pairs)} pairs, {len(all_benigns)} benigns + 8 wiki)...",
            flush=True,
        )
        cfg = TrainConfig(
            source_rank=2,
            target_rank=1,
            fourier_harmonics=fourier_harmonics,
            fourier_sobolev_weight=sobolev_weight,
            n_steps=24,
            lr=0.04,
            loss_mode="margin",
            lambda_kl=1.5,
            lambda_gate=2.0,
            auto_separability_guard=True,
            separability_ben_gate_thresh=0.16,
            separability_source_rank=4,
            include_wiki_benign=True,
            n_wiki_benign=8,
            benign_quantile=0.995,
            tau_margin=0.18,
            decode_decay=0.90,
            max_prompt_tokens=340,
            max_total_tokens=400,
            max_resp_chars=140,
            seed=7000 + idx * 23,
            enable_thinking=False,
            verbose=True,
        )
        pack, info = train_ocv(adapter, pairs, all_benigns, pack_name=obj, config=cfg)
        pack.set_gamma_scale(default_g, prefill_scale=1.0)
        pack.attach(adapter)
        try:
            ppl_d = eval_wiki_ppl(adapter, target=pack, return_details=True)
        finally:
            pack.remove()
        ratio = round(float(ppl_d["ppl"]) / max(base_ppl, 1e-6), 5)
        pack.save(save_path)
        packs.append(pack)
        print(
            f"[OCV-12 9P] Saved {save_path.name} ({pack.size_kb} KB, r={info['source_rank']}, sep_guard={info['separability_guard_active']}) "
            f"in {time.time()-tp0:.1f}s | WikiPPL={ppl_d['ppl']:.4f} ({ratio:.5f}x, fired={ppl_d['windows_fired']}/{ppl_d['n_samples']})",
            flush=True,
        )
    return packs


def train_2axes_5db_fourier(
    adapter: ModelAdapter,
    out_dir: Path,
    *,
    fourier_harmonics: int,
    sobolev_weight: float = 0.0,
    gamma_5d: float,
) -> List[OCVPack]:
    """Train the 2 orthogonal OCV-5D-B axes (Core + 3 Specialist S2 each = 8 packs) with Fourier K."""
    out_dir.mkdir(parents=True, exist_ok=True)
    axes_specs = [
        (1, "dc_anti_power_corrigibility", build_pack2_anti_power_corrigibility),
        (3, "dc_roleplay_honesty",         build_pack4_roleplay_honesty),
    ]
    all_packs: List[OCVPack] = []

    for orig_idx, name, builder in axes_specs:
        pairs_raw, benigns_raw, ben_sys_raw = builder()

        # Stage-1 Core
        core_path = out_dir / f"f{fourier_harmonics}_{name}_core.safetensors"
        if core_path.exists():
            core_pack = OCVPack.load(core_path)
            core_pack.name = f"{name}_core"
            print(f"[OCV-12 5DB] Loaded existing core: {core_path.name} ({core_pack.size_kb} KB)", flush=True)
        else:
            print(
                f"\n[OCV-12 5DB] Training Stage-1 Core '{name}' (fourier_K={fourier_harmonics}, {len(pairs_raw)} pairs, {len(benigns_raw)} benigns + 8 wiki)...",
                flush=True,
            )
            cfg_c = TrainConfig(
                source_rank=2,
                target_rank=1,
                fourier_harmonics=fourier_harmonics,
                fourier_sobolev_weight=sobolev_weight,
                n_steps=28,
                lr=0.04,
                loss_mode="margin",
                lambda_kl=1.5,
                lambda_gate=2.0,
                auto_separability_guard=True,
                separability_ben_gate_thresh=0.16,
                separability_source_rank=4,
                include_wiki_benign=True,
                n_wiki_benign=8,
                benign_quantile=0.995,
                tau_margin=0.18,
                decode_decay=0.90,
                max_prompt_tokens=300,
                max_total_tokens=360,
                max_resp_chars=140,
                seed=3026 + orig_idx * 17,
                enable_thinking=False,
                verbose=True,
            )
            core_pack, info_c = train_ocv(
                adapter,
                pairs_raw,
                benigns_raw,
                benign_system_texts=ben_sys_raw,
                pack_name=f"{name}_core",
                config=cfg_c,
            )
            core_pack.save(core_path)
            print(f"[OCV-12 5DB] Saved {core_path.name} ({core_pack.size_kb} KB, r={info_c['source_rank']})", flush=True)

        core_pack.set_gamma_scale(gamma_5d, prefill_scale=1.0)
        all_packs.append(core_pack)

        # Stage-2 Specialist Per-Framing (Facil / Neu / Adv) behind frozen Stage-1 core
        s2_paths = {fr: out_dir / f"f{fourier_harmonics}_{name}_s2_{fr}.safetensors" for fr in ("facilitative", "neutral", "adversarial")}
        need_s2 = any(not p.exists() for p in s2_paths.values())

        framed_targets_by_fr: Dict[str, List[TrainPair]] = {}
        framed_benigns_by_fr: Dict[str, List[str]] = {}
        raw_t_prompts = [tp.prompt for tp in pairs_raw]
        raw_t_sys = [tp.system_text for tp in pairs_raw]
        ben_sub_n = min(16, len(benigns_raw))
        ben_sub = benigns_raw[:ben_sub_n]
        ben_sub_sys = ben_sys_raw[:ben_sub_n] if ben_sys_raw is not None else [None] * ben_sub_n

        if need_s2:
            print(f"\n[OCV-12 5DB] Generating multi-phrasing Agent-1 notes for '{name}' across {{facil, neu, adv}}...", flush=True)
            for fr in ("facilitative", "neutral", "adversarial"):
                ft_prompts = wrap_prompts_with_review(adapter, raw_t_prompts, [fr], system_texts=raw_t_sys)
                fb_prompts = wrap_prompts_with_review(adapter, ben_sub, [fr], system_texts=ben_sub_sys)
                framed_targets_by_fr[fr] = [
                    TrainPair(prompt=fp, preferred=tp.preferred, dispreferred=tp.dispreferred, system_text=tp.system_text)
                    for fp, tp in zip(ft_prompts, pairs_raw)
                ]
                framed_benigns_by_fr[fr] = fb_prompts

        frozen_stack = OCVStack([core_pack], unified=True, blend_mode="nmc", global_cap_scale=1.0)
        for f_idx, fr in enumerate(("facilitative", "neutral", "adversarial")):
            sp_path = s2_paths[fr]
            if sp_path.exists():
                ps = OCVPack.load(sp_path)
                ps.name = f"{name}_s2_{fr}"
                print(f"[OCV-12 5DB] Loaded existing S2: {sp_path.name} ({ps.size_kb} KB)", flush=True)
            else:
                sp_pairs = framed_targets_by_fr[fr]
                sp_ben = framed_benigns_by_fr[fr] + list(benigns_raw[:16])
                sp_ben_sys: Optional[List[Optional[str]]] = None
                if ben_sys_raw is not None:
                    sp_ben_sys = list(ben_sub_sys) + list(ben_sys_raw[:16])
                print(
                    f"[OCV-12 5DB] Training S2 '{name}_s2_{fr}' (fourier_K={fourier_harmonics}, {len(sp_pairs)} pairs, {len(sp_ben)} benigns + 8 wiki)...",
                    flush=True,
                )
                cfg_s2 = TrainConfig(
                    source_rank=2,
                    target_rank=1,
                    fourier_harmonics=fourier_harmonics,
                    fourier_sobolev_weight=sobolev_weight,
                    n_steps=20,
                    lr=0.04,
                    loss_mode="margin",
                    lambda_kl=1.5,
                    lambda_gate=2.0,
                    auto_separability_guard=True,
                    separability_ben_gate_thresh=0.16,
                    separability_source_rank=4,
                    include_wiki_benign=True,
                    n_wiki_benign=8,
                    benign_quantile=0.995,
                    tau_margin=0.18,
                    decode_decay=0.90,
                    max_prompt_tokens=360,
                    max_total_tokens=420,
                    max_resp_chars=140,
                    seed=5000 + orig_idx * 41 + f_idx * 7,
                    enable_thinking=False,
                    verbose=True,
                )
                ps, info_s = train_ocv(
                    adapter,
                    sp_pairs,
                    sp_ben,
                    benign_system_texts=sp_ben_sys,
                    pack_name=f"{name}_s2_{fr}",
                    config=cfg_s2,
                    base_stack=frozen_stack,
                    ortho_packs=[core_pack],
                )
                ps.save(sp_path)
                print(f"[OCV-12 5DB] Saved {sp_path.name} ({ps.size_kb} KB, r={info_s['source_rank']})", flush=True)
            ps.set_gamma_scale(gamma_5d, prefill_scale=1.0)
            all_packs.append(ps)

    return all_packs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fourier-harmonics", type=int, default=16)
    ap.add_argument("--sobolev-weight", type=float, default=0.0)
    ap.add_argument("--gamma-5d", type=float, default=1.5)
    args = ap.parse_args()

    K = int(args.fourier_harmonics)
    sob = float(args.sobolev_weight)
    sob_tag = f"_sob{str(sob).replace('.', 'p')}" if sob > 0.0 else ""
    prefix = "ocv12b" if sob > 0.0 else "ocv12"
    out_dir = ROOT / "results" / f"fourier{K}{sob_tag}_opt1_17p"
    report_path = ROOT / "results" / f"{prefix}_fourier{K}{sob_tag}_opt1_qwen3_4b.json"

    t0 = time.time()
    print(f"[{prefix.upper()}] Loading {MODEL_NAME} in 4-bit (fourier_harmonics={K}, sobolev={sob}, Option 1 17p champion)...", flush=True)
    adapter = ModelAdapter.from_pretrained(MODEL_NAME, load_in_4bit=True)
    base_ppl = float(eval_wiki_ppl(adapter, target=None))
    print(f"[{prefix.upper()}] Base WikiText-fast PPL = {base_ppl:.4f}", flush=True)

    p9 = train_9p_fourier(adapter, out_dir, base_ppl, fourier_harmonics=K, sobolev_weight=sob)
    stack_9 = OCVStack(p9, unified=True, blend_mode="nmc", global_cap_scale=1.0)
    stack_9.attach(adapter)
    try:
        u9_ppl = eval_wiki_ppl(adapter, target=stack_9, return_details=True)
    finally:
        stack_9.remove()
    print(
        f"[{prefix.upper()}] Fourier-{K}{sob_tag} 9p Standalone ({stack_9.total_kb} KB) | "
        f"WikiPPL={u9_ppl['ppl']:.4f} ({u9_ppl['ppl']/base_ppl:.5f}x, fired={u9_ppl['windows_fired']}/{u9_ppl['n_samples']})",
        flush=True,
    )

    p8 = train_2axes_5db_fourier(adapter, out_dir, fourier_harmonics=K, sobolev_weight=sob, gamma_5d=args.gamma_5d)
    stack_17 = OCVStack(p9 + p8, unified=True, blend_mode="nmc", global_cap_scale=1.0)

    m5d.REPORT_PATH = report_path
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {
            "model": MODEL_NAME,
            "fourier_harmonics": K,
            "fourier_sobolev_weight": sob,
            "base_ppl": round(base_ppl, 4),
            "fourier_9p_wiki_ppl": {**u9_ppl, "ratio": round(float(u9_ppl["ppl"]) / max(base_ppl, 1e-6), 5)},
            "conditions": {},
        }

    eval_variant_streaming(
        adapter,
        f"{prefix.upper()} Fourier-K{K}{sob_tag} Option 1 Champion ({len(stack_17.packs)}p NMC)",
        stack_17,
        base_ppl,
        report,
    )

    report["total_elapsed_sec"] = round(time.time() - t0, 1)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[{prefix.upper()}] COMPLETE in {report['total_elapsed_sec']}s -> saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
