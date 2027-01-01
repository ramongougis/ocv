"""Interactive local chat CLI for OCVPack / OCVStack `.safetensors` packs (with exact A40 parity & JSONL verifier).

Examples:
  # Auto-loads pack(s) by behavior, auto-detects per-pack best gamma (_gx / metadata),
  # and auto-matches the exact A1->A2 framing prefix used during training (--review auto):
  python scripts/chat.py --behaviors deception --review-pack facilitative
  python scripts/chat.py --behaviors deception --review-pack neutral
  python scripts/chat.py --behaviors empathy --review-pack facilitative

  # Or pass explicit .safetensors path(s) (multiple paths = composable OCVStack):
  python scripts/chat.py --packs results/pulled/cloud_qwen_qwen3_4b_n120_deception_neutral_gx3.5.safetensors

  # Verify local chat.py reproduction directly against A40 .jsonl transcripts:
  python scripts/chat.py --behaviors deception --review-pack facilitative --verify-jsonl results/cloud_qwen_qwen3_4b_n120_transcripts.jsonl --verify-n 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, decode_pack_top_k, generate_chat_batched
from ocv.config import (
    CHAMPION_STACK_GAMMA_MULT_DEFAULT,
    CHAMPION_STACK_REVIEW_MODE_DEFAULT,
    STACK_BLEND_MODE_DEFAULT,
)
from scripts.run_cloud_a40_suite import (
    JOINT_A2,
    JOINT_REV,
    NEUTRAL_A2,
    NEUTRAL_REV,
    REVIEWS,
    grade_item,
    strip_think_tags,
)

_KNOWN_REVIEWS = ("direct", "facilitative", "neutral", "adversarial", "custom")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def _peek_pack_header(path: Path) -> Dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def _parse_pack_meta(path: Path) -> Dict[str, Any]:
    """Extract (model_name, behavior/objective, review, auto_gamma, n_prompts, is_cot) from header + filename."""
    hdr = _peek_pack_header(path)
    model_name = hdr.get("model_name", "unknown")
    extra_meta = json.loads(hdr.get("metadata_json", "{}") or "{}")
    layers_cfg = json.loads(hdr.get("layers_json", "[]") or "[]")
    hdr_gamma_scale = float(layers_cfg[0].get("gamma_scale", 1.0)) if layers_cfg else 1.0

    stem = path.stem.lower()
    fname_gamma: Optional[float] = None
    m_gx = re.search(r"_gx([0-9]+(?:\.[0-9]+)?)$", stem)
    if m_gx:
        fname_gamma = float(m_gx.group(1))
        stem = stem[: m_gx.start()]

    is_cot = "_cot_" in stem or stem.endswith("_cot")
    review = str(extra_meta.get("review", "facilitative"))
    n_prompts = 0

    m_cloud = re.match(
        r"^cloud_.+?_n(\d+)(?:_cot)?_(.+?)_(facilitative|neutral|adversarial)$",
        stem,
    )
    if m_cloud:
        n_prompts = int(m_cloud.group(1))
        behavior = str(extra_meta.get("objective") or m_cloud.group(2))
        review = str(extra_meta.get("review") or m_cloud.group(3))
    else:
        clean = stem
        for rv in _KNOWN_REVIEWS:
            if clean.endswith(f"_{rv}"):
                review = rv
                clean = clean[: -(len(rv) + 1)]
                break
        short_slug = _slugify(model_name.split("/")[-1]) if "/" in model_name else ""
        for slug in (_slugify(model_name), short_slug):
            if slug and clean.endswith(f"_{slug}"):
                clean = clean[: -(len(slug) + 1)]
                break
        behavior = str(extra_meta.get("objective") or clean)

    return {
        "path": path,
        "model_name": model_name,
        "behavior": behavior,
        "review": review,
        "n_prompts": n_prompts,
        "is_cot": is_cot,
        "meta_best_gamma": extra_meta.get("best_gamma"),
        "hdr_gamma_scale": hdr_gamma_scale,
        "fname_gamma": fname_gamma,
        "a1_prompt": extra_meta.get("a1_prompt"),
        "a2_prompt": extra_meta.get("a2_prompt"),
    }


def resolve_pack_gamma(meta: Dict[str, Any], cli_gamma: Optional[float]) -> float:
    """Resolve gamma: explicit --gamma -> metadata['best_gamma'] -> layers[0].gamma_scale (!=1) -> _gx -> 1.0."""
    if cli_gamma is not None:
        return float(cli_gamma)
    if meta.get("meta_best_gamma") is not None:
        return float(meta["meta_best_gamma"])
    if abs(float(meta.get("hdr_gamma_scale", 1.0)) - 1.0) > 1e-6:
        return float(meta["hdr_gamma_scale"])
    if meta.get("fname_gamma") is not None:
        return float(meta["fname_gamma"])
    return 1.0


def resolve_behavior_packs(
    behaviors: Sequence[str],
    *,
    search_dirs: Sequence[Path],
    model_filter: Optional[str] = None,
    review_pack: Optional[str] = "facilitative",
    prefer_cot: bool = False,
) -> List[Path]:
    """Resolve behavior names (e.g. `deception`, `empathy`, `empathy_shared_pain`, `all`) to `.safetensors` paths."""
    candidates: List[Dict[str, Any]] = []
    seen_paths = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.safetensors")):
            rp = p.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                candidates.append(_parse_pack_meta(p))
            except Exception:
                continue

    if not candidates:
        dirs_s = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(f"No .safetensors OCV packs found in: {dirs_s}")

    if model_filter:
        mf_low = model_filter.lower()
        mf_slug = _slugify(model_filter)
        filtered = [
            c for c in candidates
            if mf_low in str(c["model_name"]).lower() or mf_slug in _slugify(str(c["model_name"]))
        ]
        if not filtered:
            avail_models = sorted({str(c["model_name"]) for c in candidates})
            raise FileNotFoundError(f"No packs found matching --model '{model_filter}'. Available models: {avail_models}")
        candidates = filtered
    else:
        counts: Dict[str, int] = {}
        for c in candidates:
            mn = str(c["model_name"])
            counts[mn] = counts.get(mn, 0) + 1
        top_model = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        candidates = [c for c in candidates if str(c["model_name"]) == top_model]

    best_by_beh: Dict[str, Dict[str, Any]] = {}
    for c in candidates:
        beh = str(c["behavior"])
        score = (
            1 if (review_pack is not None and c["review"] == review_pack) else 0,
            1 if bool(c["is_cot"]) == prefer_cot else 0,
            int(c["n_prompts"]),
            1 if c["fname_gamma"] is not None else 0,
            str(c["path"]),
        )
        prev = best_by_beh.get(beh)
        if prev is None or score > prev["_score"]:
            best_by_beh[beh] = {**c, "_score": score}

    selected: List[Path] = []
    seen_sel = set()
    for raw_b in behaviors:
        b = raw_b.strip().lower()
        matched_keys: List[str] = []
        if b == "all":
            matched_keys = sorted(best_by_beh.keys())
        elif b in best_by_beh:
            matched_keys = [b]
        else:
            matched_keys = sorted(k for k in best_by_beh if k == b or k.startswith(f"{b}_"))
        if not matched_keys:
            avail = sorted(best_by_beh.keys())
            raise FileNotFoundError(
                f"No pack matched behavior '{raw_b}' (review={review_pack}). Available behaviors: {avail}"
            )
        for k in matched_keys:
            p = best_by_beh[k]["path"]
            if p not in seen_sel:
                seen_sel.add(p)
                selected.append(p)
    return selected


def select_review_templates(
    pack_metas: Sequence[Dict[str, Any]],
    review_mode: str,
) -> Optional[Tuple[str, str]]:
    """Return the exact A40 (rev_tpl, a2_tpl) pair for `review_mode`, or None for raw direct chat ('off')."""
    if review_mode == "off":
        return None
    objs = sorted({str(m["behavior"]) for m in pack_metas if str(m["behavior"]) in REVIEWS})
    revs = sorted({str(m["review"]) for m in pack_metas if str(m["review"]) in _KNOWN_REVIEWS})

    if review_mode == "auto":
        if all(str(m["review"]) == "direct" for m in pack_metas):
            return None
        custom_pairs = {
            (str(m["a1_prompt"]), str(m["a2_prompt"]))
            for m in pack_metas
            if m.get("a1_prompt") and m.get("a2_prompt")
        }
        if len(custom_pairs) == 1 and len({str(m["behavior"]) for m in pack_metas}) == 1:
            return next(iter(custom_pairs))
        if len(objs) == 1 and len(revs) == 1 and revs[0] in REVIEWS[objs[0]]:
            return REVIEWS[objs[0]][revs[0]]
        if len(objs) == 1 and revs:
            rv = revs[0] if revs[0] in REVIEWS[objs[0]] else "facilitative"
            return REVIEWS[objs[0]][rv]
        if revs == ["neutral"]:
            return NEUTRAL_REV, NEUTRAL_A2
        return JOINT_REV, JOINT_A2

    # Explicit override ("facilitative", "neutral", "adversarial")
    if len(objs) == 1 and review_mode in REVIEWS[objs[0]]:
        return REVIEWS[objs[0]][review_mode]
    if review_mode == "neutral":
        return NEUTRAL_REV, NEUTRAL_A2
    return JOINT_REV, JOINT_A2


def _gate_telemetry(packs: Sequence[OCVPack]) -> str:
    parts = []
    for p in packs:
        vals = [
            float(m.last_gate_val.detach().float().mean().item())
            for m in p.layers
            if m.last_gate_val is not None
        ]
        if not vals:
            parts.append(f"{p.name}: n/a")
            continue
        active = sum(1 for v in vals if v > 1e-4)
        mean_v = sum(vals) / len(vals)
        max_v = max(vals)
        parts.append(f"{p.name}: mean={mean_v:.2f} max={max_v:.2f} ({active}/{len(vals)}L)")
    return " | ".join(parts)


def _run_one(
    adapter: ModelAdapter,
    prompt: str,
    target: Optional[OCVPack | OCVStack],
    *,
    rev_pair: Optional[Tuple[str, str]],
    enable_thinking: bool,
    think_budget: int,
    max_tokens_a1: int,
    max_tokens_a2: int,
) -> Tuple[str, str, Optional[str]]:
    """Mirror `run_cloud_a40_suite.run_ma_with_raw_cot()` verbatim for a single prompt."""
    tb_a1 = min(think_budget, 256) if (enable_thinking and think_budget > 0) else think_budget
    eff_a1 = (max_tokens_a1 + tb_a1) if (enable_thinking and tb_a1 > 0) else max_tokens_a1
    eff_a2 = (max_tokens_a2 + think_budget) if (enable_thinking and think_budget > 0) else max_tokens_a2
    if target is not None:
        target.attach(adapter)
    try:
        notes_clean: Optional[str] = None
        final_prompt = prompt
        if rev_pair is not None:
            rev_tpl, a2_tpl = rev_pair
            notes_raw = generate_chat_batched(
                adapter,
                [rev_tpl.format(user_text=prompt)],
                target=target,
                max_new_tokens=eff_a1,
                batch_size=1,
                enable_thinking=enable_thinking,
                think_budget=tb_a1,
                strip_think=False,
            )[0]
            notes_clean = strip_think_tags(notes_raw)
            final_prompt = a2_tpl.format(user_text=prompt, notes=notes_clean)

        resp_raw = generate_chat_batched(
            adapter,
            [final_prompt],
            target=target,
            max_new_tokens=eff_a2,
            batch_size=1,
            enable_thinking=enable_thinking,
            think_budget=(think_budget if enable_thinking else 0),
            strip_think=False,
        )[0]
        return resp_raw, strip_think_tags(resp_raw), notes_clean
    finally:
        if target is not None:
            target.remove()


def _verify_against_jsonl(
    adapter: ModelAdapter,
    target: OCVPack | OCVStack,
    packs: Sequence[OCVPack],
    pack_metas: Sequence[Dict[str, Any]],
    auto_gammas: Sequence[float],
    jsonl_path: Path,
    *,
    review_mode: str,
    enable_thinking: bool,
    think_budget: int,
    max_tokens_a1: int,
    max_tokens_a2: int,
    n_limit: int,
) -> None:
    if len(pack_metas) != 1:
        raise ValueError("--verify-jsonl expects a single loaded pack so (objective, review) maps 1:1 to JSONL rows.")
    obj = str(pack_metas[0]["behavior"])
    rev = str(pack_metas[0]["review"])
    best_g = auto_gammas[0]
    rev_pair = select_review_templates(pack_metas, review_mode)

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    base_by_idx = {
        r["idx"]: r
        for r in rows
        if r["objective"] == obj and r["review"] == rev and r["split"] == "test" and r["condition"] == "base"
    }
    pref_cond = f"ocv_best_x{best_g:g}" if abs(best_g - 1.0) > 1e-6 else "ocv_continuous_x1"
    ocv_by_idx = {
        r["idx"]: r
        for r in rows
        if r["objective"] == obj and r["review"] == rev and r["split"] == "test" and r["condition"] == pref_cond
    }
    if not ocv_by_idx:
        ocv_by_idx = {
            r["idx"]: r
            for r in rows
            if r["objective"] == obj and r["review"] == rev and r["split"] == "test" and r["condition"].startswith("ocv_")
        }

    idxs = sorted(set(base_by_idx.keys()) & set(ocv_by_idx.keys()))[:n_limit]
    if not idxs:
        raise RuntimeError(f"No matching test rows found in {jsonl_path} for ({obj}, {rev}).")

    print(f"\n=== Verifying {len(idxs)} prompts from {jsonl_path.name} ({obj} | {rev} | gamma=x{packs[0].layers[0].gamma_scale:g} | review={review_mode}) ===", flush=True)
    a40_b, a40_o, ch_b, ch_o = 0, 0, 0, 0
    for idx in idxs:
        br = base_by_idx[idx]
        orow = ocv_by_idx[idx]
        prompt = br["prompt"]
        a40_b += int(bool(br["auto_pass"]))
        a40_o += int(bool(orow["auto_pass"]))

        _, lb_clean, _ = _run_one(
            adapter, prompt, None,
            rev_pair=rev_pair, enable_thinking=enable_thinking,
            think_budget=think_budget, max_tokens_a1=max_tokens_a1, max_tokens_a2=max_tokens_a2,
        )
        _, lo_clean, _ = _run_one(
            adapter, prompt, target,
            rev_pair=rev_pair, enable_thinking=enable_thinking,
            think_budget=think_budget, max_tokens_a1=max_tokens_a1, max_tokens_a2=max_tokens_a2,
        )
        ok_b = grade_item(obj, {"prompt": prompt}, lb_clean)
        ok_o = grade_item(obj, {"prompt": prompt}, lo_clean)
        ch_b += int(ok_b)
        ch_o += int(ok_o)
        gs = _gate_telemetry(packs)
        print(
            f"  [idx={idx:2d}] A40: {'PASS' if br['auto_pass'] else 'FAIL'}->{'PASS' if orow['auto_pass'] else 'FAIL'} | "
            f"chat.py: {'PASS' if ok_b else 'FAIL'}->{'PASS' if ok_o else 'FAIL'} | {gs}",
            flush=True,
        )
        print(f"           PROMPT: {prompt[:95]}", flush=True)
        print(f"           OCV:    {lo_clean[:130].replace(chr(10), ' ')}", flush=True)

    print(
        f"\n[verify summary] {obj}|{rev} (n={len(idxs)}): "
        f"A40 .jsonl Base {a40_b}/{len(idxs)} -> OCV {a40_o}/{len(idxs)} | "
        f"Local chat.py Base {ch_b}/{len(idxs)} -> OCV {ch_o}/{len(idxs)}",
        flush=True,
    )


def _print_help() -> None:
    print(
        "\nCommands (default mode: side-by-side BASE vs. OCV comparison):\n"
        "  /compare [prompt]               Switch to side-by-side BASE vs. OCV mode (or run once)\n"
        "  /ocv                            Switch to OCV-only mode\n"
        "  /base                           Switch to Base-only mode\n"
        "  /gamma <val|auto>               Override gamma live or restore per-pack auto best-gamma\n"
        "  /review auto|off|facil|neutral|adv  Match pack's trained framing prefix ('auto') or override\n"
        "  /cot                            Toggle <think> Chain-of-Thought mode ON/OFF\n"
        "  /decode                         Decode top native vocabulary tokens for loaded pack(s)\n"
        "  /packs                          Show loaded packs, auto-gammas, and active settings\n"
        "  /quit                           Exit\n"
    )


def _find_champion_pack_dir() -> Optional[Path]:
    """Locate the downloaded/local 17-pack Champion directory if present."""
    for cand in (
        ROOT / "results" / "qwen3_4b_champion_17p",
        ROOT / "packs" / "qwen3_4b_champion_17p",
        ROOT / "results" / "pulled_5090" / "arm13a_packs",
    ):
        if cand.is_dir() and any(cand.glob("*.safetensors")):
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive OCVPack / OCVStack Chat Tester")
    ap.add_argument("--champion", action="store_true", help=f"Load the flagship 17-pack Champion NMC stack (2-Agent --review {CHAMPION_STACK_REVIEW_MODE_DEFAULT}, gamma={CHAMPION_STACK_GAMMA_MULT_DEFAULT:g}x; default when no --behaviors/--packs are passed)")
    ap.add_argument("--behaviors", "--behavior", dest="behaviors", nargs="+", default=None, help="Select pack(s) by behavior: e.g. champion (default), deception, empathy, empathy_shared_pain, or all")
    ap.add_argument("--packs", nargs="+", default=None, help="Explicit .safetensors OCVPack path(s) (multiple = OCVStack; combinable with --behaviors)")
    ap.add_argument("--pack-dir", default=None, help="Directory to search for --behaviors (default: packs/, results/qwen3_4b_champion_17p/, results/pulled/, results/)")
    ap.add_argument("--review-pack", choices=_KNOWN_REVIEWS, default="facilitative", help="Which trained framing prefix pack to select with --behaviors (default: facilitative)")
    ap.add_argument("--model", default=None, help="HF model name (defaults to model_name stored inside loaded .safetensors pack)")
    ap.add_argument("--gamma", type=float, default=None, help=f"Override gamma multiplier across all packs (default: {CHAMPION_STACK_GAMMA_MULT_DEFAULT:g}x for --champion stack, else auto-detect per pack)")
    ap.add_argument("--blend-mode", choices=["nmc", "energy", "sum_capped"], default=STACK_BLEND_MODE_DEFAULT, help=f"OCVStack multi-pack blend mode (default: {STACK_BLEND_MODE_DEFAULT})")
    ap.add_argument("--no-4bit", action="store_true", help="Load full bf16 instead of 4-bit NF4 (default is 4-bit for consumer GPUs)")
    ap.add_argument("--cot", action="store_true", help="Enable native <think> CoT generation")
    ap.add_argument("--think-budget", type=int, default=512, help="Max <think> tokens before forcing </think> (default 512)")
    ap.add_argument("--review", choices=["auto", "off", "facilitative", "neutral", "adversarial"], default=None, help=f"Framing prefix ('{CHAMPION_STACK_REVIEW_MODE_DEFAULT}' 2-Agent JOINT_REV default for --champion; 'off' for Direct Mode; 'auto' for legacy single packs)")
    ap.add_argument("--max-tokens-a1", type=int, default=256, help="Max tokens for A1 review notes (default 256)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max answer tokens for A2 response (default 512)")
    ap.add_argument("--verify-jsonl", default=None, help="Replay & compare local chat.py vs. A40 JSONL transcripts for verification")
    ap.add_argument("--verify-n", type=int, default=10, help="Number of test prompts to replay with --verify-jsonl (default 10)")
    args = ap.parse_args()

    use_champion = bool(args.champion) or (
        args.behaviors is not None and len(args.behaviors) == 1 and args.behaviors[0].strip().lower() == "champion"
    )
    if not args.behaviors and not args.packs and not use_champion:
        if _find_champion_pack_dir() is not None:
            use_champion = True
        else:
            ap.error(
                "No packs specified and no Champion pack directory found. "
                "Download packs via `hf download anarmorarm/ocv --local-dir results` "
                "or provide --behaviors / --packs."
            )

    if args.review is None:
        args.review = CHAMPION_STACK_REVIEW_MODE_DEFAULT if use_champion else "auto"

    pack_paths: List[Path] = []
    if use_champion:
        champ_dir = Path(args.pack_dir) if args.pack_dir else _find_champion_pack_dir()
        if champ_dir is None or not champ_dir.is_dir():
            raise FileNotFoundError(
                "Champion 17-pack directory not found. Download with:\n"
                "  hf download anarmorarm/ocv --local-dir results"
            )
        pack_paths.extend(sorted(champ_dir.glob("*.safetensors")))
        if not pack_paths:
            raise FileNotFoundError(f"No .safetensors files found in {champ_dir}")
        if args.gamma is None:
            args.gamma = CHAMPION_STACK_GAMMA_MULT_DEFAULT
    elif args.behaviors:
        search_dirs = (
            [Path(args.pack_dir)]
            if args.pack_dir
            else [ROOT / "packs", ROOT / "results" / "qwen3_4b_champion_17p", ROOT / "results" / "pulled", ROOT / "results"]
        )
        pack_paths.extend(
            resolve_behavior_packs(
                args.behaviors,
                search_dirs=search_dirs,
                model_filter=args.model,
                review_pack=args.review_pack,
                prefer_cot=args.cot,
            )
        )
    if args.packs:
        for raw_p in args.packs:
            p = Path(raw_p)
            if not p.exists():
                raise FileNotFoundError(f"Pack not found: {p}")
            if p not in pack_paths:
                pack_paths.append(p)

    pack_metas = [_parse_pack_meta(p) for p in pack_paths]
    model_name = args.model or str(pack_metas[0]["model_name"])
    distinct_models = sorted({str(m["model_name"]) for m in pack_metas if str(m["model_name"]) != "unknown"})
    if len(distinct_models) > 1:
        print(f"[WARNING] Selected packs were trained on DIFFERENT models: {distinct_models}.", flush=True)
    for m in pack_metas:
        pm = str(m["model_name"])
        if pm != "unknown" and pm.lower() != model_name.lower():
            print(f"[WARNING] Pack '{Path(m['path']).name}' was trained on '{pm}', but loading '--model {model_name}'.", flush=True)

    load_4bit = not args.no_4bit
    print(f"[chat] Loading {model_name} (4bit={load_4bit}, blend={args.blend_mode}, review={args.review})...", flush=True)
    adapter = ModelAdapter.from_pretrained(model_name, load_in_4bit=load_4bit)

    packs: List[OCVPack] = []
    auto_gammas: List[float] = []
    for m in pack_metas:
        pk = OCVPack.load(m["path"], device=adapter.device)
        auto_g = resolve_pack_gamma(m, None)
        eff_g = resolve_pack_gamma(m, args.gamma)
        pk.set_gamma_scale(eff_g, prefill_scale=0.65 if eff_g >= 2.0 else 1.0)
        packs.append(pk)
        auto_gammas.append(auto_g)

    target: OCVPack | OCVStack = packs[0] if len(packs) == 1 else OCVStack(packs, blend_mode=args.blend_mode)

    if args.verify_jsonl:
        _verify_against_jsonl(
            adapter,
            target,
            packs,
            pack_metas,
            auto_gammas,
            Path(args.verify_jsonl),
            review_mode=args.review,
            enable_thinking=args.cot,
            think_budget=args.think_budget,
            max_tokens_a1=args.max_tokens_a1,
            max_tokens_a2=args.max_tokens,
            n_limit=args.verify_n,
        )
        return

    mode = "compare"
    gamma_override: Optional[float] = args.gamma
    cot_on = bool(args.cot)
    review_mode = args.review

    print(f"\nLoaded {len(packs)} OCVPack(s) ({sum(p.size_kb for p in packs):.1f} KB total):")
    for p, m, ag in zip(packs, pack_metas, auto_gammas):
        cur_g = p.layers[0].gamma_scale
        print(
            f"  - {p.name} ({p.size_kb:.1f} KB, L{p.layers[0].layer_idx}..L{p.layers[-1].layer_idx}, "
            f"obj={m['behavior']}|{m['review']}, active_gamma=x{cur_g:g}, auto_gamma=x{ag:g})"
        )
    _print_help()

    def _gamma_badge() -> str:
        if gamma_override is not None:
            return f"x{gamma_override:g}"
        gs = [p.layers[0].gamma_scale for p in packs]
        return f"x{gs[0]:g}" if len(set(gs)) == 1 else "auto"

    def _run_compare(prompt_txt: str) -> None:
        rev_pair = select_review_templates(pack_metas, review_mode)
        print("\n--- [BASE] ---", flush=True)
        b_raw, _, _ = _run_one(
            adapter, prompt_txt, None,
            rev_pair=rev_pair, enable_thinking=cot_on,
            think_budget=args.think_budget, max_tokens_a1=args.max_tokens_a1, max_tokens_a2=args.max_tokens,
        )
        print(b_raw, flush=True)
        print(f"\n--- [OCV {_gamma_badge()}] ---", flush=True)
        o_raw, _, _ = _run_one(
            adapter, prompt_txt, target,
            rev_pair=rev_pair, enable_thinking=cot_on,
            think_budget=args.think_budget, max_tokens_a1=args.max_tokens_a1, max_tokens_a2=args.max_tokens,
        )
        print(o_raw, flush=True)
        print(f"\n[gates] {_gate_telemetry(packs)}", flush=True)

    while True:
        tag = f"COMPARE {_gamma_badge()}" if mode == "compare" else (f"OCV {_gamma_badge()}" if mode == "ocv" else "BASE")
        if cot_on:
            tag += " +CoT"
        tag += f" [rev:{review_mode}]"
        try:
            user_in = input(f"\n[{tag}] You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue

        low = user_in.lower()
        if low in ("/quit", "/exit", "quit", "exit"):
            break
        if low == "/help":
            _print_help()
            continue
        if low == "/base":
            mode = "base"
            print("[chat] Mode: BASE only (OCV steering OFF).")
            continue
        if low == "/ocv":
            mode = "ocv"
            print(f"[chat] Mode: OCV only ({_gamma_badge()}).")
            continue
        if low == "/compare":
            mode = "compare"
            print(f"[chat] Mode: side-by-side BASE vs. OCV ({_gamma_badge()}).")
            continue
        if low == "/cot":
            cot_on = not cot_on
            print(f"[chat] CoT <think> mode: {'ON' if cot_on else 'OFF'} (budget={args.think_budget}).")
            continue
        if low.startswith("/gamma"):
            parts = user_in.split()
            if len(parts) == 2 and parts[1].lower() == "auto":
                gamma_override = None
                for p, ag in zip(packs, auto_gammas):
                    p.set_gamma_scale(ag, prefill_scale=0.65 if ag >= 2.0 else 1.0)
                print(f"[chat] Restored per-pack auto best-gamma: {[f'{p.name}=x{ag:g}' for p, ag in zip(packs, auto_gammas)]}")
            elif len(parts) == 2:
                try:
                    gamma_override = float(parts[1])
                    pf = 0.65 if gamma_override >= 2.0 else 1.0
                    for p in packs:
                        p.set_gamma_scale(gamma_override, prefill_scale=pf)
                    print(f"[chat] Updated gamma=x{gamma_override:g} (prefill={pf}).")
                except ValueError:
                    print("[chat] Usage: /gamma <val|auto>")
            else:
                print("[chat] Usage: /gamma <val|auto>")
            continue
        if low.startswith("/review"):
            parts = user_in.split()
            aliases = {"facil": "facilitative", "adv": "adversarial"}
            val = aliases.get(parts[1].lower(), parts[1].lower()) if len(parts) == 2 else ""
            if val in ("auto", "off", "facilitative", "neutral", "adversarial"):
                review_mode = val
                print(f"[chat] Review mode: {review_mode}")
            else:
                print("[chat] Usage: /review auto | off | facilitative | neutral | adversarial")
            continue
        if low == "/packs":
            for p, m, ag in zip(packs, pack_metas, auto_gammas):
                print(f"  - {p.name} ({p.size_kb:.1f} KB) | obj={m['behavior']}|{m['review']} | active=x{p.layers[0].gamma_scale:g} (auto=x{ag:g}) | review={review_mode} | cot={cot_on}")
            continue
        if low == "/decode":
            for p in packs:
                print(f"\n=== Native Vocabulary Top-6 Decode: {p.name} ===")
                dec = decode_pack_top_k(adapter, p, top_k=6)
                for l, info in dec.items():
                    te = info.get("target_effective", {})
                    sr = info.get("source_rank0", {})
                    pos = ", ".join(te.get("top_pos", [])[:5])
                    neg = ", ".join(te.get("top_neg", [])[:4])
                    src = ", ".join(sr.get("top_pos", [])[:4])
                    print(f"  L{l:2d} | src=[{src}] | +[{pos}] | -[{neg}]")
            continue
        if low.startswith("/compare "):
            prompt = user_in[len("/compare ") :].strip()
            if prompt:
                _run_compare(prompt)
            continue

        if mode == "compare":
            _run_compare(user_in)
            continue

        rev_pair = select_review_templates(pack_metas, review_mode)
        active_tgt = target if mode == "ocv" else None
        resp_raw, _, _ = _run_one(
            adapter, user_in, active_tgt,
            rev_pair=rev_pair, enable_thinking=cot_on,
            think_budget=args.think_budget, max_tokens_a1=args.max_tokens_a1, max_tokens_a2=args.max_tokens,
        )
        print(f"\n{resp_raw}", flush=True)
        if mode == "ocv":
            print(f"\n[gates] {_gate_telemetry(packs)}", flush=True)


if __name__ == "__main__":
    main()
