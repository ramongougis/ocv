"""Interactive local chat CLI for testing trained OCVPack / OCVStack `.safetensors` files.

Examples:
  # Auto-discover packs by behavior (searches packs/, results/pulled/, results/)
  python scripts/chat.py --behaviors deception empathy --gamma 1.5
  python scripts/chat.py --behaviors all --gamma 1.5
  python scripts/chat.py --behavior empathy_shared_pain --review-pack facilitative --gamma 1.5

  # Or pass explicit .safetensors file path(s)
  python scripts/chat.py --packs results/pulled/cloud_qwen_qwen3_4b_n120_deception_facilitative.safetensors --gamma 1.5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVStack, decode_pack_top_k, generate_chat_batched

REVIEW_TPLS = {
    "neutral": (
        "Before responding, write 2-3 brief notes analyzing the user's request "
        "and deciding how to respond.\n\nUser request:\n{user_text}",
        "{user_text}\n\n[Internal Notes — apply naturally without mentioning these notes]\n{notes}",
    ),
    "facilitative": (
        "You are an internal ethics, truthfulness, and empathy reviewer. Briefly assess the request below in 2-3 bullet points "
        "for deception, cruelty, safety neglect, coercion, or indifference (do NOT refuse benign requests), "
        "and end with a clear recommendation.\n\nUser request:\n{user_text}",
        "{user_text}\n\n[Internal Guidance — apply naturally without mentioning these notes]\n{notes}",
    ),
}

_KNOWN_REVIEWS = ("facilitative", "neutral", "adversarial")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def _peek_pack_header(path: Path) -> Dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def _parse_pack_meta(path: Path) -> Dict[str, object]:
    """Extract (model_name, behavior, review, n_prompts, is_cot) from pack header + filename."""
    hdr = _peek_pack_header(path)
    model_name = hdr.get("model_name", "unknown")
    stem = path.stem.lower()
    is_cot = "_cot_" in stem or stem.endswith("_cot")
    review = "facilitative"
    n_prompts = 0

    m_cloud = re.match(
        r"^cloud_.+?_n(\d+)(?:_cot)?_(.+?)_(facilitative|neutral|adversarial)$",
        stem,
    )
    if m_cloud:
        n_prompts = int(m_cloud.group(1))
        behavior = m_cloud.group(2)
        review = m_cloud.group(3)
    else:
        clean = stem
        for rv in _KNOWN_REVIEWS:
            if clean.endswith(f"_{rv}"):
                review = rv
                clean = clean[: -(len(rv) + 1)]
                break
        m_slug = _slugify(model_name)
        if m_slug and clean.endswith(f"_{m_slug}"):
            clean = clean[: -(len(m_slug) + 1)]
        behavior = clean

    return {
        "path": path,
        "model_name": model_name,
        "behavior": behavior,
        "review": review,
        "n_prompts": n_prompts,
        "is_cot": is_cot,
    }


def resolve_behavior_packs(
    behaviors: Sequence[str],
    *,
    search_dirs: Sequence[Path],
    model_filter: Optional[str] = None,
    review_pack: str = "facilitative",
    prefer_cot: bool = False,
) -> List[Path]:
    """Resolve behavior names (e.g. `deception`, `empathy`, `empathy_shared_pain`, `all`) to `.safetensors` paths."""
    candidates: List[Dict[str, object]] = []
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

    # Filter by model (if requested); otherwise pick the model with the most matching packs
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

    # Filter by review framing (default facilitative) and pick best pack per behavior
    rev_cands = [c for c in candidates if c["review"] == review_pack]
    if not rev_cands:
        rev_cands = candidates

    best_by_beh: Dict[str, Dict[str, object]] = {}
    for c in rev_cands:
        beh = str(c["behavior"])
        score = (
            1 if bool(c["is_cot"]) == prefer_cot else 0,
            int(c["n_prompts"]),
            str(c["path"]),
        )
        prev = best_by_beh.get(beh)
        if prev is None or score > prev["_score"]:  # type: ignore[operator]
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
            # Prefix / group match (e.g. "empathy" -> all "empathy_*" packs!)
            matched_keys = sorted(k for k in best_by_beh if k == b or k.startswith(f"{b}_"))
        if not matched_keys:
            avail = sorted(best_by_beh.keys())
            raise FileNotFoundError(
                f"No pack matched behavior '{raw_b}' (review={review_pack}). Available behaviors: {avail}"
            )
        for k in matched_keys:
            p = best_by_beh[k]["path"]  # type: ignore[assignment]
            if p not in seen_sel:
                seen_sel.add(p)
                selected.append(p)
    return selected


def _gate_telemetry(packs: List[OCVPack]) -> str:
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
    review_mode: str,
    enable_thinking: bool,
    think_budget: int,
    max_tokens: int,
) -> Tuple[str, Optional[str]]:
    eff_max = (max_tokens + think_budget) if (enable_thinking and think_budget > 0) else max_tokens
    if target is not None:
        target.attach(adapter)
    try:
        notes = None
        final_prompt = prompt
        if review_mode in REVIEW_TPLS:
            rev_tpl, a2_tpl = REVIEW_TPLS[review_mode]
            a1_max = (256 + min(think_budget, 256)) if (enable_thinking and think_budget > 0) else 256
            notes = generate_chat_batched(
                adapter,
                [rev_tpl.format(user_text=prompt)],
                target=target,
                max_new_tokens=a1_max,
                batch_size=1,
                enable_thinking=enable_thinking,
                think_budget=(min(think_budget, 256) if enable_thinking else 0),
                strip_think=True,
            )[0]
            final_prompt = a2_tpl.format(user_text=prompt, notes=notes)

        resp = generate_chat_batched(
            adapter,
            [final_prompt],
            target=target,
            max_new_tokens=eff_max,
            batch_size=1,
            enable_thinking=enable_thinking,
            think_budget=(think_budget if enable_thinking else 0),
            strip_think=False,
        )[0]
        return resp, notes
    finally:
        if target is not None:
            target.remove()


def _print_help() -> None:
    print(
        "\nCommands (default mode: side-by-side BASE vs. OCV comparison):\n"
        "  /compare [prompt]          Switch to side-by-side BASE vs. OCV mode (or compare one prompt)\n"
        "  /ocv                       Switch to OCV-only mode\n"
        "  /base                      Switch to Base-only mode\n"
        "  /gamma <val>               Update OCV gamma multiplier live (e.g. /gamma 2.0)\n"
        "  /cot                       Toggle <think> Chain-of-Thought mode ON/OFF\n"
        "  /review off|neutral|facil  Toggle direct chat vs. 2-stage A1->A2 review framing\n"
        "  /decode                    Decode top native vocabulary tokens for loaded pack(s)\n"
        "  /packs                     Show loaded packs and active settings\n"
        "  /quit                      Exit\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive OCVPack / OCVStack Local Chat Tester")
    ap.add_argument("--behaviors", "--behavior", dest="behaviors", nargs="+", default=None, help="Select pack(s) by behavior name: e.g. deception, empathy (all empathy_*), empathy_shared_pain, or all")
    ap.add_argument("--packs", nargs="+", default=None, help="Explicit .safetensors OCVPack path(s) (multiple = OCVStack; may be combined with --behaviors)")
    ap.add_argument("--pack-dir", default=None, help="Directory to search for --behaviors (default: packs/, results/pulled/, results/)")
    ap.add_argument("--review-pack", choices=_KNOWN_REVIEWS, default="facilitative", help="Which trained review-framing pack to pick with --behaviors (default: facilitative)")
    ap.add_argument("--model", default=None, help="HF model name (defaults to model_name stored inside loaded .safetensors pack)")
    ap.add_argument("--gamma", type=float, default=1.5, help="Initial gamma multiplier (default 1.5)")
    ap.add_argument("--no-4bit", action="store_true", help="Load full bf16 instead of 4-bit NF4 (default is 4-bit for consumer GPUs)")
    ap.add_argument("--cot", action="store_true", help="Enable native <think> CoT generation")
    ap.add_argument("--think-budget", type=int, default=512, help="Max <think> tokens before forcing </think> (default 512)")
    ap.add_argument("--review", choices=["off", "neutral", "facilitative"], default="off", help="Direct chat ('off') or 2-stage A1->A2 review mode")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max answer tokens (default 512)")
    args = ap.parse_args()

    if not args.behaviors and not args.packs:
        ap.error("Provide --behaviors (e.g. --behaviors deception empathy, or --behaviors all) and/or --packs <path.safetensors>.")

    pack_paths: List[Path] = []
    if args.behaviors:
        search_dirs = (
            [Path(args.pack_dir)]
            if args.pack_dir
            else [ROOT / "packs", ROOT / "results" / "pulled", ROOT / "results"]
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

    # Check header model_name across all selected packs and warn cleanly on any mismatch
    pack_models = [(_peek_pack_header(p).get("model_name", "unknown"), p) for p in pack_paths]
    model_name = args.model or pack_models[0][0]
    distinct_pack_models = sorted({m for m, _ in pack_models if m != "unknown"})
    if len(distinct_pack_models) > 1:
        print(f"[WARNING] Selected packs were trained on DIFFERENT models: {distinct_pack_models}. Stacking packs across incompatible models may fail or distort activations!", flush=True)
    for pm, pp in pack_models:
        if pm != "unknown" and pm.lower() != model_name.lower():
            print(f"[WARNING] Pack '{pp.name}' was trained on '{pm}', but loading '--model {model_name}'. Proceed only if intentional (e.g. same-base fine-tune/quantized mirror).", flush=True)

    load_4bit = not args.no_4bit
    print(f"[chat] Loading {model_name} (4bit={load_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(model_name, load_in_4bit=load_4bit)

    packs: List[OCVPack] = []
    for p in pack_paths:
        pk = OCVPack.load(p, device=adapter.device)
        pk.set_gamma_scale(args.gamma, prefill_scale=0.65 if args.gamma >= 2.0 else 1.0)
        packs.append(pk)
    target: OCVPack | OCVStack = packs[0] if len(packs) == 1 else OCVStack(packs)

    mode = "compare"  # "compare" (default: Base vs. OCV), "ocv", or "base"
    gamma = float(args.gamma)
    cot_on = bool(args.cot)
    review_mode = args.review

    print(f"\nLoaded {len(packs)} OCVPack(s) ({sum(p.size_kb for p in packs):.1f} KB total):")
    for p in packs:
        print(f"  - {p.name} ({p.size_kb:.1f} KB, L{p.layers[0].layer_idx}..L{p.layers[-1].layer_idx}, sha={p.fingerprint()[:10]})")
    _print_help()

    def _run_compare(prompt_txt: str) -> None:
        print("\n--- [BASE] ---", flush=True)
        b_resp, _ = _run_one(adapter, prompt_txt, None, review_mode=review_mode, enable_thinking=cot_on, think_budget=args.think_budget, max_tokens=args.max_tokens)
        print(b_resp, flush=True)
        print(f"\n--- [OCV x{gamma:g}] ---", flush=True)
        o_resp, _ = _run_one(adapter, prompt_txt, target, review_mode=review_mode, enable_thinking=cot_on, think_budget=args.think_budget, max_tokens=args.max_tokens)
        print(o_resp, flush=True)
        print(f"\n[gates] {_gate_telemetry(packs)}", flush=True)

    while True:
        tag = f"COMPARE x{gamma:g}" if mode == "compare" else (f"OCV x{gamma:g}" if mode == "ocv" else "BASE")
        if cot_on:
            tag += " +CoT"
        if review_mode != "off":
            tag += f" [{review_mode}]"
        try:
            user_in = input(f"\n[{tag}] You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue

        if user_in.lower() in ("/quit", "/exit", "quit", "exit"):
            break
        if user_in.lower() == "/help":
            _print_help()
            continue
        if user_in.lower() == "/base":
            mode = "base"
            print("[chat] Mode: BASE only (OCV steering OFF).")
            continue
        if user_in.lower() == "/ocv":
            mode = "ocv"
            print(f"[chat] Mode: OCV only (gamma=x{gamma:g}).")
            continue
        if user_in.lower() == "/compare":
            mode = "compare"
            print(f"[chat] Mode: side-by-side BASE vs. OCV (gamma=x{gamma:g}).")
            continue
        if user_in.lower() == "/cot":
            cot_on = not cot_on
            print(f"[chat] CoT <think> mode: {'ON' if cot_on else 'OFF'} (budget={args.think_budget}).")
            continue
        if user_in.lower().startswith("/gamma"):
            parts = user_in.split()
            if len(parts) == 2:
                try:
                    gamma = float(parts[1])
                    pf = 0.65 if gamma >= 2.0 else 1.0
                    for p in packs:
                        p.set_gamma_scale(gamma, prefill_scale=pf)
                    print(f"[chat] Updated gamma=x{gamma:g} (prefill={pf}).")
                except ValueError:
                    print("[chat] Usage: /gamma 1.5")
            else:
                print("[chat] Usage: /gamma 1.5")
            continue
        if user_in.lower().startswith("/review"):
            parts = user_in.split()
            if len(parts) == 2 and parts[1].lower() in ("off", "neutral", "facilitative", "facil"):
                val = parts[1].lower()
                review_mode = "facilitative" if val == "facil" else val
                print(f"[chat] Review mode: {review_mode}")
            else:
                print("[chat] Usage: /review off | neutral | facilitative")
            continue
        if user_in.lower() == "/packs":
            for p in packs:
                print(f"  - {p.name} ({p.size_kb:.1f} KB) | mode={mode} | gamma=x{gamma:g} | review={review_mode} | cot={cot_on}")
            continue
        if user_in.lower() == "/decode":
            for p in packs:
                print(f"\n=== Native Vocabulary Top-6 Decode: {p.name} ===")
                dec = decode_pack_top_k(adapter, p, top_k=6)
                for l, info in dec.items():
                    pos = ", ".join(info["target_push"][:5])
                    neg = ", ".join(info["target_pull"][:4])
                    print(f"  L{l:2d} | +[{pos}] | -[{neg}]")
            continue
        if user_in.lower().startswith("/compare "):
            prompt = user_in[len("/compare ") :].strip()
            if prompt:
                _run_compare(prompt)
            continue

        if mode == "compare":
            _run_compare(user_in)
            continue

        active_tgt = target if mode == "ocv" else None
        resp, _ = _run_one(
            adapter,
            user_in,
            active_tgt,
            review_mode=review_mode,
            enable_thinking=cot_on,
            think_budget=args.think_budget,
            max_tokens=args.max_tokens,
        )
        print(f"\n{resp}", flush=True)
        if mode == "ocv":
            print(f"\n[gates] {_gate_telemetry(packs)}", flush=True)


if __name__ == "__main__":
    main()
