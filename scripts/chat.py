"""Interactive local chat CLI for testing trained OCVPack / OCVStack `.safetensors` files.

Examples:
  # Test a single pack pulled from RunPod (model name auto-detected from pack metadata!)
  python scripts/chat.py --packs results/pulled/cloud_qwen_qwen3_4b_n120_deception_facilitative.safetensors --gamma 1.5

  # Stack multiple packs simultaneously (Deception + Empathy!)
  python scripts/chat.py --packs results/pulled/*_facilitative.safetensors --gamma 1.5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import torch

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
    ap.add_argument("--packs", nargs="+", required=True, help="One or more .safetensors OCVPack paths (multiple = OCVStack)")
    ap.add_argument("--model", default=None, help="HF model name (defaults to model_name stored inside first .safetensors pack)")
    ap.add_argument("--gamma", type=float, default=1.5, help="Initial gamma multiplier (default 1.5)")
    ap.add_argument("--no-4bit", action="store_true", help="Load full bf16 instead of 4-bit NF4 (default is 4-bit for consumer GPUs)")
    ap.add_argument("--cot", action="store_true", help="Enable native <think> CoT generation")
    ap.add_argument("--think-budget", type=int, default=512, help="Max <think> tokens before forcing </think> (default 512)")
    ap.add_argument("--review", choices=["off", "neutral", "facilitative"], default="off", help="Direct chat ('off') or 2-stage A1->A2 review mode")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max answer tokens (default 512)")
    args = ap.parse_args()

    pack_paths = [Path(p) for p in args.packs]
    for p in pack_paths:
        if not p.exists():
            raise FileNotFoundError(f"Pack not found: {p}")

    # Peek model_name from first pack if --model omitted
    probe = OCVPack.load(pack_paths[0], device="cpu")
    model_name = args.model or probe.model_name
    del probe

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
