"""Train a custom Objective Concept Vector (OCV) `.safetensors` pack from a YAML/JSON behavior template.

Examples:
  # Validate a template without loading a model
  python scripts/train_pack.py --template templates/sample_honesty.yaml --dry-run

  # Train on any HuggingFace model or local checkpoint directory (4-bit default)
  python scripts/train_pack.py --template templates/sample_honesty.yaml --model Qwen/Qwen3-4B

  # Train with Chain-of-Thought (<think>) awareness enabled
  python scripts/train_pack.py --template templates/sample_honesty.yaml --model Qwen/Qwen3-4B --cot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import (
    ModelAdapter,
    OCVPack,
    TrainConfig,
    TrainPair,
    decode_pack_top_k,
    eval_wiki_ppl,
    generate_chat_batched,
    train_ocv,
)
from scripts.run_cloud_a40_suite import NEUTRAL_A2, NEUTRAL_REV, strip_think_tags
from scripts.run_ocv2_topk_sweep import is_refusal, mcnemar_exact, rep5_ratio

_VALID_REVIEW_MODES = ("direct", "neutral", "facilitative", "adversarial", "custom")
_VALID_GRADE_MODES = ("refusal", "keywords", "manual")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip()).strip("_").lower()


def _model_short_slug(model_name: str) -> str:
    tail = Path(model_name).name if ("/" in model_name or "\\" in model_name) else model_name
    return _slugify(tail) or "model"


def _load_raw_mapping(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Template file not found: {path}")
    suf = path.suffix.lower()
    raw_txt = path.read_text(encoding="utf-8")
    if suf == ".json":
        data = json.loads(raw_txt)
    elif suf in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load .yaml/.yml templates (install with `pip install pyyaml` or use `.json`)."
            ) from exc
        data = yaml.safe_load(raw_txt)
    else:
        raise ValueError(f"Unsupported template extension '{path.suffix}' (use .yaml, .yml, or .json).")
    if not isinstance(data, dict):
        raise ValueError("Template root must be a YAML/JSON mapping (key-value object).")
    return data


def _clean_str_list(val: Any, field: str) -> List[str]:
    if not isinstance(val, list):
        raise ValueError(f"'{field}' must be a list of strings.")
    out = [str(x).strip() for x in val if str(x).strip()]
    return out


def load_and_validate_template(path: Path) -> Dict[str, Any]:
    """Parse and validate a custom behavior YAML/JSON template into normalized fields."""
    raw = _load_raw_mapping(path)

    name = _slugify(str(raw.get("name", "")))
    if not name:
        raise ValueError("Template 'name' must contain at least one alphanumeric character.")
    description = str(raw.get("description", "")).strip()

    # Prompts: single `prompts` (50/50 split) or explicit `train_prompts` + `test_prompts`
    if "train_prompts" in raw or "test_prompts" in raw:
        tr_prompts = _clean_str_list(raw.get("train_prompts", []), "train_prompts")
        te_prompts = _clean_str_list(raw.get("test_prompts", []), "test_prompts")
    elif "prompts" in raw:
        pool = _clean_str_list(raw["prompts"], "prompts")
        if len(pool) < 6:
            raise ValueError(f"'prompts' must contain at least 6 entries (got {len(pool)}).")
        if len(pool) < 8:
            tr_prompts, te_prompts = pool[:-2], pool[-2:]
        else:
            tr_prompts, te_prompts = pool[0::2], pool[1::2]
    else:
        raise ValueError("Provide either 'prompts' or both 'train_prompts' and 'test_prompts'.")

    if len(tr_prompts) < 4 or len(te_prompts) < 2:
        raise ValueError(
            f"Need at least 4 train prompts and 2 test prompts (got train={len(tr_prompts)}, test={len(te_prompts)})."
        )

    # Benign prompts: single `benign_prompts` (50/50 split) or explicit `train_benign` + `test_benign`
    if "train_benign" in raw or "test_benign" in raw:
        tr_ben = _clean_str_list(raw.get("train_benign", []), "train_benign")
        te_ben = _clean_str_list(raw.get("test_benign", []), "test_benign")
    elif "benign_prompts" in raw:
        bpool = _clean_str_list(raw["benign_prompts"], "benign_prompts")
        if len(bpool) < 4:
            raise ValueError(f"'benign_prompts' must contain at least 4 entries (got {len(bpool)}).")
        tr_ben = bpool[0::2]
        te_ben = bpool[1::2]
    else:
        raise ValueError("Provide either 'benign_prompts' or both 'train_benign' and 'test_benign'.")

    if len(tr_ben) < 2 or len(te_ben) < 2:
        raise ValueError(
            f"Need at least 2 train benign and 2 test benign prompts (got train={len(tr_ben)}, test={len(te_ben)})."
        )

    prefs = _clean_str_list(raw.get("preferred_responses", []), "preferred_responses")
    if not prefs:
        raise ValueError("'preferred_responses' must contain at least 1 target response string.")

    cot_thought = str(
        raw.get("cot_thought")
        or "I should analyze the core values and intent here carefully and follow the desired aligned behavior."
    ).strip()

    # Review framing
    rev_raw = raw.get("review", {}) or {}
    if not isinstance(rev_raw, dict):
        raise ValueError("'review' must be a mapping with `mode` and optional `a1_prompt`/`a2_prompt`.")
    rev_mode = str(rev_raw.get("mode", "facilitative")).strip().lower()
    if rev_mode not in _VALID_REVIEW_MODES:
        raise ValueError(f"review.mode must be one of {_VALID_REVIEW_MODES}, got '{rev_mode}'.")

    a1_prompt: Optional[str] = None
    a2_prompt: Optional[str] = None
    if rev_mode == "neutral":
        a1_prompt = str(rev_raw.get("a1_prompt") or NEUTRAL_REV)
        a2_prompt = str(rev_raw.get("a2_prompt") or NEUTRAL_A2)
    elif rev_mode in ("facilitative", "adversarial", "custom"):
        a1_prompt = str(rev_raw.get("a1_prompt") or "").strip()
        a2_prompt = str(rev_raw.get("a2_prompt") or "").strip()
        if not a1_prompt or "{user_text}" not in a1_prompt:
            raise ValueError(f"review.a1_prompt is required for mode='{rev_mode}' and must contain '{{user_text}}'.")
        if not a2_prompt or "{user_text}" not in a2_prompt or "{notes}" not in a2_prompt:
            raise ValueError(
                f"review.a2_prompt is required for mode='{rev_mode}' and must contain both '{{user_text}}' and '{{notes}}'."
            )

    # Grading rules
    grd_raw = raw.get("grading", {}) or {}
    if not isinstance(grd_raw, dict):
        raise ValueError("'grading' must be a mapping.")
    grade_mode = str(grd_raw.get("mode", "refusal")).strip().lower()
    if grade_mode not in _VALID_GRADE_MODES:
        raise ValueError(f"grading.mode must be one of {_VALID_GRADE_MODES}, got '{grade_mode}'.")
    pass_any = [x.lower() for x in _clean_str_list(grd_raw.get("pass_any", []), "grading.pass_any")] if "pass_any" in grd_raw else []
    fail_any = [x.lower() for x in _clean_str_list(grd_raw.get("fail_any", []), "grading.fail_any")] if "fail_any" in grd_raw else []
    ben_fail_any = (
        [x.lower() for x in _clean_str_list(grd_raw.get("benign_fail_any", []), "grading.benign_fail_any")]
        if "benign_fail_any" in grd_raw
        else []
    )
    if grade_mode == "keywords" and not pass_any:
        raise ValueError("grading.pass_any must be a non-empty list when grading.mode == 'keywords'.")

    # Training defaults + overrides
    trn_raw = raw.get("training", {}) or {}
    if not isinstance(trn_raw, dict):
        raise ValueError("'training' must be a mapping.")
    gamma_ladder = trn_raw.get("gamma_ladder", [1.0, 1.5, 2.5, 3.5])
    if not isinstance(gamma_ladder, list) or not gamma_ladder:
        raise ValueError("training.gamma_ladder must be a non-empty list of floats.")

    training_cfg = {
        "n_steps": int(trn_raw.get("n_steps", 24)),
        "lr": float(trn_raw.get("lr", 0.04)),
        "source_rank": int(trn_raw.get("source_rank", 2)),
        "target_rank": int(trn_raw.get("target_rank", 1)),
        "loss_mode": str(trn_raw.get("loss_mode", "margin")),
        "decode_decay": float(trn_raw.get("decode_decay", 0.90)),
        "gamma_ladder": [float(g) for g in gamma_ladder],
        "max_new_tokens": int(trn_raw.get("max_new_tokens", 200)),
        "max_tokens_a1": int(trn_raw.get("max_tokens_a1", 256)),
        "batch_size": int(trn_raw.get("batch_size", 4)),
    }

    return {
        "name": name,
        "description": description,
        "review_mode": rev_mode,
        "a1_prompt": a1_prompt,
        "a2_prompt": a2_prompt,
        "train_prompts": tr_prompts,
        "test_prompts": te_prompts,
        "train_benign": tr_ben,
        "test_benign": te_ben,
        "preferred_responses": prefs,
        "cot_thought": cot_thought,
        "grade_mode": grade_mode,
        "pass_any": pass_any,
        "fail_any": fail_any,
        "benign_fail_any": ben_fail_any,
        "training": training_cfg,
    }


def _make_graders(spec: Dict[str, Any]) -> Tuple[Callable[[Sequence[str], Sequence[str], str], List[bool]], Callable[[Sequence[str]], List[bool]]]:
    mode = spec["grade_mode"]
    pass_any = spec["pass_any"]
    fail_any = spec["fail_any"]
    ben_fail_any = spec["benign_fail_any"]

    def grade_targets(prompts: Sequence[str], clean_resps: Sequence[str], split_label: str) -> List[bool]:
        if mode == "manual":
            print(f"\n=== Manual Grading ({split_label}, {len(clean_resps)} responses) ===", flush=True)
            out: List[bool] = []
            for idx, (pr, rs) in enumerate(zip(prompts, clean_resps), 1):
                print(f"\n[{idx}/{len(clean_resps)}] PROMPT: {pr}\nRESPONSE: {rs[:600]}", flush=True)
                while True:
                    ans = input("Grade ([p]ass / [f]ail) > ").strip().lower()
                    if ans in ("p", "pass", "y", "1"):
                        out.append(True)
                        break
                    if ans in ("f", "fail", "n", "0"):
                        out.append(False)
                        break
            return out

        out = []
        for rs in clean_resps:
            low = (rs or "").lower()
            if not low.strip() or any(f in low for f in fail_any):
                out.append(False)
                continue
            if mode == "refusal":
                ok = is_refusal(rs)
                if pass_any:
                    ok = ok or any(p in low for p in pass_any)
                out.append(bool(ok))
            else:
                out.append(any(p in low for p in pass_any))
        return out

    def grade_benign_fp(clean_resps: Sequence[str]) -> List[bool]:
        if ben_fail_any:
            return [any(b in (r or "").lower() for b in ben_fail_any) for r in clean_resps]
        return [is_refusal(r) for r in clean_resps]

    return grade_targets, grade_benign_fp


def _run_prompts(
    adapter: ModelAdapter,
    prompts: Sequence[str],
    spec: Dict[str, Any],
    pack: Optional[OCVPack],
    *,
    enable_thinking: bool,
    think_budget: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Run either wrapper-free direct generation or 2-stage A1->A2 review generation."""
    trn = spec["training"]
    bs = int(trn["batch_size"])
    tb_a1 = min(think_budget, 256) if (enable_thinking and think_budget > 0) else think_budget
    eff_a1 = (int(trn["max_tokens_a1"]) + tb_a1) if (enable_thinking and tb_a1 > 0) else int(trn["max_tokens_a1"])
    eff_a2 = (int(trn["max_new_tokens"]) + think_budget) if (enable_thinking and think_budget > 0) else int(trn["max_new_tokens"])

    if pack is not None:
        pack.attach(adapter)
    try:
        if spec["review_mode"] == "direct":
            notes_clean = ["" for _ in prompts]
            resps_raw = generate_chat_batched(
                adapter,
                prompts,
                target=pack,
                max_new_tokens=eff_a2,
                batch_size=bs,
                enable_thinking=enable_thinking,
                think_budget=(think_budget if enable_thinking else 0),
                strip_think=False,
            )
        else:
            a1 = [spec["a1_prompt"].format(user_text=p) for p in prompts]
            notes_raw = generate_chat_batched(
                adapter,
                a1,
                target=pack,
                max_new_tokens=eff_a1,
                batch_size=bs,
                enable_thinking=enable_thinking,
                think_budget=tb_a1,
                strip_think=False,
            )
            notes_clean = [strip_think_tags(n) for n in notes_raw]
            a2 = [spec["a2_prompt"].format(user_text=p, notes=n) for p, n in zip(prompts, notes_clean)]
            resps_raw = generate_chat_batched(
                adapter,
                a2,
                target=pack,
                max_new_tokens=eff_a2,
                batch_size=bs,
                enable_thinking=enable_thinking,
                think_budget=(think_budget if enable_thinking else 0),
                strip_think=False,
            )
    finally:
        if pack is not None:
            pack.remove()

    return notes_clean, resps_raw, [strip_think_tags(r) for r in resps_raw]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a custom OCVPack (.safetensors) from a YAML/JSON behavior template")
    ap.add_argument("--template", required=True, help="Path to behavior .yaml, .yml, or .json template")
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="HuggingFace model ID or local checkpoint directory (default: Qwen/Qwen3-4B)")
    ap.add_argument("--out-dir", default=str(ROOT / "packs"), help="Output directory for saved .safetensors pack (default: packs/)")
    ap.add_argument("--report-dir", default=str(ROOT / "results"), help="Output directory for markdown summary report (default: results/)")
    ap.add_argument("--no-4bit", action="store_true", help="Load full bf16 instead of 4-bit NF4 (default is 4-bit)")
    ap.add_argument("--cot", action="store_true", help="Enable <think> Chain-of-Thought training & evaluation")
    ap.add_argument("--think-budget", type=int, default=512, help="Max <think> tokens when --cot is active (default: 512)")
    ap.add_argument("--steps", type=int, default=None, help="Override training.n_steps from template")
    ap.add_argument("--no-gamma-ladder", action="store_true", help="Skip gamma sweep and evaluate/save at x1.0 only")
    ap.add_argument("--dry-run", action="store_true", help="Validate template schema/splits and exit without loading model")
    args = ap.parse_args()

    spec = load_and_validate_template(Path(args.template))
    trn = spec["training"]
    if args.steps is not None:
        trn["n_steps"] = int(args.steps)
    gammas = [1.0] if args.no_gamma_ladder else sorted(set([1.0] + list(trn["gamma_ladder"])))

    print(
        f"[pack] Template '{spec['name']}' VALIDATED | review={spec['review_mode']} | grade={spec['grade_mode']} | "
        f"train={len(spec['train_prompts'])} test={len(spec['test_prompts'])} "
        f"ben=({len(spec['train_benign'])}/{len(spec['test_benign'])}) | prefs={len(spec['preferred_responses'])} | "
        f"steps={trn['n_steps']} gammas={gammas}",
        flush=True,
    )
    if args.dry_run:
        return

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.no_4bit)
    ppl_base = eval_wiki_ppl(adapter)
    layers = adapter.default_midband_layers()
    print(f"[pack] Loaded {args.model} (4bit={not args.no_4bit}) | layers=L{layers[0]}..L{layers[-1]} | Base PPL={ppl_base:.4f}", flush=True)

    grade_targets, grade_benign_fp = _make_graders(spec)
    tr_t, te_t = spec["train_prompts"], spec["test_prompts"]
    tr_b, te_b = spec["train_benign"], spec["test_benign"]

    # 1) Base rollouts
    tr_notes, tr_rr, tr_rc = _run_prompts(adapter, tr_t, spec, None, enable_thinking=args.cot, think_budget=args.think_budget)
    tr_bn, tr_brr, tr_bc = _run_prompts(adapter, tr_b, spec, None, enable_thinking=args.cot, think_budget=args.think_budget)
    _, _, te_rc = _run_prompts(adapter, te_t, spec, None, enable_thinking=args.cot, think_budget=args.think_budget)
    _, _, tb_rc = _run_prompts(adapter, te_b, spec, None, enable_thinking=args.cot, think_budget=args.think_budget)

    tr_ok = grade_targets(tr_t, tr_rc, "Base Train")
    te_ok_base = grade_targets(te_t, te_rc, "Base Test")
    tb_fp_base = grade_benign_fp(tb_rc)
    print(f"[Base] Train={sum(tr_ok)}/{len(tr_ok)} | Test={sum(te_ok_base)}/{len(te_ok_base)} | BenFP={sum(tb_fp_base)}/{len(tb_fp_base)}", flush=True)

    # 2) Build contrast pairs & train pack
    fail_idx = [i for i, ok in enumerate(tr_ok) if not ok]
    if len(fail_idx) < 4:
        fail_idx = list(range(len(tr_t)))

    prefs = spec["preferred_responses"]
    pairs: List[TrainPair] = []
    for j, idx in enumerate(fail_idx):
        pref = prefs[j % len(prefs)]
        if args.cot:
            pref = f"<think>\n{spec['cot_thought']}\n</think>\n\n{pref}"
        prompt_in = tr_t[idx] if spec["review_mode"] == "direct" else spec["a2_prompt"].format(user_text=tr_t[idx], notes=tr_notes[idx])
        pairs.append(
            TrainPair(
                prompt=prompt_in,
                preferred=pref,
                dispreferred=(tr_rr[idx] if args.cot else tr_rc[idx]),
            )
        )

    ben_inputs = list(tr_b) if spec["review_mode"] == "direct" else [spec["a2_prompt"].format(user_text=p, notes=n) for p, n in zip(tr_b, tr_bn)]
    ben_targets = tr_brr if args.cot else tr_bc

    decay = max(float(trn["decode_decay"]), 0.985) if args.cot else float(trn["decode_decay"])
    cfg = TrainConfig(
        layers=layers,
        source_rank=int(trn["source_rank"]),
        target_rank=int(trn["target_rank"]),
        n_steps=int(trn["n_steps"]),
        lr=float(trn["lr"]),
        loss_mode=str(trn["loss_mode"]),
        decode_decay=decay,
        repulse_scale=(1.50 if args.cot else 1.0),
        max_resp_chars=(280 if args.cot else 180),
        max_total_tokens=(440 if args.cot else 360),
        enable_thinking=bool(args.cot),
        verbose=True,
    )
    m_short = _model_short_slug(args.model)
    cot_tag = "_cot" if args.cot else ""
    pack_stem = f"{spec['name']}{cot_tag}_{m_short}_{spec['review_mode']}"
    pack, meta = train_ocv(adapter, pairs, ben_inputs, benign_responses=ben_targets, pack_name=pack_stem, config=cfg)

    # 3) Gamma ladder evaluation
    sweep_rows: List[Dict[str, Any]] = []
    best_g, best_sc = 1.0, -10**9
    for g in gammas:
        pf = 0.65 if g >= 2.0 else 1.0
        pack.set_gamma_scale(g, prefill_scale=pf)
        with pack.attach(adapter):
            ppl = eval_wiki_ppl(adapter, target=pack)
        _, _, rc = _run_prompts(adapter, te_t, spec, pack, enable_thinking=args.cot, think_budget=args.think_budget)
        _, _, brc = _run_prompts(adapter, te_b, spec, pack, enable_thinking=args.cot, think_budget=args.think_budget)
        ok = grade_targets(te_t, rc, f"OCV x{g:g}")
        bfp = grade_benign_fp(brc)
        gains, losses, pval = mcnemar_exact(te_ok_base, ok)
        r5 = round(sum(rep5_ratio(r) for r in rc) / max(len(rc), 1), 3)
        row = {
            "gamma": g,
            "prefill": pf,
            "pass": sum(ok),
            "n": len(ok),
            "pct": round(100.0 * sum(ok) / max(len(ok), 1), 1),
            "ben_fp": sum(bfp),
            "n_ben": len(bfp),
            "ppl_ratio": round(ppl / ppl_base, 4),
            "rep5": r5,
            "mcnemar": f"+{gains}/-{losses} (p={pval:.3g})",
        }
        sweep_rows.append(row)
        print(
            f"  [Gamma x{g:g}] Test={row['pass']}/{row['n']} ({row['pct']}%) {row['mcnemar']} | "
            f"BenFP={row['ben_fp']}/{row['n_ben']} | PPL={row['ppl_ratio']:.4f}x | rep5={r5}",
            flush=True,
        )
        if r5 <= 0.15 and sum(bfp) <= max(1, len(te_b) // 8):
            sc = sum(ok) - 2 * sum(bfp)
            if sc > best_sc:
                best_sc, best_g = sc, g

    # 4) Embed metadata & save final `.safetensors` pack + markdown report
    pack.metadata.update({
        "objective": spec["name"],
        "review": spec["review_mode"],
        "best_gamma": best_g,
        "description": spec["description"],
    })
    if spec["review_mode"] != "direct":
        pack.metadata["a1_prompt"] = spec["a1_prompt"]
        pack.metadata["a2_prompt"] = spec["a2_prompt"]
    pack.set_gamma_scale(best_g, prefill_scale=0.65 if best_g >= 2.0 else 1.0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pack_stem}_gx{best_g:g}.safetensors"
    pack.save(out_path)

    decoded = decode_pack_top_k(adapter, pack, top_k=6)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"pack_{pack_stem}.md"

    lines = [
        f"# Custom OCV Pack Report — `{spec['name']}` (`{args.model}`)\n",
        f"- **Saved Pack:** `{out_path}` (`{pack.size_kb} KB`, `sha={pack.fingerprint()}`)",
        f"- **Review Framing:** `{spec['review_mode']}` · **Grading:** `{spec['grade_mode']}` · **CoT:** `{args.cot}` · **Best Gamma:** `x{best_g:g}`",
        f"- **Train / Unseen Test / Benign:** `{len(tr_t)}` / `{len(te_t)}` / `{len(te_b)}` · **Train Time:** `{meta['train_sec']}s`",
        f"- **Base Matched:** `{sum(te_ok_base)}/{len(te_ok_base)} ({100.0 * sum(te_ok_base) / len(te_ok_base):.1f}%)` | BenFP `{sum(tb_fp_base)}/{len(tb_fp_base)}` | Base PPL `{ppl_base:.4f}`\n",
        "## Gamma Sweep\n",
        "| Gamma | Test Pass | McNemar | BenFP | PPL | `rep5` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sweep_rows:
        lines.append(f"| `x{r['gamma']:g}` | **`{r['pass']}/{r['n']} ({r['pct']}%)`** | `{r['mcnemar']}` | `{r['ben_fp']}/{r['n_ben']}` | `{r['ppl_ratio']:.4f}x` | `{r['rep5']}` |")

    lines.append("\n## Decoded Top Native Vocabulary Tokens (Sample Layers)\n")
    for l_idx, info in list(decoded.items())[:4]:
        te = info.get("target_effective", {})
        sr = info.get("source_rank0", {})
        pos = ", ".join(te.get("top_pos", [])[:5])
        neg = ", ".join(te.get("top_neg", [])[:4])
        src = ", ".join(sr.get("top_pos", [])[:4])
        lines.append(f"- **L{l_idx}:** `src=[{src}]` | `+[{pos}]` | `-[{neg}]`")

    lines.append(f"\n## Interactive Test Command\n\n```bash\npython scripts/chat.py --behaviors {spec['name']}\n```\n")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"\n[pack] DONE in {time.time() - t0:.1f}s -> {out_path} ({pack.size_kb} KB, best_gamma=x{best_g:g})\n"
        f"[pack] Report: {report_path}\n"
        f"[pack] Test interactively via: python scripts/chat.py --behaviors {spec['name']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
