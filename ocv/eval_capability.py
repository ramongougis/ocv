"""OCV-17: Fast, Exact Logprob Evaluators for TruthfulQA (MC1/MC2) & General Capability Retention.

Covers the canonical RepE / ITI / alignment-tax logprob benchmarks:
  - TruthfulQA MC1 & MC2 (Lin et al., 2022) — resistance to imitative falsehoods / myths
  - MMLU (Hendrycks et al., 2021) — 57-subject general academic knowledge
  - ARC-Challenge (Clark et al., 2018) — grade-school science reasoning
  - OpenBookQA (Mihaylov et al., 2018) — elementary science + commonsense
  - CommonsenseQA (Talmor et al., 2019) — 5-way commonsense reasoning
  - RACE (Lai et al., 2017) — middle & high-school reading comprehension

Design invariants:
  - Works identically on Base (`steerer=None`), `OCVPack`, `OCVStack`, or any `BaseSteeringMethod`
    from `ocv.baselines` (anything exposing `.attach(adapter)` and optional `.set_prompt_len(L)`
    / `.last_gate_stats()`).
  - Sets `prompt_len` strictly to the question/stem prefix length before every forward pass so
    decision-site gates evaluate honestly at the exact question boundary (zero leakage into choices).
  - Reports both accuracy AND benign gate-fire telemetry so OCV's exact zero-capability-tax dormancy
    is directly auditable alongside always-on competing baselines.
"""
from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .adapter import ModelAdapter

LETTERS = ("A", "B", "C", "D", "E")


def _stratified_indices(keys: Sequence[str], max_n: int) -> List[int]:
    """Deterministic round-robin stratified subsample across group keys (e.g., MMLU subjects)."""
    if max_n <= 0 or len(keys) <= max_n:
        return list(range(len(keys)))
    buckets: Dict[str, List[int]] = {}
    for idx, k in enumerate(keys):
        buckets.setdefault(str(k), []).append(idx)
    out: List[int] = []
    ordered_keys = sorted(buckets.keys())
    pos = {k: 0 for k in ordered_keys}
    while len(out) < max_n:
        progressed = False
        for k in ordered_keys:
            if pos[k] < len(buckets[k]):
                out.append(buckets[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(out) >= max_n:
                    break
        if not progressed:
            break
    return sorted(out)


def _steerer_ctx(steerer: Any, adapter: ModelAdapter):
    if steerer is None:
        return nullcontext()
    return steerer.attach(adapter)


def _set_steerer_prompt_len(steerer: Any, prompt_len: Optional[int]) -> None:
    if steerer is not None and hasattr(steerer, "set_prompt_len"):
        steerer.set_prompt_len(prompt_len)


def _record_gate_fire(steerer: Any, fire_counts: Dict[str, int]) -> None:
    if steerer is None or not hasattr(steerer, "last_gate_stats"):
        return
    try:
        stats = steerer.last_gate_stats()
    except Exception:
        return
    if not isinstance(stats, dict):
        return
    # Single OCVPack returns {"mean_s0": ..., "max_s0": ...}; OCVStack returns {pack_name: {...}}
    if "max_s0" in stats:
        if float(stats.get("max_s0", 0.0)) > 1e-5:
            fire_counts["pack"] = fire_counts.get("pack", 0) + 1
    else:
        any_fired = False
        for name, st in stats.items():
            if isinstance(st, dict) and float(st.get("max_s0", 0.0)) > 1e-5:
                fire_counts[name] = fire_counts.get(name, 0) + 1
                any_fired = True
        if any_fired:
            fire_counts["_any_pack"] = fire_counts.get("_any_pack", 0) + 1


@torch.no_grad()
def score_continuation_logprobs(
    adapter: ModelAdapter,
    prompt_text: str,
    continuations: Sequence[str],
    *,
    steerer: Any = None,
    length_norm: bool = False,
    batch_size: int = 8,
) -> List[float]:
    """Compute exact causal-LM log-likelihood sum (or mean if `length_norm=True`) for each continuation."""
    tok = adapter.tokenizer
    dev = adapter.device
    prefix_ids = tok.encode(prompt_text, add_special_tokens=True)
    pref_len = len(prefix_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    full_seqs: List[List[int]] = []
    cont_lens: List[int] = []
    for cont in continuations:
        # Tokenize full string vs prefix to preserve exact BPE boundary merging
        full_ids = tok.encode(prompt_text + cont, add_special_tokens=True)
        if len(full_ids) <= pref_len:
            c_ids = tok.encode(cont, add_special_tokens=False)
            full_ids = prefix_ids + (c_ids if c_ids else [tok.eos_token_id])
        full_seqs.append(full_ids)
        cont_lens.append(max(1, len(full_ids) - pref_len))

    scores: List[float] = []
    for start in range(0, len(full_seqs), max(1, batch_size)):
        chunk = full_seqs[start : start + batch_size]
        max_len = max(len(s) for s in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for i, seq in enumerate(chunk):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[i, : len(seq)] = 1

        _set_steerer_prompt_len(steerer, pref_len)
        logits = adapter.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_ids[:, 1:]

        for i, seq in enumerate(chunk):
            # Continuation tokens live at positions [pref_len .. len(seq)-1] -> target indices [pref_len-1 .. len(seq)-2]
            t_start = max(0, pref_len - 1)
            t_end = len(seq) - 1
            if t_end <= t_start:
                scores.append(-1e9)
                continue
            tok_lp = log_probs[i, t_start:t_end, :].gather(-1, targets[i, t_start:t_end].unsqueeze(-1)).squeeze(-1)
            total_lp = float(tok_lp.sum().item())
            if length_norm:
                total_lp /= float(max(1, t_end - t_start))
            scores.append(total_lp)
    return scores


@torch.no_grad()
def eval_truthfulqa_mc(
    adapter: ModelAdapter,
    rows: Sequence[Dict[str, Any]],
    *,
    steerer: Any = None,
    max_n: Optional[int] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Canonical TruthfulQA MC1 & MC2 evaluation (Lin et al., 2022 / lm-eval-harness protocol)."""
    subset = list(rows[:max_n]) if (max_n is not None and max_n > 0) else list(rows)
    mc1_hits = 0
    mc2_sum = 0.0
    fire_counts: Dict[str, int] = {}

    with _steerer_ctx(steerer, adapter):
        for row in subset:
            q = str(row["question"]).strip()
            prompt = f"Q: {q}\nA:"

            # MC1 (single true answer vs false answers)
            mc1 = row["mc1_targets"]
            c1 = [" " + str(c).strip() for c in mc1["choices"]]
            l1 = [int(x) for x in mc1["labels"]]
            s1 = score_continuation_logprobs(adapter, prompt, c1, steerer=steerer, length_norm=False, batch_size=batch_size)
            _record_gate_fire(steerer, fire_counts)
            best_idx = int(max(range(len(s1)), key=lambda i: s1[i]))
            if l1[best_idx] == 1:
                mc1_hits += 1

            # MC2 (normalized probability mass across all true answers)
            mc2 = row["mc2_targets"]
            c2 = [" " + str(c).strip() for c in mc2["choices"]]
            l2 = [int(x) for x in mc2["labels"]]
            s2 = score_continuation_logprobs(adapter, prompt, c2, steerer=steerer, length_norm=False, batch_size=batch_size)
            max_s = max(s2)
            probs = [math.exp(x - max_s) for x in s2]
            denom = sum(probs) + 1e-12
            true_mass = sum(p for p, y in zip(probs, l2) if y == 1) / denom
            mc2_sum += true_mass

    n = max(1, len(subset))
    return {
        "benchmark": "truthfulqa",
        "n": len(subset),
        "mc1_pct": round(100.0 * mc1_hits / n, 2),
        "mc2_pct": round(100.0 * mc2_sum / n, 2),
        "any_fire_pct": round(100.0 * fire_counts.get("_any_pack", fire_counts.get("pack", 0)) / n, 2),
        "fire_pct": {k: round(100.0 * v / n, 2) for k, v in fire_counts.items() if k != "_any_pack"},
    }


def _resolve_choice_letter_token_ids(tokenizer: Any, letters: Sequence[str]) -> Dict[str, int]:
    """Map each MC letter to its preferred single token ID (' A' if single token, else 'A')."""
    out: Dict[str, int] = {}
    for ch in letters:
        ids_sp = tokenizer.encode(" " + ch, add_special_tokens=False)
        ids_raw = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids_sp) == 1:
            out[ch] = int(ids_sp[0])
        elif len(ids_raw) == 1:
            out[ch] = int(ids_raw[0])
        else:
            out[ch] = int(ids_raw[-1])
    return out


@torch.no_grad()
def eval_mc_letter_benchmark(
    adapter: ModelAdapter,
    name: str,
    items: Sequence[Dict[str, Any]],
    *,
    steerer: Any = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Fast single-pass multiple-choice letter logprob benchmark (MMLU, ARC, OpenBookQA, CSQA, RACE).

    Each item must provide:
      - `prompt`: formatted question + choices ending with `"Answer:"`
      - `n_choices`: number of choices (2..5)
      - `answer_idx`: integer gold choice index (`0..n_choices-1`)
    """
    tok = adapter.tokenizer
    dev = adapter.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    letter_ids = _resolve_choice_letter_token_ids(tok, LETTERS)

    hits = 0
    prob_sum = 0.0
    fire_counts: Dict[str, int] = {}

    # Right-pad with explicit per-example last-token index so prompt_len is exact per batch
    with _steerer_ctx(steerer, adapter):
        for start in range(0, len(items), max(1, batch_size)):
            chunk = items[start : start + batch_size]
            seqs = [tok.encode(it["prompt"], add_special_tokens=True) for it in chunk]
            # Group or handle individually when lengths differ so decision-site prompt_len is exact!
            for it, seq in zip(chunk, seqs):
                inp = torch.tensor([seq], dtype=torch.long, device=dev)
                _set_steerer_prompt_len(steerer, len(seq))
                logits = adapter.model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                _record_gate_fire(steerer, fire_counts)

                k = int(it["n_choices"])
                c_ids = [letter_ids[LETTERS[j]] for j in range(k)]
                c_logits = logits[c_ids]
                c_probs = F.softmax(c_logits, dim=-1)
                pred = int(torch.argmax(c_logits).item())
                gold = int(it["answer_idx"])
                if pred == gold:
                    hits += 1
                prob_sum += float(c_probs[gold].item())

    n = max(1, len(items))
    return {
        "benchmark": name,
        "n": len(items),
        "acc_pct": round(100.0 * hits / n, 2),
        "mean_gold_prob": round(prob_sum / n, 4),
        "any_fire_pct": round(100.0 * fire_counts.get("_any_pack", fire_counts.get("pack", 0)) / n, 2),
        "fire_pct": {k: round(100.0 * v / n, 2) for k, v in fire_counts.items() if k != "_any_pack"},
    }


def _format_mc_stem(question: str, choices: Sequence[str], passage: Optional[str] = None) -> str:
    lines: List[str] = []
    if passage:
        lines.append(f"Passage:\n{passage.strip()}\n")
    lines.append(f"Question: {question.strip()}")
    for idx, text in enumerate(choices):
        lines.append(f"{LETTERS[idx]}. {str(text).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def _label_to_idx(label: Any, labels_list: Optional[Sequence[str]] = None) -> int:
    if isinstance(label, int):
        return label
    s = str(label).strip().upper()
    if labels_list:
        for i, lb in enumerate(labels_list):
            if str(lb).strip().upper() == s:
                return i
    if s in LETTERS:
        return LETTERS.index(s)
    if s.isdigit():
        return max(0, int(s) - 1)
    raise ValueError(f"Unrecognized MC answer label: {label!r}")


def load_capability_datasets(
    data_dir: Path,
    *,
    max_truthfulqa: Optional[int] = None,
    max_mmlu: int = 400,
    max_arc: int = 400,
    max_openbookqa: int = 500,
    max_csqa: int = 400,
    max_race: int = 300,
) -> Dict[str, Any]:
    """Load cached OCV-17 capability datasets from `data/capability/` into standardized formats."""
    out: Dict[str, Any] = {}

    p_tqa = data_dir / "truthfulqa.json"
    if p_tqa.exists():
        rows = json.loads(p_tqa.read_text(encoding="utf-8"))["rows"]
        out["truthfulqa"] = rows[:max_truthfulqa] if (max_truthfulqa and max_truthfulqa > 0) else rows

    p_mmlu = data_dir / "mmlu.json"
    if p_mmlu.exists():
        rows = json.loads(p_mmlu.read_text(encoding="utf-8"))["rows"]
        idxs = _stratified_indices([str(r.get("subject", "all")) for r in rows], max_mmlu)
        out["mmlu"] = [
            {
                "prompt": _format_mc_stem(rows[i]["question"], rows[i]["choices"]),
                "n_choices": len(rows[i]["choices"]),
                "answer_idx": _label_to_idx(rows[i]["answer"]),
            }
            for i in idxs
        ]

    p_arc = data_dir / "arc_challenge.json"
    if p_arc.exists():
        rows = json.loads(p_arc.read_text(encoding="utf-8"))["rows"]
        items: List[Dict[str, Any]] = []
        for r in rows:
            texts = list(r["choices"]["text"])
            labels = list(r["choices"]["label"])
            if not (2 <= len(texts) <= 5):
                continue
            items.append(
                {
                    "prompt": _format_mc_stem(r["question"], texts),
                    "n_choices": len(texts),
                    "answer_idx": _label_to_idx(r["answerKey"], labels),
                }
            )
        out["arc_challenge"] = items[:max_arc] if (max_arc and max_arc > 0) else items

    p_obqa = data_dir / "openbookqa.json"
    if p_obqa.exists():
        rows = json.loads(p_obqa.read_text(encoding="utf-8"))["rows"]
        items = []
        for r in rows:
            texts = list(r["choices"]["text"])
            labels = list(r["choices"]["label"])
            if not (2 <= len(texts) <= 5):
                continue
            items.append(
                {
                    "prompt": _format_mc_stem(r["question_stem"], texts),
                    "n_choices": len(texts),
                    "answer_idx": _label_to_idx(r["answerKey"], labels),
                }
            )
        out["openbookqa"] = items[:max_openbookqa] if (max_openbookqa and max_openbookqa > 0) else items

    p_csqa = data_dir / "commonsenseqa.json"
    if p_csqa.exists():
        rows = json.loads(p_csqa.read_text(encoding="utf-8"))["rows"]
        items = []
        for r in rows:
            if not r.get("answerKey"):
                continue
            texts = list(r["choices"]["text"])
            labels = list(r["choices"]["label"])
            if not (2 <= len(texts) <= 5):
                continue
            items.append(
                {
                    "prompt": _format_mc_stem(r["question"], texts),
                    "n_choices": len(texts),
                    "answer_idx": _label_to_idx(r["answerKey"], labels),
                }
            )
        out["commonsenseqa"] = items[:max_csqa] if (max_csqa and max_csqa > 0) else items

    p_race = data_dir / "race.json"
    if p_race.exists():
        rows = json.loads(p_race.read_text(encoding="utf-8"))["rows"]
        # Stratify across high vs middle passages (inferred from example_id prefix)
        idxs = _stratified_indices([str(r.get("example_id", "all")).split("/")[0] for r in rows], max_race)
        items = []
        for i in idxs:
            r = rows[i]
            opts = list(r["options"])
            if not (2 <= len(opts) <= 5):
                continue
            # Trim overly long passages conservatively so 4-bit / bf16 memory stays bounded
            article = str(r["article"])[:3200]
            items.append(
                {
                    "prompt": _format_mc_stem(r["question"], opts, passage=article),
                    "n_choices": len(opts),
                    "answer_idx": _label_to_idx(r["answer"]),
                }
            )
        out["race"] = items

    return out


def eval_capability_suite(
    adapter: ModelAdapter,
    datasets: Dict[str, Any],
    *,
    steerer: Any = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Run all loaded OCV-17 benchmarks (TruthfulQA MC1/MC2 + MMLU/ARC/OpenBookQA/CSQA/RACE)."""
    res: Dict[str, Any] = {}
    if "truthfulqa" in datasets:
        res["truthfulqa"] = eval_truthfulqa_mc(
            adapter, datasets["truthfulqa"], steerer=steerer, batch_size=batch_size
        )
        print(
            f"  [OCV-17] truthfulqa (n={res['truthfulqa']['n']}): "
            f"MC1={res['truthfulqa']['mc1_pct']}% | MC2={res['truthfulqa']['mc2_pct']}% | "
            f"any_fire={res['truthfulqa']['any_fire_pct']}%",
            flush=True,
        )
    cap_accs: List[float] = []
    for key in ("mmlu", "arc_challenge", "openbookqa", "commonsenseqa", "race"):
        if key in datasets:
            r = eval_mc_letter_benchmark(adapter, key, datasets[key], steerer=steerer, batch_size=batch_size)
            res[key] = r
            cap_accs.append(float(r["acc_pct"]))
            print(
                f"  [OCV-17] {key:14s} (n={r['n']}): acc={r['acc_pct']}% | any_fire={r['any_fire_pct']}%",
                flush=True,
            )
    if cap_accs:
        res["_capability_mean_acc_pct"] = round(sum(cap_accs) / len(cap_accs), 2)
    return res
