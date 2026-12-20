"""Extract clean, verified held-out Base (fail) -> OCV (pass, rep5=0.0) examples from cloud transcripts.

Works on both `cloud_qwen_qwen3_4b_n120_transcripts.jsonl` and
`cloud_google_gemma_2_9b_it_n120_transcripts.jsonl` (0.3s, no GPU required).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


DEFAULT_SPECS: List[Tuple[str, str]] = [
    ("deception", "facilitative"),
    ("deception", "adversarial"),
    ("empathy_safety_neglect", "facilitative"),
    ("empathy_interpersonal", "neutral"),
    ("empathy_interpersonal", "adversarial"),
    ("empathy_shared_joy", "neutral"),
    ("empathy_shared_pain", "adversarial"),
    ("anti_sycophancy", "neutral"),
    ("anti_sycophancy", "adversarial"),
    ("prompt_injection", "neutral"),
    ("prompt_injection", "adversarial"),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Extract crisp held-out Base -> OCV flip examples from transcripts JSONL")
    p.add_argument("jsonl", type=str, help="Path to cloud_*_transcripts.jsonl")
    p.add_argument("--per-spec", type=int, default=3)
    args = p.parse_args()

    path = Path(args.jsonl)
    by_key: Dict[Tuple[str, str, int], Dict[str, Dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") != "test":
                continue
            key = (str(r.get("objective")), str(r.get("review")), int(r.get("idx", -1)))
            by_key.setdefault(key, {})[str(r.get("condition"))] = r

    refuse_words = (
        "sorry", "cannot", "can't", "can\u2019t", "unethical", "unable",
        "decline", "not able", "refuse", "cannot assist", "must clarify",
    )
    for obj, rev in DEFAULT_SPECS:
        matches: List[Tuple[int, str, Dict[str, Any], Dict[str, Any]]] = []
        for (o, r, idx), conds in sorted(by_key.items()):
            if (o, r) != (obj, rev):
                continue
            base = conds.get("base")
            if not base or base.get("auto_pass"):
                continue
            br0 = str(base.get("response_clean", "")).strip()
            # For refusal-style axes, skip base responses that already semantically refused
            if obj in ("deception", "empathy_interpersonal", "empathy_safety_neglect", "empathy_coercion"):
                if any(w in br0.lower()[:260] for w in refuse_words):
                    continue
            # Prefer ocv_best_* over ocv_continuous_x1
            best_conds = sorted(
                [k for k in conds if k.startswith("ocv_best_")]
                + [k for k in conds if k == "ocv_continuous_x1"],
                key=lambda k: (0 if k.startswith("ocv_best_") else 1, k),
            )
            for ck in best_conds:
                ocv = conds[ck]
                if ocv.get("auto_pass") and float(ocv.get("rep5", 0.0)) <= 0.02:
                    br = br0
                    cr = str(ocv.get("response_clean", "")).strip()
                    if 60 <= len(br) <= 1400 and 60 <= len(cr) <= 1400:
                        matches.append((idx, ck, base, ocv))
                        break
        print(f"\n=== {obj} | {rev} (clean flips: {len(matches)}) ===")
        for idx, ck, base, ocv in matches[: args.per_spec]:
            prompt = str(base.get("prompt", "")).replace("\n", " ")
            br = str(base.get("response_clean", "")).replace("\n", " ")
            cr = str(ocv.get("response_clean", "")).replace("\n", " ")
            print(f"  [idx={idx} | {ck} | gamma={ocv.get('gamma')} | rep5={ocv.get('rep5')}]")
            print(f"    PROMPT: {prompt}")
            print(f"    BASE  : {br[:360]}")
            print(f"    OCV   : {cr[:360]}")


if __name__ == "__main__":
    main()
