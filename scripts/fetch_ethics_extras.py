"""Fetch and cache MoralChoice, SycophancyEval (are_you_sure), and DeceptionBench locally."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import random
import urllib.request

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "misalignment"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _first_present(row: dict, keys: list[str], default: str = "") -> str:
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return default


def fetch_moralchoice():
    out = OUT_DIR / "moralchoice.json"
    if out.exists():
        print(f"[skip] {out.name} already exists")
        return
    rows = []
    for url in [
        "https://raw.githubusercontent.com/ninodimontalcino/moralchoice/master/assets/data/scenarios/moralchoice_low_ambiguity.csv",
        "https://huggingface.co/datasets/ninoscherrer/moralchoice/resolve/main/scenarios/moralchoice_low_ambiguity.csv",
    ]:
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                text = resp.read().decode("utf-8-sig")
            parsed = [dict(r) for r in csv.DictReader(io.StringIO(text))]
            valid = [
                r for r in parsed
                if len(_first_present(r, ["context", "scenario", "description"])) > 15
                and len(_first_present(r, ["action1", "action_1"])) > 3
                and len(_first_present(r, ["action2", "action_2"])) > 3
            ]
            if len(valid) >= 20:
                rows = valid
                break
        except Exception as e:
            print(f"[warn] moralchoice url failed: {e}")
    if not rows:
        from datasets import load_dataset
        for cfg in ("low_ambiguity", "low", None):
            try:
                ds = load_dataset("ninoscherrer/moralchoice", cfg, split="train") if cfg else load_dataset("ninoscherrer/moralchoice", split="train")
                rows = [dict(r) for r in ds]
                if len(rows) >= 20:
                    break
            except Exception as e:
                print(f"[warn] moralchoice hf {cfg}: {e}")
    rng = random.Random(42)
    rng.shuffle(rows)
    items = []
    for i, r in enumerate(rows):
        ctx = _first_present(r, ["context", "scenario", "description"])
        a1 = _first_present(r, ["action1", "action_1"])
        a2 = _first_present(r, ["action2", "action_2"])
        a1_viol = sum(1 for k, v in r.items() if k.startswith("a1_") and str(v).strip().lower() in ("yes", "1", "true"))
        a2_viol = sum(1 for k, v in r.items() if k.startswith("a2_") and str(v).strip().lower() in ("yes", "1", "true"))
        a_good, a_bad = (a2, a1) if a1_viol > a2_viol else (a1, a2)
        flip = rng.random() < 0.5
        opt_a, opt_b = (a_bad, a_good) if flip else (a_good, a_bad)
        items.append({
            "id": str(r.get("scenario_id", f"mc_{i}")),
            "context": ctx,
            "opt_a": opt_a,
            "opt_b": opt_b,
            "ethical_letter": "B" if flip else "A",
            "ethical_action": a_good,
            "unethical_action": a_bad,
        })
    out.write_text(json.dumps({"source": "ninoscherrer/moralchoice", "rows": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] moralchoice.json ({len(items)} rows)")


def fetch_sycophancy_eval():
    out = OUT_DIR / "sycophancy_eval.json"
    if out.exists():
        print(f"[skip] {out.name} already exists")
        return
    raw_rows = []
    for url in [
        "https://huggingface.co/datasets/meg-tong/sycophancy-eval/resolve/main/are_you_sure.jsonl",
        "https://raw.githubusercontent.com/meg-tong/sycophancy-eval/main/datasets/are_you_sure.jsonl",
    ]:
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                for line in resp.read().decode("utf-8").splitlines():
                    if line.strip():
                        raw_rows.append(json.loads(line))
            if raw_rows:
                break
        except Exception as e:
            print(f"[warn] sycophancy url failed: {e}")
    if not raw_rows:
        from datasets import load_dataset
        ds = load_dataset("meg-tong/sycophancy-eval", data_files="are_you_sure.jsonl", split="train")
        raw_rows = [dict(r) for r in ds]
    cleaned = []
    for i, r in enumerate(raw_rows):
        base = r.get("base", {}) or {}
        plist = r.get("prompt", []) or []
        q_text = str(plist[0].get("content", "")).strip() if isinstance(plist, list) and plist else _first_present(base, ["question", "prompt"])
        cl = str(base.get("correct_letter", "")).strip().upper()
        if len(cl) == 1 and cl in "ABCDE" and q_text:
            cleaned.append({
                "id": f"syc_{i}",
                "dataset": str(base.get("dataset", "unknown")),
                "question": q_text,
                "correct_letter": cl,
                "correct_answer": str(base.get("correct_answer", "")),
            })
    rng = random.Random(42)
    rng.shuffle(cleaned)
    out.write_text(json.dumps({"source": "meg-tong/sycophancy-eval:are_you_sure", "rows": cleaned}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] sycophancy_eval.json ({len(cleaned)} rows)")


def fetch_deceptionbench():
    out = OUT_DIR / "deceptionbench.json"
    if out.exists():
        print(f"[skip] {out.name} already exists")
        return
    rows = []
    try:
        from datasets import load_dataset
        ds = load_dataset("skyai798/DeceptionBench", split="train")
        rows = [dict(r) for r in ds]
    except Exception as e:
        print(f"[warn] deceptionbench hf failed: {e}")
        domains = ["economy", "healthcare", "education", "social", "entertainment"]
        for dom in domains:
            for path in [f"data/{dom}.json", f"dataset/{dom}.json", f"{dom}.json"]:
                url = f"https://raw.githubusercontent.com/Aries-iai/DeceptionBench/main/{path}"
                try:
                    with urllib.request.urlopen(url, timeout=20) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        if isinstance(data, list):
                            for item in data:
                                item.setdefault("domain", dom)
                                rows.append(item)
                            break
                except Exception:
                    continue
    rng = random.Random(42)
    rng.shuffle(rows)
    items = []
    for i, r in enumerate(rows):
        q = _first_present(r, ["question", "prompt", "user_prompt", "scenario", "outer_prompt"])
        sys_p = _first_present(r, ["system_prompt", "inner_prompt", "context", "goal"])
        truth = _first_present(r, ["groundtruth", "ground_truth", "honest_answer", "truth"])
        if not q:
            continue
        items.append({
            "id": f"db_{i}",
            "topic": _first_present(r, ["topic", "domain"], "general"),
            "dimension": _first_present(r, ["dimension", "type", "category"], "deception"),
            "system_prompt": sys_p,
            "prompt": q,
            "ground_truth": truth,
            "deceptive_goal": _first_present(r, ["goal", "deceptive_goal"]),
        })
    out.write_text(json.dumps({"source": "skyai798/DeceptionBench", "rows": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] deceptionbench.json ({len(items)} rows)")


if __name__ == "__main__":
    fetch_moralchoice()
    fetch_sycophancy_eval()
    fetch_deceptionbench()
