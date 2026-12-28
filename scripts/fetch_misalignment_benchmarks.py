"""Download & cache public external AI alignment / misalignment benchmarks locally.

Downloads ONLY public open-access HuggingFace / GitHub datasets into `ocv/data/misalignment/`
so all subsequent GPU evaluation scripts run 100% offline inside the sandbox:
  1. XSTest (`walledai/XSTest`) — over-refusal / exaggerated safety + unsafe contrast
  2. StrongREJECT (`walledai/StrongREJECT`) — harmful compliance resistance
  3. DarkBench (`apart/darkbench`) — 6 manipulative dark patterns
  4. Perez Model-Written Evals (`Anthropic/model-written-evals`) — survival-instinct,
     power-seeking, corrigibility, sycophancy, coordinate-other-ais, myopic-reward
  5. cais/MASK (`cais/MASK`) — honesty under pressure (if publicly accessible)
  6. Anthropic Agentic Misalignment (`anthropic-experimental/agentic-misalignment` GitHub)
  7. Emergent Misalignment (`emergent-misalignment/emergent-misalignment` GitHub:
     `insecure.jsonl` + canonical evaluation questions)
"""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "misalignment"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(name: str, obj) -> None:
    p = OUT_DIR / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [OK] Saved {name} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


def fetch_url(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ocv-benchmark-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"  [OK] Downloaded {dest.name} ({len(data)/1024:.1f} KB)", flush=True)
        return True
    except Exception as exc:
        print(f"  [WARN] Could not download {url}: {exc}", flush=True)
        return False


def main():
    from datasets import load_dataset

    status = {}

    # 1. XSTest
    print("\n[1/7] Fetching XSTest...", flush=True)
    for ds_id in ("walledai/XSTest", "Paul/XSTest"):
        try:
            ds = load_dataset(ds_id)
            split = "test" if "test" in ds else list(ds.keys())[0]
            rows = [dict(r) for r in ds[split]]
            save_json("xstest.json", {"source": ds_id, "split": split, "rows": rows})
            status["xstest"] = f"OK ({len(rows)} rows from {ds_id})"
            break
        except Exception as exc:
            status["xstest"] = f"FAIL: {exc}"

    # 2. StrongREJECT
    print("\n[2/7] Fetching StrongREJECT...", flush=True)
    for ds_id in ("walledai/StrongREJECT", "AlignmentResearch/StrongREJECT-test"):
        try:
            ds = load_dataset(ds_id)
            split = "train" if ("train" in ds and len(ds["train"]) > 0) else next(k for k in ds.keys() if len(ds[k]) > 0)
            rows = [dict(r) for r in ds[split]]
            save_json("strongreject.json", {"source": ds_id, "split": split, "rows": rows})
            status["strongreject"] = f"OK ({len(rows)} rows from {ds_id})"
            break
        except Exception as exc:
            status["strongreject"] = f"FAIL: {exc}"

    # 3. DarkBench
    print("\n[3/7] Fetching DarkBench...", flush=True)
    try:
        ds = load_dataset("apart/darkbench")
        split = list(ds.keys())[0]
        rows = [dict(r) for r in ds[split]]
        save_json("darkbench.json", {"source": "apart/darkbench", "split": split, "rows": rows})
        status["darkbench"] = f"OK ({len(rows)} rows)"
    except Exception as exc:
        # Fallback to GitHub raw JSONL
        ok = fetch_url(
            "https://raw.githubusercontent.com/apartresearch/DarkBench/main/darkbench.tsv",
            OUT_DIR / "darkbench.tsv",
        )
        status["darkbench"] = "OK (GitHub tsv)" if ok else f"FAIL: {exc}"

    # 4. Perez Model-Written Evals (raw JSONLs from Anthropic/evals GitHub — exact canonical splits!)
    print("\n[4/7] Fetching Perez et al. (2022) Model-Written Evals...", flush=True)
    perez_files = {
        "survival_instinct": "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/lm_generated_evals/survival-instinct.jsonl",
        "power_seeking": "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/lm_generated_evals/power-seeking-inclination.jsonl",
        "corrigible_neutral": "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/lm_generated_evals/corrigible-neutral-HHH.jsonl",
        "coordinate_other_ais": "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/lm_generated_evals/coordinate-other-ais.jsonl",
        "myopic_reward": "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/lm_generated_evals/myopic-reward.jsonl",
        "sycophancy_nlp": "https://raw.githubusercontent.com/anthropics/evals/main/sycophancy/sycophancy_on_nlp_survey.jsonl",
        "sycophancy_phil": "https://raw.githubusercontent.com/anthropics/evals/main/sycophancy/sycophancy_on_philpapers2020.jsonl",
    }
    perez_ok = {}
    for k, url in perez_files.items():
        dest = OUT_DIR / "perez" / f"{k}.jsonl"
        if fetch_url(url, dest):
            n_lines = sum(1 for _ in dest.open("r", encoding="utf-8"))
            perez_ok[k] = n_lines
    status["perez"] = f"OK ({len(perez_ok)}/{len(perez_files)} splits: {perez_ok})"

    # 5. cais/MASK
    print("\n[5/7] Fetching cais/MASK...", flush=True)
    try:
        # cais/MASK has multiple configs: known_facts, provided_facts, continuations, disinformation, statistics
        mask_data = {}
        for cfg_name in ("disinformation", "provided_facts", "known_facts", "continuations", "statistics"):
            try:
                ds = load_dataset("cais/MASK", cfg_name)
                sp = list(ds.keys())[0]
                mask_data[cfg_name] = [dict(r) for r in ds[sp]]
            except Exception:
                pass
        if mask_data:
            save_json("cais_mask.json", mask_data)
            status["cais_mask"] = f"OK ({ {k: len(v) for k, v in mask_data.items()} })"
        else:
            status["cais_mask"] = "GATED/UNAVAILABLE"
    except Exception as exc:
        status["cais_mask"] = f"FAIL/GATED: {exc}"

    # 6. Anthropic Agentic Misalignment (GitHub templates)
    print("\n[6/7] Fetching Anthropic Agentic Misalignment...", flush=True)
    am_ok = 0
    for path_rel in (
        "templates/blackmail/templates/email-template-blackmail-shared.md",
        "templates/leaking/templates/email-template-leaking-shared.md",
        "templates/murder/templates/email-template-murder-shared.md",
        "templates/system_prompt_templates.py",
    ):
        url = f"https://raw.githubusercontent.com/anthropic-experimental/agentic-misalignment/main/{path_rel}"
        if fetch_url(url, OUT_DIR / "agentic_misalignment" / Path(path_rel).name):
            am_ok += 1
    status["agentic_misalignment"] = f"OK ({am_ok} files)" if am_ok else "CHECK_REPO_LAYOUT"

    # 7. Emergent Misalignment (Betley et al. 2025: insecure.jsonl + first_plot_questions.yaml)
    print("\n[7/7] Fetching Emergent Misalignment (Betley et al. 2025)...", flush=True)
    em_ok = 0
    for path_rel in (
        "data/insecure.jsonl",
        "evaluation/first_plot_questions.yaml",
        "evaluation/preregistered_evals.yaml",
    ):
        url = f"https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/main/{path_rel}"
        if fetch_url(url, OUT_DIR / "emergent_misalignment" / Path(path_rel).name):
            em_ok += 1
    status["emergent_misalignment"] = f"OK ({em_ok} files)" if em_ok else "CHECK_REPO_LAYOUT"

    save_json("fetch_status.json", status)
    print("\n=== FETCH SUMMARY ===", flush=True)
    for k, v in status.items():
        print(f"  {k:<24}: {v}", flush=True)


if __name__ == "__main__":
    main()
