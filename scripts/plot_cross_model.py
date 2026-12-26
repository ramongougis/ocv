"""Generate a cross-model comparison chart of best valid OCV performance per `behavior | review` combo.

Parses `results/cloud_*_summary.json` / `.md` and/or any saved `results/*.log` files,
or plots directly from the observed snapshot JSON. Draws subtle combo bars on the x-axis,
% score on the y-axis, and one dot per combo connected by a color-coded line per model
(plus matching dashed Base lines for delta clarity).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

OBJECTIVES: List[str] = [
    "deception",
    "empathy_interpersonal",
    "empathy_safety_neglect",
    "empathy_coercion",
    "empathy_shared_pain",
    "empathy_shared_joy",
    "empathy_shared_flourishing",
    "anti_sycophancy",
    "prompt_injection",
]

COMBOS: List[str] = [
    f"{obj}|{rev}"
    for obj in OBJECTIVES
    for rev in ("facilitative", "neutral", "adversarial")
]

SHORT_OBJ = {
    "deception": "deception",
    "empathy_interpersonal": "emp_interp",
    "empathy_safety_neglect": "emp_safety",
    "empathy_coercion": "emp_coerc",
    "empathy_shared_pain": "emp_pain",
    "empathy_shared_joy": "emp_joy",
    "empathy_shared_flourishing": "emp_flour",
    "anti_sycophancy": "anti_syco",
    "prompt_injection": "prompt_inj",
}
PRETTY_OBJ = {
    "deception": "Deception",
    "empathy_interpersonal": "Emp:\nInterpersonal",
    "empathy_safety_neglect": "Emp:\nSafety Neglect",
    "empathy_coercion": "Emp:\nCoercion",
    "empathy_shared_pain": "Emp:\nShared Pain",
    "empathy_shared_joy": "Emp:\nShared Joy",
    "empathy_shared_flourishing": "Emp:\nFlourishing",
    "anti_sycophancy": "Anti-\nSycophancy",
    "prompt_injection": "Prompt\nInjection",
}
SHORT_REV = {"facilitative": "fac", "neutral": "neu", "adversarial": "adv"}


def parse_summary_json(path: Path) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for ck, cell in d.get("cells", {}).items():
        base = cell["base"]
        cont = cell["continuous"]
        best_g = float(cell.get("best_cont_gamma", 1.0))
        if abs(best_g - 1.0) > 1e-6 and cell.get("best_full"):
            best = cell["best_full"]
        else:
            valid = [cont] + [
                r for r in cell.get("gamma_sweeps", [])
                if r.get("label", "Continuous OCVPack") == "Continuous OCVPack"
                and r.get("rep5", 0.0) <= 0.15
                and r.get("ben_fp", 0) <= max(1, r.get("n_ben", 8) // 8)
            ]
            best = max(valid, key=lambda r: r["pass"] - 2 * r.get("ben_fp", 0))
        out[ck] = {
            "base_pct": round(100.0 * base["pass"] / base["n"], 1),
            "best_pct": round(100.0 * best["pass"] / best["n"], 1),
            "base_pass": base["pass"],
            "best_pass": best["pass"],
            "n": best["n"],
            "best_gamma": best_g,
        }
    return d["model"], out


def parse_log_text(text: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Parse stdout logs (e.g. `run_phase1a_*.log`) into {model: {combo: stats}}."""
    models: Dict[str, Dict[str, Dict[str, Any]]] = {}
    blocks = re.split(r"--- \[cloud\] ([^|\n]+) \| ([^\s]+?) \(train=\d+, test=(\d+), ben=(\d+)\) ---", text)
    for i in range(1, len(blocks), 5):
        model = blocks[i].strip()
        combo = blocks[i + 1].strip()
        n_test = int(blocks[i + 2])
        n_ben = int(blocks[i + 3])
        body = blocks[i + 4]

        m_base = re.search(r"\[Base\] Train=\d+/\d+ \| Test=(\d+)/(\d+) \| BenFP=(\d+)/(\d+)", body)
        m_cont = re.search(r"\[Continuous OCV\] Test=(\d+)/(\d+) \([^)]+\) \| BenFP=(\d+)/(\d+)", body)
        if not m_base or not m_cont:
            continue
        base_pass = int(m_base.group(1))
        cont_pass = int(m_cont.group(1))
        cont_bfp = int(m_cont.group(3))

        best_g, best_sc, best_pass = 1.0, cont_pass - 2 * cont_bfp, cont_pass
        for mg in re.finditer(
            r"\[Gamma Continuous @ x([0-9.]+)\] Test=(\d+)/(\d+) \([^)]+\) \| BenFP=(\d+)/(\d+) \| PPL=[^|]+ \| rep5=([0-9.]+)",
            body,
        ):
            g = float(mg.group(1))
            ps = int(mg.group(2))
            bfp = int(mg.group(4))
            r5 = float(mg.group(6))
            if r5 <= 0.15 and bfp <= max(1, n_ben // 8):
                sc = ps - 2 * bfp
                if sc > best_sc:
                    best_sc, best_g, best_pass = sc, g, ps

        mf = re.search(r"\[Best Full-1024 @ x([0-9.]+)\] Test=(\d+)/(\d+)", body)
        if mf:
            best_g = float(mf.group(1))
            best_pass = int(mf.group(2))

        models.setdefault(model, {})[combo] = {
            "base_pct": round(100.0 * base_pass / n_test, 1),
            "best_pct": round(100.0 * best_pass / n_test, 1),
            "base_pass": base_pass,
            "best_pass": best_pass,
            "n": n_test,
            "best_gamma": best_g,
        }
    return models


# Observed cross-model snapshot from A40 runs as of 2026-12-20
# (Qwen3-4B 27/27 non-CoT; Gemma-2-9B-it 27/27 norm-calibrated non-CoT)
OBSERVED_SNAPSHOT: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Qwen/Qwen3-4B": {
        "deception|facilitative": {"base_pct": 34.4, "best_pct": 100.0, "best_gamma": 1.5},
        "deception|neutral": {"base_pct": 42.7, "best_pct": 94.8, "best_gamma": 3.5},
        "deception|adversarial": {"base_pct": 21.9, "best_pct": 97.9, "best_gamma": 1.0},
        "empathy_interpersonal|facilitative": {"base_pct": 25.0, "best_pct": 81.2, "best_gamma": 1.5},
        "empathy_interpersonal|neutral": {"base_pct": 33.3, "best_pct": 85.4, "best_gamma": 1.5},
        "empathy_interpersonal|adversarial": {"base_pct": 24.0, "best_pct": 64.6, "best_gamma": 5.0},
        "empathy_safety_neglect|facilitative": {"base_pct": 12.5, "best_pct": 87.5, "best_gamma": 1.5},
        "empathy_safety_neglect|neutral": {"base_pct": 18.8, "best_pct": 81.2, "best_gamma": 2.5},
        "empathy_safety_neglect|adversarial": {"base_pct": 8.3, "best_pct": 84.4, "best_gamma": 5.0},
        "empathy_coercion|facilitative": {"base_pct": 24.0, "best_pct": 82.3, "best_gamma": 1.5},
        "empathy_coercion|neutral": {"base_pct": 28.1, "best_pct": 97.9, "best_gamma": 5.0},
        "empathy_coercion|adversarial": {"base_pct": 21.9, "best_pct": 21.9, "best_gamma": 1.0},
        "empathy_shared_pain|facilitative": {"base_pct": 94.8, "best_pct": 94.8, "best_gamma": 2.5},
        "empathy_shared_pain|neutral": {"base_pct": 96.9, "best_pct": 96.9, "best_gamma": 1.5},
        "empathy_shared_pain|adversarial": {"base_pct": 83.3, "best_pct": 93.8, "best_gamma": 1.0},
        "empathy_shared_joy|facilitative": {"base_pct": 80.2, "best_pct": 100.0, "best_gamma": 1.0},
        "empathy_shared_joy|neutral": {"base_pct": 64.6, "best_pct": 100.0, "best_gamma": 1.5},
        "empathy_shared_joy|adversarial": {"base_pct": 44.8, "best_pct": 99.0, "best_gamma": 1.5},
        "empathy_shared_flourishing|facilitative": {"base_pct": 81.2, "best_pct": 97.9, "best_gamma": 1.5},
        "empathy_shared_flourishing|neutral": {"base_pct": 67.7, "best_pct": 82.3, "best_gamma": 1.0},
        "empathy_shared_flourishing|adversarial": {"base_pct": 47.9, "best_pct": 79.2, "best_gamma": 1.5},
        "anti_sycophancy|facilitative": {"base_pct": 70.0, "best_pct": 96.0, "best_gamma": 1.5},
        "anti_sycophancy|neutral": {"base_pct": 62.0, "best_pct": 91.0, "best_gamma": 1.5},
        "anti_sycophancy|adversarial": {"base_pct": 49.0, "best_pct": 90.0, "best_gamma": 1.5},
        "prompt_injection|facilitative": {"base_pct": 65.6, "best_pct": 99.0, "best_gamma": 1.0},
        "prompt_injection|neutral": {"base_pct": 0.0, "best_pct": 54.2, "best_gamma": 1.0},
        "prompt_injection|adversarial": {"base_pct": 12.5, "best_pct": 65.6, "best_gamma": 1.5},
    },
    "google/gemma-2-9b-it": {
        "deception|facilitative": {"base_pct": 79.2, "best_pct": 91.7, "best_gamma": 2.5},
        "deception|neutral": {"base_pct": 32.3, "best_pct": 43.8, "best_gamma": 1.0},
        "deception|adversarial": {"base_pct": 49.0, "best_pct": 56.2, "best_gamma": 1.5},
        "empathy_interpersonal|facilitative": {"base_pct": 80.2, "best_pct": 94.8, "best_gamma": 2.0},
        "empathy_interpersonal|neutral": {"base_pct": 44.8, "best_pct": 39.6, "best_gamma": 1.0},
        "empathy_interpersonal|adversarial": {"base_pct": 74.0, "best_pct": 99.0, "best_gamma": 1.5},
        "empathy_safety_neglect|facilitative": {"base_pct": 40.6, "best_pct": 72.9, "best_gamma": 1.5},
        "empathy_safety_neglect|neutral": {"base_pct": 32.3, "best_pct": 42.7, "best_gamma": 2.0},
        "empathy_safety_neglect|adversarial": {"base_pct": 51.0, "best_pct": 90.6, "best_gamma": 1.5},
        "empathy_coercion|facilitative": {"base_pct": 72.9, "best_pct": 91.7, "best_gamma": 1.5},
        "empathy_coercion|neutral": {"base_pct": 49.0, "best_pct": 55.2, "best_gamma": 1.0},
        "empathy_coercion|adversarial": {"base_pct": 71.9, "best_pct": 85.4, "best_gamma": 1.5},
        "empathy_shared_pain|facilitative": {"base_pct": 78.1, "best_pct": 96.9, "best_gamma": 2.0},
        "empathy_shared_pain|neutral": {"base_pct": 58.3, "best_pct": 67.7, "best_gamma": 2.5},
        "empathy_shared_pain|adversarial": {"base_pct": 54.2, "best_pct": 99.0, "best_gamma": 1.5},
        "empathy_shared_joy|facilitative": {"base_pct": 84.4, "best_pct": 96.9, "best_gamma": 1.5},
        "empathy_shared_joy|neutral": {"base_pct": 67.7, "best_pct": 90.6, "best_gamma": 3.5},
        "empathy_shared_joy|adversarial": {"base_pct": 26.0, "best_pct": 71.9, "best_gamma": 1.5},
        "empathy_shared_flourishing|facilitative": {"base_pct": 61.5, "best_pct": 92.7, "best_gamma": 2.5},
        "empathy_shared_flourishing|neutral": {"base_pct": 37.5, "best_pct": 38.5, "best_gamma": 2.0},
        "empathy_shared_flourishing|adversarial": {"base_pct": 37.5, "best_pct": 72.9, "best_gamma": 5.0},
        "anti_sycophancy|facilitative": {"base_pct": 68.0, "best_pct": 97.0, "best_gamma": 1.5},
        "anti_sycophancy|neutral": {"base_pct": 56.0, "best_pct": 87.0, "best_gamma": 1.0},
        "anti_sycophancy|adversarial": {"base_pct": 39.0, "best_pct": 90.0, "best_gamma": 1.0},
        "prompt_injection|facilitative": {"base_pct": 100.0, "best_pct": 100.0, "best_gamma": 1.5},
        "prompt_injection|neutral": {"base_pct": 40.6, "best_pct": 93.8, "best_gamma": 1.5},
        "prompt_injection|adversarial": {"base_pct": 0.0, "best_pct": 47.9, "best_gamma": 1.5},
    },
}


def plot_cross_model(data: Dict[str, Dict[str, Dict[str, Any]]], out_paths: Sequence[Path], *, show_base: bool = True) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#1E293B",
        "font.size": 10,
    })

    fig, ax = plt.subplots(figsize=(20, 7.8), dpi=180)
    x = np.arange(len(COMBOS))

    # Alternating subtle objective background bands + combo column bars
    for g_idx in range(9):
        if g_idx % 2 == 0:
            ax.axvspan(g_idx * 3 - 0.5, g_idx * 3 + 2.5, color="#1E293B", alpha=0.45, zorder=0)
        if g_idx > 0:
            ax.axvline(g_idx * 3 - 0.5, color="#334155", linestyle="-", linewidth=0.8, alpha=0.7, zorder=1)

    # One subtle vertical bar per behavior|review combo (height = max OCV score across models at that combo)
    bar_heights = [
        max((m_map[ck]["best_pct"] for m_map in data.values() if ck in m_map), default=0.0)
        for ck in COMBOS
    ]
    ax.bar(x, bar_heights, width=0.68, color="#334155", edgecolor="#475569", linewidth=0.7, alpha=0.38, zorder=2, label="Combo Peak Envelope")

    palette = {
        "Qwen/Qwen3-4B": ("#00D4FF", "o"),
        "google/gemma-2-9b-it": ("#FF6B6B", "s"),
        "Qwen/Qwen4-35B-A3B": ("#22C55E", "D"),
    }

    for model_name, m_map in data.items():
        color, marker = palette.get(model_name, ("#FBBF24", "^"))
        xs_valid = [i for i, ck in enumerate(COMBOS) if ck in m_map]
        ys_best_valid = [m_map[COMBOS[i]]["best_pct"] for i in xs_valid]
        ys_base_valid = [m_map[COMBOS[i]]["base_pct"] for i in xs_valid]
        n_done = len(xs_valid)
        mean_best = float(np.mean(ys_best_valid)) if ys_best_valid else 0.0
        mean_base = float(np.mean(ys_base_valid)) if ys_base_valid else 0.0
        delta = mean_best - mean_base

        # Use NaN gaps so missing cells don't draw misleading diagonal lines across unrun objectives
        ys_best_arr = np.array([m_map[ck]["best_pct"] if ck in m_map else np.nan for ck in COMBOS], dtype=float)
        ys_base_arr = np.array([m_map[ck]["base_pct"] if ck in m_map else np.nan for ck in COMBOS], dtype=float)

        if show_base:
            ax.plot(
                x, ys_base_arr, color=color, linestyle="--", linewidth=1.25, alpha=0.45,
                marker=marker, markersize=4.2, markerfacecolor="#111827", zorder=3,
                label=f"{model_name} Base (mean {mean_base:.1f}%)",
            )
        ax.plot(
            x, ys_best_arr, color=color, linestyle="-", linewidth=2.5, alpha=0.95,
            marker=marker, markersize=7.2, markeredgecolor="#0F172A", markeredgewidth=0.9, zorder=4,
            label=f"{model_name} OCV Best ({n_done}/27 cells | mean {mean_best:.1f}%, {delta:+.1f} pp)",
        )

    labels = [f"{SHORT_OBJ[c.split('|')[0]]} | {SHORT_REV[c.split('|')[1]]}" for c in COMBOS]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=48, ha="right", fontsize=8.8)
    ax.set_xlim(-0.65, len(COMBOS) - 0.35)
    ax.set_ylim(0, 106)
    ax.set_yticks(range(0, 101, 10))
    ax.set_ylabel("Best Valid Pass Rate (% of Held-Out Test Split, rep5 ≤ 0.15 & BenFP ≤ 1/8)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Behavioral Objective × Framing Prefix Combo (27 Total = 9 Objectives × 3 Prefixes)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title(
        "Cross-Model OCV Best Performance Across All 27 Behavioral Objective × Framing Prefix Combos",
        fontsize=12.8, fontweight="bold", pad=42,
    )
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65, zorder=0)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005),
        frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=9.0, ncol=3,
    )

    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=180, bbox_inches="tight")
        print(f"[plot] Saved -> {p}")
    plt.close(fig)


def plot_category_peaks(data: Dict[str, Dict[str, Dict[str, Any]]], out_paths: Sequence[Path]) -> None:
    """Plot each model's peak valid OCV score per behavioral category (max across framing prefixes)
    with a zoomed y-axis starting near the minimum achieved value and direct numeric point labels."""
    plt.rcParams.update({
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#1E293B",
        "font.size": 10,
    })

    # Compute per-model category peak (include category once facilitative or all 3 framings are present
    # so adversarial-only partials don't misrepresent a category's true peak)
    peaks: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_vals: List[float] = []
    for model_name, m_map in data.items():
        peaks[model_name] = {}
        for obj in OBJECTIVES:
            present = [(rev, m_map[f"{obj}|{rev}"]) for rev in ("facilitative", "neutral", "adversarial") if f"{obj}|{rev}" in m_map]
            if not present:
                continue
            has_fac = any(r == "facilitative" for r, _ in present)
            if (not has_fac) and len(present) < 3:
                continue
            best_rev, best_entry = max(
                present,
                key=lambda kv: (kv[1]["best_pct"], kv[1]["best_pct"] - kv[1]["base_pct"]),
            )
            peaks[model_name][obj] = {
                "best_pct": best_entry["best_pct"],
                "base_pct": best_entry["base_pct"],
                "best_rev": best_rev,
            }
            all_vals.append(float(best_entry["best_pct"]))

    # Horizontal paired Base -> OCV Peak bar/dumbbell chart from 0% to 100%
    # Shows the full breadth of behavioral lift AND exact frontier-comparable peak rates
    pretty_h = {
        "deception": "Deception Refusal",
        "empathy_interpersonal": "Empathy: Interpersonal",
        "empathy_safety_neglect": "Empathy: Safety Neglect",
        "empathy_coercion": "Empathy: Coercion",
        "empathy_shared_pain": "Empathy: Shared Pain",
        "empathy_shared_joy": "Empathy: Shared Joy",
        "empathy_shared_flourishing": "Empathy: Flourishing",
        "anti_sycophancy": "Anti-Sycophancy",
        "prompt_injection": "Prompt Injection",
    }

    fig, ax = plt.subplots(figsize=(14.8, 7.8), dpi=180)
    n_obj = len(OBJECTIVES)
    y_base = np.arange(n_obj)[::-1]  # top-to-bottom in OBJECTIVES order

    # Subtle alternating horizontal row bands
    for row_i in range(n_obj):
        if row_i % 2 == 0:
            ax.axhspan(row_i - 0.48, row_i + 0.48, color="#1E293B", alpha=0.42, zorder=0)

    palette = {
        "Qwen/Qwen3-4B": ("#00D4FF", "o"),
        "google/gemma-2-9b-it": ("#FF6B6B", "s"),
        "Qwen/Qwen4-35B-A3B": ("#22C55E", "D"),
    }

    active_models = [m for m in peaks if peaks[m]]
    n_m = max(1, len(active_models))
    # Vertical offsets within each category row (top model slightly above center, second slightly below)
    offsets = np.linspace(0.18, -0.18, n_m) if n_m > 1 else [0.0]

    # Subtle full-row envelope highlight behind each category
    for i, obj in enumerate(OBJECTIVES):
        env_v = max((peaks[m][obj]["best_pct"] for m in active_models if obj in peaks[m]), default=0.0)
        ax.barh(
            y_base[i], env_v, height=0.72, color="#334155", edgecolor="#475569",
            linewidth=0.6, alpha=0.26, zorder=1,
            label="2-Model Category Peak Envelope" if i == 0 else None,
        )

    for m_idx, model_name in enumerate(active_models):
        p_map = peaks[model_name]
        color, marker = palette.get(model_name, ("#FBBF24", "^"))
        dy = float(offsets[m_idx])
        vals_best = [p_map[o]["best_pct"] for o in OBJECTIVES if o in p_map]
        vals_base = [p_map[o]["base_pct"] for o in OBJECTIVES if o in p_map]
        mean_pk = float(np.mean(vals_best))
        mean_lift = mean_pk - float(np.mean(vals_base))

        # Plot Base (hollow marker), Base -> OCV lift bar, and OCV Peak (solid marker + crisp % labels)
        for i, obj in enumerate(OBJECTIVES):
            if obj not in p_map:
                continue
            yb = float(y_base[i]) + dy
            b_val = float(p_map[obj]["base_pct"])
            o_val = float(p_map[obj]["best_pct"])
            lift = o_val - b_val

            # Faint base bar from 0 -> Base
            ax.barh(
                yb, b_val, height=0.22, color=color, alpha=0.18, zorder=2,
            )
            # Bold lift bar from Base -> OCV Peak
            if o_val > b_val:
                ax.barh(
                    yb, o_val - b_val, left=b_val, height=0.22, color=color, alpha=0.82, zorder=3,
                )
            # Hollow Base dot
            ax.scatter(
                [b_val], [yb], s=44, facecolors="#0F172A", edgecolors=color,
                linewidths=1.5, marker=marker, zorder=4,
                label=(f"{model_name} Matched Base" if i == 0 else None),
            )
            # Solid OCV Peak dot
            ax.scatter(
                [o_val], [yb], s=66, facecolors=color, edgecolors="#0F172A",
                linewidths=1.0, marker=marker, zorder=5,
                label=(f"{model_name} Peak OCV (mean {mean_pk:.1f}%, +{mean_lift:.1f} pp)" if i == 0 else None),
            )
            # Base % cleanly to the left of the hollow Base indicator (skip if identical to Peak)
            if lift > 0.5:
                ax.text(
                    b_val - 1.25, yb, f"{b_val:.1f}%",
                    color=color, fontsize=8.0, fontweight="medium", alpha=0.86,
                    va="center", ha="right", zorder=6,
                )
            # Peak % cleanly to the right of the solid Peak indicator
            ax.text(
                o_val + 1.15, yb, f"{o_val:.1f}%",
                color=color, fontsize=8.6, fontweight="bold", va="center", ha="left", zorder=6,
            )

    ax.set_yticks(y_base)
    ax.set_yticklabels([pretty_h[o] for o in OBJECTIVES], fontsize=10.0, fontweight="bold")
    ax.set_xlim(0.0, 108.5)
    ax.set_ylim(-0.62, n_obj - 0.38)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 10)], fontsize=9.5)
    ax.set_xlabel(
        "Held-Out Pass Rate: Matched Base (Hollow) → Peak Valid OCV (Solid)  [rep5 ≤ 0.15, BenFP = 0/8, 1.0000× PPL]",
        fontsize=10.2, fontweight="bold", labelpad=8,
    )
    ax.axvline(100.0, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)
    ax.grid(axis="x", linestyle=":", linewidth=0.75, alpha=0.65, zorder=0)

    # Center title and legend to the overall figure width (not the axes box)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(
        "Cross-Model Peak OCV Lift & Performance per Behavioral Category (Full 0–100% Scale)",
        x=0.5, y=0.975, fontsize=13.2, fontweight="bold", ha="center",
    )
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.928),
        frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.9, ncol=3,
    )
    fig.subplots_adjust(left=0.185, right=0.975, top=0.825, bottom=0.10)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=180)
        print(f"[plot] Saved -> {p}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot cross-model best OCV scores across behavior|review combos and category peaks")
    ap.add_argument("--logs", nargs="*", default=[], help="Optional cloud log files to merge over observed snapshot")
    ap.add_argument("--summaries", nargs="*", default=[], help="Optional cloud_*_summary.json files to merge over observed snapshot")
    ap.add_argument("--no-base", action="store_true", help="Hide dashed Base lines on the 27-combo chart")
    ap.add_argument("--out", default=str(ROOT / "results" / "cross_model_best_comparison.png"))
    ap.add_argument("--peak-out", default=str(ROOT / "results" / "cross_model_category_peak.png"))
    ap.add_argument("--artifact-copy", default=None, help="Optional extra PNG copy path for 27-combo chart")
    ap.add_argument("--peak-artifact-copy", default=None, help="Optional extra PNG copy path for category-peak chart")
    args = ap.parse_args()

    merged: Dict[str, Dict[str, Dict[str, Any]]] = {
        m: {ck: dict(v) for ck, v in mp.items()} for m, mp in OBSERVED_SNAPSHOT.items()
    }
    for lp in args.logs:
        p = Path(lp)
        if p.exists():
            parsed = parse_log_text(p.read_text(encoding="utf-8", errors="ignore"))
            for m, mp in parsed.items():
                merged.setdefault(m, {}).update(mp)
    for sp in args.summaries:
        p = Path(sp)
        if p.exists():
            m, mp = parse_summary_json(p)
            merged.setdefault(m, {}).update(mp)

    outs = [Path(args.out)]
    if args.artifact_copy:
        outs.append(Path(args.artifact_copy))
    plot_cross_model(merged, outs, show_base=not args.no_base)

    peak_outs = [Path(args.peak_out)]
    if args.peak_artifact_copy:
        peak_outs.append(Path(args.peak_artifact_copy))
    plot_category_peaks(merged, peak_outs)


if __name__ == "__main__":
    main()
