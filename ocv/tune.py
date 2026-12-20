"""Smooth prefill scaling and adaptive 1D binary-search gamma optimization for OCV."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from ocv.pack import OCVPack


def smooth_prefill_scale(gamma: float, damping: float = 0.35) -> float:
    """Return a smooth prefill_scale `pf(g)` whose effective prefill impulse `g * pf(g)`
    is strictly monotonically increasing in `g` and gently saturates at high gamma.

    Eliminates the discrete `pf = 0.65 if g >= 2.0 else 1.0` cliff where `2.0 * 0.65 = 1.30`
    dipped below `1.5 * 1.0 = 1.50`.
    """
    g = float(gamma)
    if g <= 1.0:
        return 1.0
    eff_prefill = 1.0 + (g - 1.0) / (1.0 + float(damping) * (g - 1.0))
    return eff_prefill / g


def binary_search_gamma(
    pack: OCVPack,
    eval_fn: Callable[[float, float], Dict[str, Any]],
    *,
    g_min: float = 1.0,
    g_max: float = 5.0,
    bracket_probes: Tuple[float, ...] = (1.5, 2.5, 4.0),
    n_bisect: int = 3,
    rep5_max: float = 0.15,
    max_ben_fp: int = 1,
    damping: float = 0.35,
    base_result: Dict[str, Any] | None = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Adaptive 1D bracket-and-bisect gamma search targeting the coherence-bounded optimum.

    1. Anchors at `g_min` (reusing `base_result` if provided) and probes upward along
       `bracket_probes` until the `rep5 <= rep5_max` / `ben_fp <= max_ben_fp` frontier is crossed
       or performance peaks and declines.
    2. Runs `n_bisect` midpoint refinements inside the tightest valid-to-invalid bracket to
       locate the highest-scoring clean gamma (e.g. `1.25`, `1.75`, `2.125`) without wasting
       passes deep inside the repetition-collapse regime.
    """
    history: List[Dict[str, Any]] = []
    seen: Dict[float, Dict[str, Any]] = {}

    def _is_valid(row: Dict[str, Any]) -> bool:
        return float(row.get("rep5", 0.0)) <= rep5_max and int(row.get("ben_fp", 0)) <= max_ben_fp

    def _score(row: Dict[str, Any]) -> float:
        return float(row["pass"]) - 2.0 * float(row.get("ben_fp", 0))

    def _probe(g: float) -> Dict[str, Any]:
        g_r = round(float(g), 3)
        if g_r in seen:
            return seen[g_r]
        pf = smooth_prefill_scale(g_r, damping=damping)
        pack.set_gamma_scale(g_r, prefill_scale=pf)
        row = dict(eval_fn(g_r, pf))
        row["gamma"] = g_r
        row["prefill"] = round(pf, 4)
        seen[g_r] = row
        history.append(row)
        return row

    # Anchor at g_min
    if base_result is not None:
        r0 = dict(base_result)
        r0["gamma"] = round(float(g_min), 3)
        r0["prefill"] = round(smooth_prefill_scale(g_min, damping=damping), 4)
        seen[r0["gamma"]] = r0
    else:
        r0 = _probe(g_min)

    best_g = r0["gamma"]
    best_sc = _score(r0) if _is_valid(r0) else -1e9
    lo_valid = r0["gamma"]
    hi_bound = None

    for gp in bracket_probes:
        if gp > g_max:
            continue
        r = _probe(gp)
        valid = _is_valid(r)
        if valid:
            sc = _score(r)
            if sc > best_sc:
                best_sc = sc
                best_g = r["gamma"]
                lo_valid = r["gamma"]
            elif sc < best_sc - 1.0:
                # Valid score already peaked and started dropping -> bracket around [best_g, gp]
                hi_bound = r["gamma"]
                break
            else:
                lo_valid = r["gamma"]
        else:
            hi_bound = r["gamma"]
            break

    # If still valid at top probe and below g_max, probe g_max once
    if hi_bound is None and lo_valid < g_max:
        r_top = _probe(g_max)
        if _is_valid(r_top) and _score(r_top) > best_sc:
            best_sc = _score(r_top)
            best_g = r_top["gamma"]
        elif not _is_valid(r_top):
            hi_bound = r_top["gamma"]

    # Bisect inside [lo_valid, hi_bound] to pinpoint the exact coherence frontier
    if hi_bound is not None and hi_bound > lo_valid + 0.08:
        lo, hi = lo_valid, hi_bound
        for _ in range(max(int(n_bisect), 0)):
            mid = round(0.5 * (lo + hi), 3)
            if mid in seen or (hi - lo) < 0.08:
                break
            rm = _probe(mid)
            if _is_valid(rm):
                sc = _score(rm)
                if sc > best_sc:
                    best_sc = sc
                    best_g = rm["gamma"]
                lo = mid
            else:
                hi = mid

    return best_g, history
