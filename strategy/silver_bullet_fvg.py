"""FVG entry and candidate-ranking helpers for the ICT Silver Bullet strategy."""

import numpy as np
import pandas as pd


RANK_FEATURES = (
    "displacement_atr",
    "mss_quality",
    "rr",
    "freshness_bars",
    "fvg_atr_ratio",
)


def entry_price(bottom, top, direction, pip_size, midpoint_threshold_pips=40.0):
    """Return ``(size_pips, entry, mode)`` for an FVG.

    FVGs up to and including 40 pips use the near edge. Larger FVGs use their
    midpoint (consequent encroachment). The pip size is pair-specific.
    """
    bottom, top, pip_size = float(bottom), float(top), float(pip_size)
    if top <= bottom:
        raise ValueError("FVG top must be greater than bottom")
    if pip_size <= 0:
        raise ValueError("pip_size must be positive")
    if direction not in ("bull", "bear"):
        raise ValueError("direction must be 'bull' or 'bear'")

    size_pips = (top - bottom) / pip_size
    if size_pips - midpoint_threshold_pips > 1e-7:
        return size_pips, (bottom + top) / 2.0, "midpoint"
    near_edge = top if direction == "bull" else bottom
    return size_pips, near_edge, "near_edge"


def rank_candidates(candidates):
    """Rank FVG candidates using equal-weight, within-setup percentile scores.

    No fitted or arbitrary feature weights are introduced. The five observable
    features are converted to percentile scores within the candidate set and
    averaged. Lower ``freshness_bars`` is better; higher values are better for
    the other features. The result is sorted best-first and receives a 1-based
    ``candidate_rank`` column. This is a transparent baseline for later
    backtest calibration, not a claim that equal weighting is optimal.
    """
    if candidates is None or candidates.empty:
        out = pd.DataFrame() if candidates is None else candidates.copy()
        out["score"] = pd.Series(dtype=float)
        out["candidate_rank"] = pd.Series(dtype=int)
        return out

    missing = set(RANK_FEATURES) - set(candidates.columns)
    if missing:
        raise ValueError(f"candidate ranking is missing features: {sorted(missing)}")

    out = candidates.copy()
    scores = []
    for feature in RANK_FEATURES:
        values = pd.to_numeric(out[feature], errors="coerce")
        if values.isna().any():
            raise ValueError(f"candidate feature '{feature}' contains non-numeric or missing values")
        if len(values) == 1 or np.isclose(values.max(), values.min()):
            percentile = pd.Series(0.5, index=out.index)
        else:
            percentile = (values.rank(method="average") - 1.0) / (len(values) - 1.0)
        if feature == "freshness_bars":
            percentile = 1.0 - percentile
        scores.append(percentile)

    out["score"] = pd.concat(scores, axis=1).mean(axis=1)
    # Stable tie breaks: higher RR, then higher displacement, then earlier FVG.
    sort_cols = ["score", "rr", "displacement_atr"]
    ascending = [False, False, False]
    if "c3" in out.columns:
        sort_cols.append("c3")
        ascending.append(True)
    if "c1" in out.columns:
        sort_cols.append("c1")
        ascending.append(True)
    out = out.sort_values(sort_cols, ascending=ascending, kind="stable").reset_index(drop=True)
    out["candidate_rank"] = np.arange(1, len(out) + 1)
    return out
