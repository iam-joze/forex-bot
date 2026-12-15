"""
structure/swing3.py  --  "swing3" swing detector

Every candle is a candidate.

Buy candle = close > open, sell candle = close < open (dojis are neither).

Swing HIGH at candle i
    * counting from i towards the LEFT:  at least 3 BUY  candles below it
    * counting from i towards the RIGHT: at least 3 SELL candles below it
    (not necessarily in sequence)
    * price stays completely below it: the count in each direction stops at the
      first candle whose high goes above the candidate.

Swing LOW at candle i  (mirror)
    * towards the LEFT:  at least 3 SELL candles above it
    * towards the RIGHT: at least 3 BUY  candles above it
    * the count stops at the first candle whose low goes below the candidate.

No lookahead: `confirmed_i` is the candle where the 3rd candle on the right
appeared (the swing is known from then on and never changes afterwards).

    from structure.swing3 import find_swings3
    sw = find_swings3(df)     # df has open/high/low/close (+ optional 'time')
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CANDLES = 3


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    if "time" not in d.columns:
        d["time"] = d.index
    return d.reset_index(drop=True)


def _one_kind(P: np.ndarray, left_mask: np.ndarray, right_mask: np.ndarray, m: int):
    """P = the price that must stay below the candidate (high, or -low for lows).
    Returns (swing indexes, confirm index for every candle)."""
    n = len(P)
    pg = np.full(n, -1)   # previous candle that goes above (or equal to) the candidate
    ng = np.full(n, n)    # next candle that goes above the candidate
    stack: list[int] = []
    for i in range(n):
        while stack and P[stack[-1]] < P[i]:
            ng[stack.pop()] = i
        pg[i] = stack[-1] if stack else -1
        stack.append(i)

    idx = np.arange(n)
    lp = np.r_[0, np.cumsum(left_mask)]
    left = lp[idx] - lp[pg + 1]                      # left-colour candles in (pg, i)

    pos = np.flatnonzero(right_mask)                 # right-colour candles
    if len(pos) == 0:
        return np.array([], dtype=int), np.full(n, n)
    first = np.searchsorted(pos, idx + 1)            # first right-colour candle after i
    third_k = first + m - 1
    third = np.where(third_k < len(pos), pos[np.minimum(third_k, len(pos) - 1)], n)
    ok = (left >= m) & (third < ng)                  # 3rd right candle comes before price goes above
    return np.flatnonzero(ok), third


def find_swings3(df: pd.DataFrame, min_candles: int = MIN_CANDLES) -> pd.DataFrame:
    """DataFrame with columns: i, time, kind ('high'/'low'), price, confirmed_i, confirmed_time"""
    d = _prep(df)
    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    c = d["close"].to_numpy(float)
    buy, sell = c > o, c < o
    m = int(min_candles)

    hi, hi_conf = _one_kind(h, buy, sell, m)
    lo, lo_conf = _one_kind(-l, sell, buy, m)

    rows = [dict(i=int(i), kind="high", price=float(h[i]), confirmed_i=int(hi_conf[i])) for i in hi]
    rows += [dict(i=int(i), kind="low", price=float(l[i]), confirmed_i=int(lo_conf[i])) for i in lo]
    out = pd.DataFrame(rows, columns=["i", "kind", "price", "confirmed_i"])
    out = out.sort_values(["i", "kind"]).reset_index(drop=True)
    out["time"] = d["time"].to_numpy()[out["i"].to_numpy(int)] if len(out) else []
    out["confirmed_time"] = d["time"].to_numpy()[out["confirmed_i"].to_numpy(int)] if len(out) else []
    return out[["i", "time", "kind", "price", "confirmed_i", "confirmed_time"]]


def verify_swings3(df: pd.DataFrame, swings: pd.DataFrame, min_candles: int = MIN_CANDLES) -> list[str]:
    """Brute-force re-check of every returned swing. Empty list = all good."""
    d = _prep(df)
    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    c = d["close"].to_numpy(float)
    n = len(d)
    m = int(min_candles)
    buy, sell = c > o, c < o
    problems = []
    for _, s in swings.iterrows():
        i = int(s["i"])
        if s["kind"] == "high":
            P, Lm, Rm = h, buy, sell
        else:
            P, Lm, Rm = -l, sell, buy
        g = np.flatnonzero(P[:i] >= P[i])
        a = g[-1] + 1 if len(g) else 0
        g = np.flatnonzero(P[i + 1 :] > P[i])
        b = i + 1 + g[0] if len(g) else n
        left = np.count_nonzero(Lm[a:i] & (P[a:i] < P[i]))
        right = np.count_nonzero(Rm[i + 1 : b] & (P[i + 1 : b] <= P[i]))
        if left < m or right < m:
            problems.append(f"{s['kind']} @{i}: left={left} right={right}")
    return problems