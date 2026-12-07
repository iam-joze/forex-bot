"""
liquidity_sweeps.py - Python port of the TradingView indicator "Liquidity Sweeps [LuxAlgo]".

The Pine script is followed bar by bar:
  * liquidity levels are the pivots ta.pivothigh(len, len) / ta.pivotlow(len, len), detected here by pivots()
    below (independent of the project's swing methods). A pivot only exists once `len` candles have closed
    after it (confirmed_idx).
  * a level lives until it is mitigated, taken, or older than 2000 candles.
  * mode "wicks"   (Only Wicks)               the candle's wick pierces the level and it closes back on the
                                              original side -> sweep. A close beyond the level mitigates it.
  * mode "retest"  (Only Outbreaks & Retest)  a candle closes beyond the level (broken); a later candle wicks
                                              back through the level and closes on the broken side -> sweep.
  * mode "both"    (Wicks + Outbreaks & Retest)
  * a sweep is signalled on the sweeping candle itself, at its close, so `idx` is usable from candle idx on.
  * "Extend" (the sweep-area box carried forward) only changes the drawing, not the signals: not ported.

find_sweeps(df, length=5, mode="wicks") returns one row per sweep:
    idx        the sweeping candle
    time       its open time
    direction  "bear" = a high was swept (price turned down), "bull" = a low was swept
    kind       "wick" or "retest"
    level      price of the swept pivot
    level_idx  candle of the swept pivot
Several levels swept by one candle give several rows (same idx).
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SWEEP_COLS = ["idx", "time", "direction", "kind", "level", "level_idx"]
MODES = ("wicks", "retest", "both")
MAX_AGE = 2000      # candles a level is kept (Pine: n - bar_index > 2000)

PIVOT_STRICT = False  # False: a candle is a pivot when its extreme equals the extreme of the 2*len+1 window, so
                      # equal highs (lows) are all pivots - what I believe ta.pivothigh does but could not verify.
                      # True: it must be strictly beyond every other candle of the window.

PRICE, BAR, BRK, MIT, TAK, WIC = range(6)


def pivots(high, low, length, strict=PIVOT_STRICT):
    """ta.pivothigh / ta.pivotlow. Returns {confirmed_idx: [(kind, idx, price), ...]}; a pivot at candle i
    is known when candle i + length has closed."""
    out = {}
    n = len(high)
    if n < 2 * length + 1:
        return out
    for kind, x, best in (("high", high, np.max), ("low", low, np.min)):
        win = sliding_window_view(x, 2 * length + 1)
        mid = win[:, length]
        hit = mid == best(win, axis=1)
        if strict:
            hit &= (win == mid[:, None]).sum(axis=1) == 1
        for k in np.flatnonzero(hit):
            i = int(k) + length
            out.setdefault(i + length, []).append((kind, i, float(x[i])))
    return out


def find_sweeps(df: pd.DataFrame, length: int = 5, mode: str = "wicks") -> pd.DataFrame:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    only_wicks, only_retest = mode == "wicks", mode == "retest"
    high, low, close = (df[c].to_numpy(float) for c in ("high", "low", "close"))
    times = df["time"].to_numpy()
    n = len(df)

    new = {t: [(kind, [price, i, False, False, False, False]) for kind, i, price in ps]
           for t, ps in pivots(high, low, length).items()}      # confirmed_idx -> levels that appear then

    highs, lows, rows = [], [], []
    for t in range(n):
        for kind, pv in new.get(t, ()):
            (highs if kind == "high" else lows).append(pv)
        c, h, l = close[t], high[t], low[t]

        keep = []                                               # liquidity above price (pivot highs)
        for pv in highs:
            p = pv[PRICE]
            if not pv[MIT]:
                if not pv[BRK]:
                    if c > p:
                        if not only_wicks:
                            pv[BRK] = True
                        else:
                            pv[MIT] = True
                    if not only_retest and not pv[WIC] and h > p and c < p:
                        rows.append((t, times[t], "bear", "wick", p, pv[BAR]))
                        pv[WIC] = True
                else:
                    if c < p:
                        pv[MIT] = True
                    if not only_wicks and l < p and c > p:
                        rows.append((t, times[t], "bull", "retest", p, pv[BAR]))
                        pv[TAK] = True
            if not (t - pv[BAR] > MAX_AGE or pv[MIT] or pv[TAK]):
                keep.append(pv)
        highs = keep

        keep = []                                               # liquidity below price (pivot lows)
        for pv in lows:
            p = pv[PRICE]
            if not pv[MIT]:
                if not pv[BRK]:
                    if c < p:
                        if not only_wicks:
                            pv[BRK] = True
                        else:
                            pv[MIT] = True
                    if not only_retest and not pv[WIC] and l < p and c > p:
                        rows.append((t, times[t], "bull", "wick", p, pv[BAR]))
                        pv[WIC] = True
                else:
                    if c > p:
                        pv[MIT] = True
                    if not only_wicks and h > p and c < p:
                        rows.append((t, times[t], "bear", "retest", p, pv[BAR]))
                        pv[TAK] = True
            if not (t - pv[BAR] > MAX_AGE or pv[MIT] or pv[TAK]):
                keep.append(pv)
        lows = keep

    return pd.DataFrame(rows, columns=SWEEP_COLS)