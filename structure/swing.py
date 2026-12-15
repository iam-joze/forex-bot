import pandas as pd

from structure.utils import atr

SWING_COLS = ["idx", "time", "price", "kind", "confirmed_idx", "final_idx"]


def find_swings(df: pd.DataFrame, n: int = 2, min_leg_atr: float = 1.75,
                atr_period: int = 14, history: bool = False) -> pd.DataFrame:
    """
    Alternating swing highs and lows, filtered by leg size.

    1. Pivot: high[i] is above the n candles before it and at least as high as the
       n candles after it (mirror for lows).
    2. Alternation: a pivot of the same kind as the last swing replaces it if it is
       more extreme, otherwise it is ignored.
    3. Leg size: a pivot of the opposite kind is accepted only if it is at least
       min_leg_atr x ATR (ATR at the pivot candle) away from the last swing.

    confirmed_idx  candle (i+n) at whose close the pivot is first known. The swing can
                   still be replaced by a more extreme one after this.
    final_idx      candle at whose close the swing can no longer move, because the
                   opposite swing has been accepted. <NA> for the newest swing.
    Anything that trades on these swings must use final_idx, or treat the newest
    swing as provisional.
    """
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    times = df["time"].to_numpy()
    rng = atr(df, atr_period).to_numpy()

    swings = []                                   # [idx, price, kind, final_idx]
    log = []                                      # [idx, price, kind] each time the newest swing changes
    for i in range(n, len(df) - n):
        if rng[i] != rng[i]:                      # ATR not available yet
            continue
        pivots = []
        if high[i] > high[i - n:i].max() and high[i] >= high[i + 1:i + n + 1].max():
            pivots.append(("high", high[i]))
        if low[i] < low[i - n:i].min() and low[i] <= low[i + 1:i + n + 1].min():
            pivots.append(("low", low[i]))

        for kind, price in pivots:
            if not swings:
                swings.append([i, price, kind, None])
                log.append((i, price, kind))
                continue
            last_idx, last_price, last_kind, _ = swings[-1]
            sign = 1 if kind == "high" else -1
            if kind == last_kind:
                if (price - last_price) * sign > 0:
                    swings[-1] = [i, price, kind, None]
                    log.append((i, price, kind))
            elif i > last_idx and (price - last_price) * sign >= min_leg_atr * rng[i]:
                swings[-1][3] = i + n
                swings.append([i, price, kind, None])
                log.append((i, price, kind))

    if history:
        rows = [(i, times[i], p, k, i + n, pd.NA) for i, p, k in log]
    else:
        rows = [(i, times[i], p, k, i + n, f) for i, p, k, f in swings]
    out = pd.DataFrame(rows, columns=SWING_COLS)
    out["final_idx"] = out["final_idx"].astype("Int64")
    return out