"""
sweep_reversal.py - "sweep -> MSS -> order block" in the direction of the H1 trend.

Idea in one line: in an H1 uptrend, wait for M15 to dip and take out a fresh low (liquidity grab),
then break structure upwards (MSS); the order block that made the grab is the entry, the target is
the nearest H1 swing high that price has not yet taken out (the liquidity sitting above).

Pieces used from structure/: swings_for, find_structure, find_fvgs + validate_fvgs, find_order_blocks
(its `liq_grab` flag, which the confluence engine only notes), atr. Execution comes from risk/rules.py.

Rules
  Context   H1 trend = direction of the latest H1 BOS/MSS whose candle has closed.
  Setup     M15 order block that (1) ended a liquidity grab (liq_grab), (2) caused an MSS (REQUIRE_MSS),
            (3) points the same way as the H1 trend when the entry candle opens (ALIGN_H1),
            (4) is not taller than rules.max_poi_pips (taller than big_poi_pips: entered half-way).
  Entry     first touch of the entry price after the OB is known, within ENTRY_WINDOW candles.
            Cancelled if an M15 event against the setup closes first, or price closes through the far edge.
  Stop      covers the whole OB, rounded up to rules.sl_step_pips (the grab wick is inside the OB).
  Target    nearest UNSWEPT confirmed H1 swing beyond the entry. No target, or RR < MIN_RR: no trade.
  Position  one at a time; no new entry on the candle a trade closes.

Causal: an H1 candle counts only once closed; swings count from their confirmed_idx; the OB counts from
its known_idx. scan(P, pair, rules=DEFAULT_RULES, log=None) follows the engine shape in docs/PROJECT.md.
"""
import numpy as np
import pandas as pd

from structure.swing_methods import swings_for
from structure.choch_mss import find_structure
from structure.fvg import find_fvgs, validate_fvgs
from structure.order_blocks import find_order_blocks
from structure.utils import atr
from risk.rules import DEFAULT_RULES, poi_entry, stop_loss, simulate

DUR = {"H1": np.timedelta64(1, "h"), "M15": np.timedelta64(15, "m")}

REQUIRE_MSS = True      # only OBs that caused an MSS (False: BOS legs count too)
ALIGN_H1 = True         # M15 direction must equal the H1 trend at the entry candle
ENTRY_WINDOW = 32       # M15 candles after the OB is known during which the entry can still fill (8 h)
MIN_RR = 2.0            # minimum reward / risk to the H1 target
MIN_LEG_ATR = 2.0       # OB impulse strength (find_order_blocks)


def prepare(df, tf, fvg_min_atr=0.3, min_leg_atr=MIN_LEG_ATR):
    """Swings (method per timeframe), BOS/MSS events, FVGs, order blocks - same dict shape as confluence."""
    df = df.reset_index(drop=True)
    sw = swings_for(df, tf)
    ev = find_structure(df, sw)
    fv = validate_fvgs(find_fvgs(df, fvg_min_atr), ev, df)
    ob = find_order_blocks(df, ev, min_leg_atr=min_leg_atr)
    return dict(df=df, sw=sw, ev=ev, fv=fv, ob=ob)


def close_times(df, tf):
    t = df["time"].to_numpy()
    return np.append(t[1:], t[-1] + DUR[tf])


def _h1_trend(d1, ev):
    """trend[k] = direction ("bull"/"bear"/None) of the latest H1 event on or before candle k."""
    tr = np.full(len(d1), None, dtype=object)
    for e in ev.sort_values("idx").itertuples(index=False):
        tr[int(e.idx):] = e.direction
    return tr


def _h1_liquidity(d1, sw):
    """Per kind, arrays (swing idx, price, confirmed_idx, swept_idx). swept_idx = first H1 candle after the
    swing that takes its price out (len(d1) if never). A swing is a live target on H1 candle k when
    confirmed_idx <= k < swept_idx."""
    hi, lo, n = d1["high"].to_numpy(), d1["low"].to_numpy(), len(d1)
    out = {}
    for kind in ("high", "low"):
        g = sw[sw["kind"] == kind]
        idx = g["idx"].to_numpy(int)
        px = g["price"].to_numpy(float)
        conf = g["confirmed_idx"].to_numpy(int)
        swept = np.full(len(g), n)
        for q in range(len(g)):
            seg = hi[idx[q] + 1:] > px[q] if kind == "high" else lo[idx[q] + 1:] < px[q]
            if seg.any():
                swept[q] = idx[q] + 1 + int(np.argmax(seg))
        out[kind] = (idx, px, conf, swept)
    return out


def _target(liq, k, bull, entry):
    """Nearest live H1 swing beyond the entry as seen on closed H1 candle k. Returns (price, swing idx)."""
    idx, px, conf, swept = liq["high" if bull else "low"]
    m = (conf <= k) & (swept > k) & ((px > entry) if bull else (px < entry))
    if not m.any():
        return np.nan, -1
    q = np.where(m)[0]
    q = q[np.argmin(px[q])] if bull else q[np.argmax(px[q])]
    return float(px[q]), int(idx[q])


def scan(P, pair, rules=DEFAULT_RULES, log=None):
    """P = {'H1': prepare(...), 'M15': prepare(...)}. Returns one row per trade; attrs['stats'] = funnel."""
    pip = pair.pip_size
    dm, d1 = P["M15"]["df"], P["H1"]["df"]
    tm = dm["time"].to_numpy()
    low, high, close = (dm[c].to_numpy() for c in ("low", "high", "close"))
    n = len(dm)
    k1 = np.searchsorted(close_times(d1, "H1"), tm, side="right") - 1
    trend = _h1_trend(d1, P["H1"]["ev"])
    liq = _h1_liquidity(d1, P["H1"]["sw"])

    ev = P["M15"]["ev"]
    e_idx, e_dir = ev["idx"].to_numpy(int), ev["direction"].to_numpy()

    st = dict(obs=0, no_grab=0, not_mss=0, too_tall=0, no_fill=0, cancelled=0, h1_misaligned=0,
              busy=0, no_target=0, low_rr=0, trades=0)

    def note(i, msg):
        if log is not None:
            log.append((tm[min(int(i), n - 1)], msg))

    # 1) candidate entries, independent of position state: (entry candle, OB row, entry, far, mode)
    cands = []
    for r in P["M15"]["ob"].itertuples(index=False):
        st["obs"] += 1
        if not bool(r.liq_grab):
            st["no_grab"] += 1
            continue
        if REQUIRE_MSS and r.event_type != "MSS":
            st["not_mss"] += 1
            continue
        bull = r.direction == "bull"
        h_pips, entry, far, mode = poi_entry(r.low, r.high, bull, pip, rules)
        if entry is None:
            st["too_tall"] += 1
            note(r.known_idx, f"OB {r.direction} {r.low:.2f}-{r.high:.2f} not traded: {h_pips:.0f} pips tall")
            continue
        j0 = int(r.known_idx) + 1
        j1 = min(int(r.known_idx) + ENTRY_WINDOW, n - 1)
        if j0 > j1:
            continue
        seg = low[j0:j1 + 1] if bull else high[j0:j1 + 1]
        hit = np.where(seg <= entry)[0] if bull else np.where(seg >= entry)[0]
        if not len(hit):
            st["no_fill"] += 1
            continue
        j = j0 + int(hit[0])
        opp = (e_dir != r.direction) & (e_idx > int(r.break_idx)) & (e_idx < j)       # event against it first
        thru = close[j0:j] < far if bull else close[j0:j] > far                       # closed through the far edge
        if opp.any() or (len(thru) and thru.any()):
            st["cancelled"] += 1
            note(j, f"OB {r.direction} {r.low:.2f}-{r.high:.2f} cancelled before the entry touch")
            continue
        cands.append((j, r, entry, far, mode))

    # 2) walk the entries in time order with the one-position rule
    sig, busy = [], -1
    for j, r, entry, far, mode in sorted(cands, key=lambda c: (c[0], c[1].idx)):
        bull = r.direction == "bull"
        k = int(k1[j])
        if k < 0:
            continue
        if ALIGN_H1 and trend[k] != r.direction:
            st["h1_misaligned"] += 1
            note(j, f"OB {r.direction} skipped: H1 trend is {trend[k]}")
            continue
        if j <= busy:
            st["busy"] += 1
            note(j, f"OB {r.direction} skipped: a position is still open")
            continue
        tp, tp_swing = _target(liq, k, bull, entry)
        if tp != tp:
            st["no_target"] += 1
            note(j, f"OB {r.direction} skipped: no unswept H1 swing beyond {entry:.2f}")
            continue
        sl, dist = stop_loss(entry, far, bull, pip, rules)
        sl_pips, tp_pips = dist / pip, abs(tp - entry) / pip
        if tp_pips / sl_pips < MIN_RR:
            st["low_rr"] += 1
            note(j, f"OB {r.direction} skipped: RR {tp_pips / sl_pips:.2f} < {MIN_RR}")
            continue
        x, out = simulate(low, high, j, bull, sl, tp)
        busy = x if out else n
        st["trades"] += 1
        note(j, f"TRADE {r.direction} OB entry {entry:.2f} SL {sl:.2f} TP {tp:.2f} -> {out}")
        sig.append(dict(time=tm[j], idx=j, direction=r.direction, entry=entry, sl=sl, tp=tp,
                        sl_pips=sl_pips, tp_pips=tp_pips, rr=tp_pips / sl_pips, entry_mode=mode,
                        ob_idx=int(r.idx), ob_bottom=r.low, ob_top=r.high, ob_break_idx=int(r.break_idx),
                        liq_level=r.liq_level, h1_trend=trend[k], tp_swing_idx=tp_swing,
                        exit_idx=x, outcome=out))
    out = pd.DataFrame(sig)
    out.attrs["stats"] = st
    return out