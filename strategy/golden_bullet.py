"""
golden_bullet.py - liquidity sweep -> close beyond the sweeping candle -> first FVG on that leg -> limit order.

Short setup (a long is the mirror image):
  1. a candle sweeps a pivot high (LuxAlgo Liquidity Sweeps, structure/liquidity_sweeps.py). Call it S.
  2. one of the next BREAK_WINDOW candles closes below S's low (the dotted line the indicator draws). Call it B.
  3. the first bearish FVG (structure/fvg.py find_fvgs, raw) that starts at S or later, whose zone lies at or below
     S's low and whose third candle closes within the FVG_WINDOW candles after S. None: the setup is discarded.
  4. limit order at the FVG edge nearest to price (risk/rules.py poi_entry: half-way for tall zones), stop covering
     the whole zone (risk/rules.py stop_loss), take profit = the nearest swing low below the entry that is still
     untouched and gives at least MIN_RR; otherwise the next swing, and so on. No such swing: no trade.
The setup is cancelled (no trade) when, before the order fills, any of these happens:
     - price trades beyond S's extreme (above S's high for a short)
     - price reaches the take profit
     - a new sweep is signalled (CANCEL_ON_SWEEP: "any" side, "same" side only, or "off")
     - a swing is confirmed after S (project swing method, structure/swings.py, n = swing_n)
A candle that fills the order counts as a fill even if it also does one of the intrabar things above, and a sweep
or swing that only becomes known at that candle's close comes after the fill.
Setups are independent: trades may overlap. Everything uses only candles closed at the moment of the decision.

prepare(df) builds the inputs, scan(P, pair, rules=DEFAULT_RULES, log=None) returns one row per trade.
Pip size comes from the pair (PairConfig.pip_size), entry/stop/simulation rules from risk/rules.py.
"""
import numpy as np
import pandas as pd

from risk.rules import DEFAULT_RULES, poi_entry, stop_loss, simulate
from structure.fvg import find_fvgs
from structure.liquidity_sweeps import find_sweeps
from structure.myswings import find_swings

BREAK_WINDOW = 3        # candles after the sweep in which one must close beyond the sweeping candle's far end
FVG_WINDOW = 4          # candles after the sweep in which the FVG must be complete (its third candle)
RR = 3.0            # constant take profit
MIN_SL_PIPS = 10        # a tighter stop is widened to this
MAX_SL_PIPS = 30        # a setup needing a wider stop is not traded
CANCEL_ON_SWEEP = "any"     # a new sweep before the fill cancels the setup: "any" | "same" (same side) | "off"

TRADE_COLS = ["time", "idx", "direction", "entry", "sl", "tp", "sl_pips", "tp_pips", "rr", "kind", "entry_mode",
              "sweep_idx", "sweep_kind", "sweep_level", "sweep_level_idx", "break_idx",
              "fvg_c1", "fvg_c2", "fvg_c3", "fvg_bottom", "fvg_top", "fvg_pips", "placed_idx",
              "exit_idx", "outcome"]
CANCELS = ("extreme", "tp", "sweep", "swing")      # funnel keys are cancel_<name>


def prepare(df, fvg_min_atr=0.3, sweep_len=5, sweep_mode="wicks", swing_n=4):
    """Sweeps (LuxAlgo), raw FVGs and fractal swings (take-profit targets, cancel rule) of one candle table."""
    df = df.reset_index(drop=True)
    return dict(df=df,
                sweeps=find_sweeps(df, sweep_len, sweep_mode),
                fvg=find_fvgs(df, fvg_min_atr),
                sw=find_swings(df, swing_n))


def scan(P, pair, rules=DEFAULT_RULES, log=None):
    """P = prepare(df). Returns one row per trade (TRADE_COLS); .attrs["stats"] is the funnel.
    pair: PairConfig (pip_size). log: optional list that gets (time, message) notes."""
    pip = pair.pip_size
    df = P["df"]
    tm, hi, lo, cl = (df[c].to_numpy() for c in ("time", "high", "low", "close"))
    n = len(df)
    fv, sw, sp = P["fvg"], P["sw"], P["sweeps"]
    f_c1, f_c2, f_c3 = (fv[c].to_numpy(int) for c in ("c1", "c2", "c3"))
    f_bull = (fv["direction"] == "bull").to_numpy()
    f_bot, f_top = fv["bottom"].to_numpy(float), fv["top"].to_numpy(float)
    s_idx, s_conf = sw["idx"].to_numpy(int), sw["confirmed_idx"].to_numpy(int)
    x_idx, x_bull = sp["idx"].to_numpy(int), (sp["direction"] == "bull").to_numpy()

    st = dict(sweeps=0, no_break=0, no_fvg=0, fvg_too_tall=0, sl_too_wide=0, orders=0,
              **{f"cancel_{c}": 0 for c in CANCELS}, never_filled=0, trades=0)

    def note(i, msg):
        if log is not None:
            log.append((tm[min(int(i), n - 1)], msg))

    trades = []
    for r in sp.drop_duplicates(["idx", "direction"]).itertuples(index=False):   # one setup per candle and side
        s, bull = int(r.idx), r.direction == "bull"                 # bull: a low was swept -> long
        st["sweeps"] += 1
        tag = f"sweep {r.direction} on {s}"
        line = hi[s] if bull else lo[s]                             # far end of the sweeping candle
        b = next((j for j in range(s + 1, min(s + BREAK_WINDOW, n - 1) + 1)
                  if (cl[j] > line if bull else cl[j] < line)), None)
        if b is None:
            st["no_break"] += 1
            note(s, f"{tag}: no close beyond {line:.2f} in {BREAK_WINDOW} candles")
            continue
        ok = (f_bull == bull) & (f_c1 >= s) & (f_c3 >= b) & (f_c3 <= s + FVG_WINDOW)
        ok &= (f_bot >= hi[s]) if bull else (f_top <= lo[s])
        cand = np.flatnonzero(ok)
        if not len(cand):
            st["no_fvg"] += 1
            note(b, f"{tag}: no FVG within {FVG_WINDOW} candles")
            continue
        k = cand[np.lexsort((f_c1[cand], f_c3[cand]))[0]]           # first to complete
        c3, bottom, top = int(f_c3[k]), f_bot[k], f_top[k]
        h_pips, entry, far, mode = poi_entry(bottom, top, bull, pip, rules)
        if entry is None:
            st["fvg_too_tall"] += 1
            note(c3, f"{tag}: FVG {h_pips:.0f} pips tall (max {rules.max_poi_pips})")
            continue
        sl, dist = stop_loss(entry, far, bull, pip, rules)
        dist = max(dist, MIN_SL_PIPS * pip)
        if dist > MAX_SL_PIPS * pip + 1e-9:
            st["sl_too_wide"] += 1
            note(c3, f"{tag}: stop {dist / pip:.0f} pips (max {MAX_SL_PIPS})")
            continue
        sl = entry - dist if bull else entry + dist
        sl_pips = dist / pip

        tp = entry + RR * dist if bull else entry - RR * dist
        st["orders"] += 1

        # fill, and the first thing that cancels the setup (candle on which it is known)
        fill = np.flatnonzero(lo[c3 + 1:] <= entry if bull else hi[c3 + 1:] >= entry)
        f = c3 + 1 + int(fill[0]) if len(fill) else n               # n = never
        stop = {}
        after = lo[s + 1:] if bull else hi[s + 1:]
        hit = np.flatnonzero(after < lo[s] if bull else after > hi[s])
        if len(hit):
            stop["extreme"] = s + 1 + int(hit[0])
        hit = np.flatnonzero(hi[c3 + 1:] >= tp if bull else lo[c3 + 1:] <= tp)
        if len(hit):
            stop["tp"] = c3 + 1 + int(hit[0])
        if CANCEL_ON_SWEEP != "off":
            hit = np.flatnonzero((x_idx > s) & ((x_bull == bull) if CANCEL_ON_SWEEP == "same" else True))
            if len(hit):
                stop["sweep"] = int(x_idx[hit[0]])
        hit = s_conf[s_idx > s]
        if len(hit):
            stop["swing"] = int(hit.min())
        why, at = min(stop.items(), key=lambda kv: kv[1]) if stop else (None, n)
        if at < f:
            st[f"cancel_{why}"] += 1
            note(at, f"{tag}: order cancelled before the fill ({why})")
            continue
        if f >= n:
            st["never_filled"] += 1
            note(n - 1, f"{tag}: order never filled")
            continue

        x, out = simulate(lo, hi, f, bull, sl, tp)
        st["trades"] += 1
        note(f, f"{'long' if bull else 'short'} filled at {entry:.2f} ({tag}, FVG {int(f_c1[k])}-{c3})")
        trades.append(dict(time=tm[f], idx=f, direction="bull" if bull else "bear", entry=entry, sl=sl, tp=tp,
                           sl_pips=sl_pips, tp_pips=RR * sl_pips, rr=RR,
                           kind="FVG", entry_mode=mode, sweep_idx=s, sweep_kind=r.kind, sweep_level=r.level,
                           sweep_level_idx=int(r.level_idx), break_idx=int(b), fvg_c1=int(f_c1[k]),
                           fvg_c2=int(f_c2[k]), fvg_c3=c3, fvg_bottom=bottom, fvg_top=top, fvg_pips=h_pips,
                           placed_idx=c3, exit_idx=x, outcome=out))

    out = pd.DataFrame(trades, columns=TRADE_COLS).sort_values("idx", kind="stable").reset_index(drop=True)
    out.attrs["stats"] = st
    return out