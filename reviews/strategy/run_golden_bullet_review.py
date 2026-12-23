"""
Review of strategy/golden_bullet.py (liquidity sweep -> close beyond -> first FVG -> limit order) on XAUUSD M15:
self-checks, funnel and statistics, one chart per trade (sampled), drawn with tools/plot.py.

Run from the project root:
    py -m reviews.strategy.run_golden_bullet_review                  (M15, 365 days, sweep mode "wicks")
    py -m reviews.strategy.run_golden_bullet_review --days 730 --mode both
Offline, on a candle CSV (columns time, open, high, low, close):
    py -m reviews.strategy.run_golden_bullet_review --csv candles.csv --pip 0.1

Charts go to logs/golden_bullet/ (trade_01.png ...). Sweeps are drawn the way the LuxAlgo indicator draws them:
a box from the swept level to the sweeping candle's extreme (red = a high was swept, green = a low), a thick line on
the sweeping candle, a dotted line (dashed for retests) from the swept pivot, and a short dotted line over the next
3 candles at the sweeping candle's far end. Every sweep in the window is drawn, not only the one that started the
trade. The FVG box runs from its first candle to the fill; the position box (green = take-profit side, red = stop
side) from the fill to the exit; black marks are the fractal swings (the take profit is one of them).
"""
import argparse
import glob
import os
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from risk.rules import DEFAULT_RULES, poi_entry, stop_loss, simulate
from strategy import golden_bullet as gb
from structure.liquidity_sweeps import find_sweeps, MAX_AGE, MODES, PIVOT_STRICT
from structure.swings import find_swings
from tools.plot import plot_structure

PAIR = "XAUUSD"
TF = "M15"
DAYS = 1041
MODE = "wicks"
CHARTS = 20             # trades drawn, evenly spaced across the history
BEFORE = 15             # candles shown before the sweep
AFTER = 15              # candles shown after the exit
OPEN_SHOW = 40          # candles drawn after the fill for a trade still open at the end of the data
CUTS = 6                # truncation points for the no-lookahead tests
OUTDIR = "logs/golden_bullet"
BULL_COL, BEAR_COL = "#089981", "#f23645"      # the indicator's colours


# ---------------------------------------------------------------- data
def load_mt5(days):
    from broker.mt5 import MT5Broker
    from config.settings import load_settings
    from data.loader import fetch_tf

    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        df = fetch_tf(broker, pair.broker_symbol, TF, end - timedelta(days=days), end)
    finally:
        broker.disconnect()
    return df.iloc[:-1].reset_index(drop=True), pair      # last candle may still be forming


def load_csv(path, pip):
    return pd.read_csv(path, parse_dates=["time"]).reset_index(drop=True), types.SimpleNamespace(pip_size=pip)


# ---------------------------------------------------------------- checks: the sweep indicator
def reference_pivots(df, length):
    """Pivots written as a plain loop over windows. Returns (idx, kind, price) tuples."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    out = []
    for i in range(length, len(df) - length):
        wh, wl = h[i - length:i + length + 1], l[i - length:i + length + 1]
        if h[i] == wh.max() and (not PIVOT_STRICT or (wh == h[i]).sum() == 1):
            out.append((i, "high", float(h[i])))
        if l[i] == wl.min() and (not PIVOT_STRICT or (wl == l[i]).sum() == 1):
            out.append((i, "low", float(l[i])))
    return out


def reference_sweeps(df, length, mode):
    """The indicator written a second way: each level followed on its own from the candle it appears,
    instead of all levels bar by bar. Returns a set of (idx, direction, kind, level_idx)."""
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    n = len(df)
    ow, oo = mode == "wicks", mode == "retest"
    out = set()
    for i, kind, p in reference_pivots(df, length):
        top = kind == "high"
        brk = wic = False
        for t in range(i + length, min(n, i + MAX_AGE + 2)):
            pierce = (h[t] > p) if top else (l[t] < p)               # wick through the level
            beyond = (c[t] > p) if top else (c[t] < p)               # close beyond the level
            back = (c[t] < p) if top else (c[t] > p)                 # close on the original side
            if not brk:
                if beyond:
                    if ow:
                        break                                        # mitigated
                    brk = True
                if not oo and not wic and pierce and back:
                    out.add((t, "bear" if top else "bull", "wick", i))
                    wic = True
            else:
                if back:
                    break                                            # mitigated (also ends the level)
                opp = (l[t] < p) if top else (h[t] > p)              # wick back through the level
                if not ow and opp and beyond:
                    out.add((t, "bull" if top else "bear", "retest", i))
                    break                                            # taken
    return out


def sweep_checks(df, length):
    res = []
    for mode in MODES:
        got = find_sweeps(df, length, mode)
        mine = set(zip(got["idx"].astype(int), got["direction"], got["kind"], got["level_idx"].astype(int)))
        ref = reference_sweeps(df, length, mode)
        res.append((f"mode {mode}: same sweeps as the per-level re-write ({len(mine)} vs {len(ref)})",
                    mine == ref and len(got) == len(ref)))
    got = find_sweeps(df, length, "both")
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    ok = True
    for r in got.itertuples(index=False):
        t, p = int(r.idx), r.level
        if r.kind == "wick":
            ok &= (h[t] > p and c[t] < p) if r.direction == "bear" else (l[t] < p and c[t] > p)
        else:
            ok &= (l[t] < p and c[t] > p) if r.direction == "bull" else (h[t] > p and c[t] < p)
        ok &= t >= r.level_idx + length                              # level was already confirmed
    res.append(("every sweep: wick through the level, close back, and the level was already confirmed", bool(ok)))
    cuts_ok = True
    for cut in np.linspace(len(df) * 0.3, len(df) - 1, CUTS).astype(int):
        part = find_sweeps(df.iloc[:cut + 1], length, "both")
        full = got[got["idx"] <= cut].reset_index(drop=True)
        cuts_ok &= part.equals(full)
    res.append((f"sweeps: no lookahead ({CUTS} cuts, truncated run == full run)", bool(cuts_ok)))
    return res


# ---------------------------------------------------------------- checks: the strategy
def reference_trades(df, P, pair, rules):
    """The strategy written a second way: a candle-by-candle state machine per sweep instead of whole-array
    lookups. Returns a set of (fill idx, direction, entry, sl, tp)."""
    pip = pair.pip_size
    hi, lo, cl = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    n = len(df)
    fv = {int(r.c1): r for r in P["fvg"].itertuples(index=False)}            # FVG by its first candle
    sw = list(P["sw"].itertuples(index=False))
    sweeps = list(P["sweeps"].itertuples(index=False))
    sweep_at, swing_at = {}, {}                                     # candle on which a sweep / swing becomes known
    for q in sweeps:
        sweep_at.setdefault(int(q.idx), []).append(q.direction)
    for w in sw:
        swing_at.setdefault(int(w.confirmed_idx), []).append(int(w.idx))
    seen, out = set(), set()
    for r in sweeps:
        if (r.idx, r.direction) in seen:
            continue
        seen.add((r.idx, r.direction))
        s, bull = int(r.idx), r.direction == "bull"
        b = order = None
        for j in range(s + 1, n):
            # 1. an order that exists: fill first, then intrabar cancels, then the close-based ones
            if order is not None:
                e, tp = order["entry"], order["tp"]
                if (lo[j] <= e) if bull else (hi[j] >= e):
                    out.add((j, "bull" if bull else "bear", e, order["sl"], tp))
                    break
                if ((hi[j] > hi[s]) if not bull else (lo[j] < lo[s])) or ((hi[j] >= tp) if bull else (lo[j] <= tp)):
                    break
            elif (hi[j] > hi[s]) if not bull else (lo[j] < lo[s]):
                break                                                    # price beyond the sweeping end
            if gb.CANCEL_ON_SWEEP != "off" and any(gb.CANCEL_ON_SWEEP == "any" or d == r.direction
                                                   for d in sweep_at.get(j, ())):
                break                                                    # a new sweep
            if any(i > s for i in swing_at.get(j, ())):
                break                                                    # a new swing
            if order is not None:
                continue
            # 2. before the order: the close beyond, then the FVG that completes on this candle
            if b is None:
                if j > s + gb.BREAK_WINDOW:
                    break
                if (cl[j] > hi[s]) if bull else (cl[j] < lo[s]):
                    b = j
            if b is None:
                continue
            if j > s + gb.FVG_WINDOW:
                break
            q = fv.get(j - 2)
            if q is None or q.c1 < s or (q.direction == "bull") != bull:
                continue
            if (q.bottom < hi[s]) if bull else (q.top > lo[s]):
                continue
            hp, e, far, md = poi_entry(q.bottom, q.top, bull, pip, rules)
            if e is None:
                break
            sl, dist = stop_loss(e, far, bull, pip, rules)
            tp = None
            for w in sorted((w for w in sw if w.confirmed_idx <= j and (w.kind == "high") == bull
                             and ((w.price > e) if bull else (w.price < e))),
                            key=lambda w: abs(w.price - e)):
                since = hi[w.idx + 1:j + 1] if bull else lo[w.idx + 1:j + 1]
                if len(since) and ((since.max() >= w.price) if bull else (since.min() <= w.price)):
                    continue
                if abs(w.price - e) / dist >= gb.MIN_RR - 1e-9:
                    tp = float(w.price)
                    break
            if tp is None:
                break
            order = dict(entry=e, sl=sl, tp=tp)
    return out


def trade_checks(df, P, trades, pair, rules, mode):
    pip = pair.pip_size
    hi, lo, cl = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    ref = reference_sweeps(df, 5, mode)
    fv, sw = P["fvg"], P["sw"]
    sweeps = P["sweeps"]
    bad = {k: 0 for k in ("sweep", "break", "fvg", "first_fvg", "entry", "stop", "tp", "rr", "nearer_tp", "fill",
                          "cancel", "exit")}
    for t in trades.itertuples(index=False):
        bull = t.direction == "bull"
        s, b, c1, c3, f = t.sweep_idx, t.break_idx, t.fvg_c1, t.fvg_c3, t.idx
        if (s, "bull" if bull else "bear", t.sweep_kind, t.sweep_level_idx) not in ref:
            bad["sweep"] += 1
        line = hi[s] if bull else lo[s]
        first = next((j for j in range(s + 1, s + gb.BREAK_WINDOW + 1) if (cl[j] > line if bull else cl[j] < line)), None)
        if first != b:
            bad["break"] += 1
        if bull:
            geo = lo[c3] > hi[c1] and t.fvg_bottom == hi[c1] and t.fvg_top == lo[c3] and t.fvg_bottom >= hi[s]
        else:
            geo = hi[c3] < lo[c1] and t.fvg_bottom == hi[c3] and t.fvg_top == lo[c1] and t.fvg_top <= lo[s]
        if not (geo and c1 >= s and c3 == c1 + 2 and b <= c3 <= s + gb.FVG_WINDOW):
            bad["fvg"] += 1
        want = "bull" if bull else "bear"
        for q in fv.itertuples(index=False):                         # first qualifying FVG, plain loop
            if q.direction != want or q.c1 < s or q.c3 < b or q.c3 > s + gb.FVG_WINDOW:
                continue
            if (q.bottom < hi[s]) if bull else (q.top > lo[s]):
                continue
            if (q.c1, q.c3) != (c1, c3):
                bad["first_fvg"] += 1
            break
        hp, e, far, md = poi_entry(t.fvg_bottom, t.fvg_top, bull, pip, rules)
        if e is None or abs(e - t.entry) > 1e-9 or md != t.entry_mode:
            bad["entry"] += 1
        sl, dist = stop_loss(t.entry, far, bull, pip, rules)
        steps = dist / (rules.sl_step_pips * pip)
        if abs(sl - t.sl) > 1e-9 or abs(steps - round(steps)) > 1e-6 or ((t.sl > far) if bull else (t.sl < far)) \
                or abs(t.sl_pips - dist / pip) > 1e-6:
            bad["stop"] += 1
        q = sw[(sw["idx"] == t.tp_swing_idx) & (sw["kind"] == ("high" if bull else "low"))]
        tp_ok = len(q) == 1 and abs(q["price"].iat[0] - t.tp) < 1e-9 and q["confirmed_idx"].iat[0] <= c3
        tp_ok = tp_ok and ((t.tp > t.entry) if bull else (t.tp < t.entry))
        tp_ok = tp_ok and ((hi[int(t.tp_swing_idx) + 1:c3 + 1].max() < t.tp) if bull
                           else (lo[int(t.tp_swing_idx) + 1:c3 + 1].min() > t.tp))
        if not tp_ok:
            bad["tp"] += 1
        if t.rr < gb.MIN_RR - 1e-9 or abs(t.rr - t.tp_pips / t.sl_pips) > 1e-9:
            bad["rr"] += 1
        near = sw[(sw["kind"] == ("high" if bull else "low")) & (sw["confirmed_idx"] <= c3)]
        for r in near.itertuples(index=False):
            if ((r.price <= t.entry) if bull else (r.price >= t.entry)) or not ((r.price < t.tp) if bull else (r.price > t.tp)):
                continue
            touched = (hi[r.idx + 1:c3 + 1].max() >= r.price) if bull else (lo[r.idx + 1:c3 + 1].min() <= r.price)
            if not touched and abs(r.price - t.entry) / dist >= gb.MIN_RR - 1e-9:
                bad["nearer_tp"] += 1
        reach = (lo[c3 + 1:f + 1] <= t.entry) if bull else (hi[c3 + 1:f + 1] >= t.entry)
        if not (reach[-1] and not reach[:-1].any()):
            bad["fill"] += 1
        # nothing that cancels the setup happened before the fill
        gone = (lo[s + 1:f] < lo[s]).any() if bull else (hi[s + 1:f] > hi[s]).any()
        tp_hit = (hi[c3 + 1:f] >= t.tp).any() if bull else (lo[c3 + 1:f] <= t.tp).any()
        new_sweep = False
        if gb.CANCEL_ON_SWEEP != "off":
            m = (sweeps["idx"] > s) & (sweeps["idx"] < f)
            if gb.CANCEL_ON_SWEEP == "same":
                m &= (sweeps["direction"] == t.direction)
            new_sweep = bool(m.any())
        new_swing = bool(((sw["idx"] > s) & (sw["confirmed_idx"] < f)).any())
        if gone or tp_hit or new_sweep or new_swing:
            bad["cancel"] += 1
        x, out = simulate(lo, hi, f, bull, t.sl, t.tp)
        if x != t.exit_idx or (out or None) != (t.outcome or None):
            bad["exit"] += 1
    label = {
        "sweep": "every trade starts from a real indicator sweep",
        "break": "break candle = first close beyond the sweeping candle's far end within the window",
        "fvg": f"FVG geometry, after the sweep, complete within {gb.FVG_WINDOW} candles of it",
        "first_fvg": "it is the first qualifying FVG",
        "entry": "entry and mode equal poi_entry of the FVG",
        "stop": "stop equals stop_loss: beyond the far edge, whole 5-pip steps",
        "tp": "take profit is a confirmed, untouched swing on the right side",
        "rr": f"RR is at least {gb.MIN_RR:g}",
        "nearer_tp": "no nearer untouched swing pays the minimum RR",
        "fill": "fill is the first candle after the order that reaches the entry",
        "cancel": "no cancel reason before the fill (sweep extreme, TP, new sweep, new swing)",
        "exit": "exit equals risk.rules.simulate",
    }
    res = [(label[k], bad[k] == 0) for k in label]
    got = set(zip(trades["idx"], trades["direction"], trades["entry"], trades["sl"], trades["tp"]))
    ref_t = reference_trades(df, P, pair, rules)
    res.append((f"same trades as the candle-by-candle re-write ({len(got)} vs {len(ref_t)})", got == ref_t))
    return res, bad


def lookahead_check(df, pair, rules, mode, full):
    keys = ["idx", "direction", "entry", "sl", "tp"]
    ok = True
    for cut in np.linspace(len(df) * 0.3, len(df) - 1, CUTS).astype(int):
        part = gb.scan(gb.prepare(df.iloc[:cut + 1], sweep_mode=mode), pair, rules)
        want = full[full["idx"] <= cut][keys].reset_index(drop=True)
        ok &= part[keys].reset_index(drop=True).equals(want)
    return (f"trades: no lookahead ({CUTS} cuts, truncated run == full run up to the cut)", bool(ok))


# ---------------------------------------------------------------- statistics
def summarize(trades, st):
    print("\nFunnel (one setup per sweeping candle and side)")
    rows = [("sweeps", "sweeps"), ("no_break", "no close beyond the sweeping candle in time"),
            ("no_fvg", f"no FVG within {gb.FVG_WINDOW} candles"), ("fvg_too_tall", "FVG taller than the maximum"),
            ("no_tp", "no swing pays the minimum RR"), ("orders", "orders placed"),
            ("cancel_extreme", "cancelled: price beyond the sweep's extreme"), ("cancel_tp", "cancelled: TP before entry"),
            ("cancel_sweep", "cancelled: new sweep"), ("cancel_swing", "cancelled: new swing"),
            ("never_filled", "never filled"), ("trades", "trades")]
    for k, label in rows:
        print(f"  {label:48} {st[k]}")
    if trades.empty:
        print("\nno trades")
        return
    closed = trades[trades["outcome"].notna()]
    r_each = np.where(closed["outcome"] == "TP", closed["rr"], -1.0)
    print("\nTrades (setups are independent, so trades may overlap)")
    print(f"  total {len(trades)}  (long {int((trades.direction == 'bull').sum())}, short {int((trades.direction == 'bear').sum())})"
          f"  | outcomes {trades['outcome'].value_counts(dropna=False).to_dict()}")
    if len(closed):
        print(f"  win rate {100 * (closed['outcome'] == 'TP').mean():.0f}%  | expectancy {r_each.mean():+.2f} R per closed trade"
              f"  | total {r_each.sum():+.1f} R")
    print(f"  stop {trades.sl_pips.median():.0f} pips, target {trades.tp_pips.median():.0f} pips, RR median {trades.rr.median():.1f}"
          f"  | FVG {trades.fvg_pips.median():.0f} pips")
    print(f"  candles from the sweep to the fill: median {(trades.idx - trades.sweep_idx).median():.0f}"
          f"  | entry modes {trades.entry_mode.value_counts().to_dict()}  | sweep kind {trades.sweep_kind.value_counts().to_dict()}")
    for d, g in trades.groupby("direction"):
        c = g[g["outcome"].notna()]
        if len(c):
            r = np.where(c["outcome"] == "TP", c["rr"], -1.0)
            print(f"  {'long ' if d == 'bull' else 'short'} {len(g):4} trades, win {100 * (c['outcome'] == 'TP').mean():.0f}%, {r.mean():+.2f} R each")


# ---------------------------------------------------------------- charts (tools/plot.py)
def sweep_graphics(df, sweeps, a, z):
    """Boxes and lines for every sweep whose box or lines touch candles [a, z), in the indicator's style."""
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    boxes, lines = [], []
    for r in sweeps.itertuples(index=False):
        s = int(r.idx)
        if s + 3 < a or r.level_idx >= z or s - 1 >= z:
            continue
        bear = r.direction == "bear"
        col = BEAR_COL if bear else BULL_COL
        ext, far = (hi[s], lo[s]) if bear else (lo[s], hi[s])       # extreme swept to / far end of the candle
        boxes.append(dict(x0=s - 1, x1=s + 1, bottom=min(r.level, ext), top=max(r.level, ext), label="",
                          color=col, alpha=0.25, lw=0))
        lines.append(dict(x0=s, x1=s, y0=r.level, y1=ext, color=col, lw=3))                       # thick line on the candle
        lines.append(dict(x0=r.level_idx, x1=s, y0=r.level, y1=r.level, color=col, lw=1,
                          ls=":" if r.kind == "wick" else "--"))                                  # from the swept pivot
        lines.append(dict(x0=s, x1=s + 3, y0=far, y1=far, color=col, lw=1.2, ls=":"))             # the 3-candle line
    return boxes, lines


def make_charts(df, P, trades, pair):
    os.makedirs(OUTDIR, exist_ok=True)
    for old in glob.glob(os.path.join(OUTDIR, "trade_*.png")):
        os.remove(old)
    if trades.empty:
        return 0
    n = len(df)
    no_events = pd.DataFrame(columns=["idx", "broken_idx", "level", "type"])
    pick = np.unique(np.linspace(0, len(trades) - 1, min(CHARTS, len(trades))).astype(int))
    for k, row in enumerate(pick, 1):
        t = trades.iloc[row]
        bull = t.direction == "bull"
        closed = isinstance(t.outcome, str)
        end_x = t.exit_idx if closed else min(n - 1, t.idx + OPEN_SHOW)
        a, z = max(0, int(t.sweep_idx) - BEFORE), min(n, int(end_x) + AFTER)
        boxes, lines = sweep_graphics(df, P["sweeps"], a, z)
        boxes.append(dict(x0=t.fvg_c1, x1=t.idx, bottom=t.fvg_bottom, top=t.fvg_top, label="FVG",
                          color="#2e7d32" if bull else "#c62828"))
        pos = [dict(x0=t.idx, x1=end_x, entry=t.entry, sl=t.sl, tp=t.tp, sl_pips=t.sl_pips, tp_pips=t.tp_pips,
                    outcome=t.outcome if closed else None)]
        title = (f"{PAIR} {TF} golden_bullet #{row + 1}: {'LONG' if bull else 'SHORT'} {t.sweep_kind} sweep, "
                 f"RR {t.rr:.1f}, {t.outcome if closed else 'open'}  ({t.time:%Y-%m-%d %H:%M})")
        plot_structure(df, P["sw"], no_events, None, a, z, os.path.join(OUTDIR, f"trade_{k:02d}.png"), title,
                       highlights=boxes, positions=pos, lines=lines)
    return len(pick)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="candle CSV instead of MT5 (columns time, open, high, low, close)")
    ap.add_argument("--pip", type=float, default=0.1, help="pip size, only used with --csv")
    ap.add_argument("--days", type=int, default=DAYS, help="history length when reading from MT5")
    ap.add_argument("--mode", default=MODE, choices=MODES, help="LuxAlgo detection mode")
    args = ap.parse_args()

    df, pair = load_csv(args.csv, args.pip) if args.csv else load_mt5(args.days)
    rules = DEFAULT_RULES
    days = (df["time"].iat[-1] - df["time"].iat[0]).total_seconds() / 86400
    print(f"golden_bullet review: {PAIR} {TF}, {len(df)} candles, {df['time'].iat[0]:%Y-%m-%d} to "
          f"{df['time'].iat[-1]:%Y-%m-%d} ({days:.0f} days), pip size {pair.pip_size}, sweep mode {args.mode}")

    P = gb.prepare(df, sweep_mode=args.mode)
    trades = gb.scan(P, pair, rules)

    print("\nChecks: the sweep indicator")
    for name, ok in sweep_checks(df, 5):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("\nChecks: the strategy")
    tc, bad = trade_checks(df, P, trades, pair, rules, args.mode)
    tc.append(lookahead_check(df, pair, rules, args.mode, trades))
    for name, ok in tc:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if any(v for v in bad.values()):
        print("  failures per check:", {k: v for k, v in bad.items() if v})

    summarize(trades, trades.attrs["stats"])
    k = make_charts(df, P, trades, pair)
    print(f"\n{k} charts saved to {OUTDIR}/ (trade_01.png ...)")
    if not trades.empty:
        out = os.path.join(OUTDIR, "trades.csv")
        trades.to_csv(out, index=False)
        print(f"trade table saved to {out}")


if __name__ == "__main__":
    main()