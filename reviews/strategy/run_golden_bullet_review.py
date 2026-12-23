"""
Review of strategy/golden_bullet.py (liquidity sweep -> close beyond -> first FVG -> limit order) on XAUUSD M15:
funnel and statistics, one chart per trade (sampled), drawn with tools/plot.py.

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
side) from the fill to the exit; black marks are the fractal swings.
"""
import argparse
import glob
import os
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from risk.rules import DEFAULT_RULES
from strategy import golden_bullet as gb
from structure.liquidity_sweeps import MODES
from tools.plot import plot_structure

PAIR = "EURUSD"
TF = "M15"
DAYS = 1041
MODE = "wicks"
CHARTS = 20             # trades drawn, evenly spaced across the history
BEFORE = 15             # candles shown before the sweep
AFTER = 15              # candles shown after the exit
OPEN_SHOW = 40          # candles drawn after the fill for a trade still open at the end of the data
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


# ---------------------------------------------------------------- statistics
def summarize(trades, st):
    print("\nFunnel (one setup per sweeping candle and side)")
    rows = [("sweeps", "sweeps"), ("no_break", "no close beyond the sweeping candle in time"),
            ("no_fvg", f"no FVG within {gb.FVG_WINDOW} candles"), ("fvg_too_tall", "FVG taller than the maximum"),
            ("sl_too_wide", "stop wider than the maximum"),
            ("orders", "orders placed"),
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

    summarize(trades, trades.attrs["stats"])
    k = make_charts(df, P, trades, pair)
    print(f"\n{k} charts saved to {OUTDIR}/ (trade_01.png ...)")
    if not trades.empty:
        out = os.path.join(OUTDIR, "trades.csv")
        trades.to_csv(out, index=False)
        print(f"trade table saved to {out}")


if __name__ == "__main__":
    main()