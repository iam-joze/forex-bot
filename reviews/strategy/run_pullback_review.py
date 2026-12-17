"""
Review of strategy/pullback.py: funnel, trade statistics and charts.
    py -m reviews.strategy.run_pullback_review
Charts (H1 + M5 per trade) and trades.csv go to logs/pullback/.
"""
import glob
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from data.loader import fetch_tf
from strategy.pullback import prepare, scan
from tools.plot import plot_structure

PAIR = "EURUSD"
HTF, LTF = "H4", "M15"
DAYS = {HTF: 700, LTF: 600}
MAX_CHARTS = 30                  # trades charted, spread evenly over the history
OUTDIR = "logs/pullback"


def load():
    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        raw = {}
        for tf, days in DAYS.items():
            df = fetch_tf(broker, pair.broker_symbol, tf, end - timedelta(days=days), end)
            raw[tf] = df.iloc[:-1].reset_index(drop=True)       # last candle may still be forming
    finally:
        broker.disconnect()
    return raw, pair


def chart(H, M, s, r, name):
    setup = s.attrs["setups"][r.setup]
    e = setup["event"]
    h1, m5 = H["df"], M["df"]
    th, tm = h1["time"].to_numpy(), m5["time"].to_numpy()
    h_at = lambda t: max(int(np.searchsorted(th, t, side="right")) - 1, 0)
    lo, hi = setup["fib_lo"], setup["fib_hi"]
    mid = (lo + hi) / 2
    title = f"{PAIR} {r.direction} | {e.type} | {r.outcome if isinstance(r.outcome, str) else 'open'}"

    def bands(x_end):
        return [dict(x0=p["idx"], x1=x_end, bottom=p["bottom"], top=p["top"],
                     label=f"H1 {p['kind']}", color="#ef6c00", alpha=0.2) for p in setup["pois"]]

    def fib(x0, x1, x_end):
        flat = [dict(x0=x0, x1=x_end, y0=v, y1=v, ls=ls) for v, ls in ((lo, "-"), (mid, "--"), (hi, "-"))]
        return [dict(x0=x0, x1=x1, y0=lo, y1=hi)] + flat

    # H1: the expansion, its fib and the POI bands
    entry_h = h_at(r.time)
    start = max(0, int(setup["lo_idx"]) - 40)
    end = min(len(h1), max(entry_h + 30, start + 120))
    plot_structure(h1, H["marks"], H["ev"], None, start, end, f"{OUTDIR}/{name}_H1.png", title + " | H1",
                   highlights=bands(entry_h + 10),
                   lines=fib(int(setup["lo_idx"]), setup["top_idx"], entry_h + 10),
                   vlines=[(entry_h, "entry", "#1976d2")])

    # M5: MSS, entry FVG and the position
    i, x = int(r.idx), int(r.exit_idx)
    start = max(0, int(r.mss_idx) - 90)
    end = min(len(m5), max(min(x + 15, i + 150), start + 160))
    box = dict(x0=int(r.fvg_c1), x1=i + 1, bottom=min(r.fvg_bottom, r.fvg_top),
               top=max(r.fvg_bottom, r.fvg_top), label="M5 FVG", color="#1976d2")
    pos = dict(x0=i, x1=max(x, i + 3), entry=r.entry, sl=r.sl, tp=r.tp, sl_pips=r.sl_pips,
               tp_pips=r.tp_pips, outcome=r.outcome if isinstance(r.outcome, str) else None)
    band = [dict(x0=start, x1=i + 1, bottom=p["bottom"], top=p["top"], label=f"H1 {p['kind']}",
                 color="#ef6c00", alpha=0.15)
            for p in setup["pois"] if p["kind"] == r.poi_kind and p["idx"] == r.poi_idx]
    plot_structure(m5, M["marks"], M["ev"], None, start, end, f"{OUTDIR}/{name}_M5.png", title + " | M5",
                   highlights=band + [box], positions=[pos], vlines=[(int(r.mss_idx), "MSS", "#6a1b9a")])


def main():
    raw, pair = load()
    H, M = prepare(raw[HTF]), prepare(raw[LTF])
    s = scan(H, M, pair)
    print("funnel:", s.attrs["stats"])
    if s.empty:
        raise SystemExit("no trades")

    done = s[s.outcome.notna()]
    print(f"trades: {len(s)} | {s.direction.value_counts().to_dict()} | {s.outcome.value_counts(dropna=False).to_dict()}")
    if len(done):
        print(f"win rate {(done.r > 0).mean():.1%} | expectancy {done.r.mean():.2f} R | total {done.r.sum():.1f} R")

    os.makedirs(OUTDIR, exist_ok=True)
    for old in glob.glob(f"{OUTDIR}/*.png"):
        os.remove(old)
    s.to_csv(f"{OUTDIR}/trades.csv", index=False)
    pick = np.unique(np.linspace(0, len(s) - 1, min(len(s), MAX_CHARTS)).round().astype(int))
    for k in pick:
        r = s.iloc[k]
        out = r.outcome if isinstance(r.outcome, str) else "open"
        chart(H, M, s, r, f"{k + 1:03d}_{r.direction}_{out}_{pd.Timestamp(r.time):%Y%m%d_%H%M}")
    print(f"{len(pick)} trades charted in {OUTDIR}/")
    if len(s) < 20:
        print("fewer than 20 trades exist: raise DAYS")


if __name__ == "__main__":
    main()