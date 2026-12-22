"""
Review of strategy/pullback.py: funnel, trade statistics and charts, for every pair in TF_PAIRS.
    py -m reviews.strategy.run_pullback_review
Charts and trades.csv go to logs/pullback/<htf>_<ltf>/, plus logs/pullback/trades_all.csv.
"""
import glob
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from strategy.pullback import prepare, scan
from tools.plot import plot_structure

PAIR = "EURUSD"
DAYS = {"H1": 347, "M5": 347, "H4": 1041, "M15": 1041}
TF_PAIRS = [("H1", "M5"), ("H4", "M15")]      # higher / lower timeframe, run side by side
MAX_CHARTS = 30                  # trades charted per pair, spread evenly over the history
OUTDIR = "logs/pullback"


def load():
    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        raw = {}
        for tf, days in DAYS.items():
            df = broker.get_candles_range(pair.broker_symbol, tf, end - timedelta(days=days), end)
            raw[tf] = df.iloc[:-1].reset_index(drop=True)       # last candle may still be forming
    finally:
        broker.disconnect()
    return raw, pair


def chart(H, M, s, r, name, htf, ltf, outdir):
    setup = s.attrs["setups"][r.setup]
    e = setup["event"]
    h1, m5 = H["df"], M["df"]
    th, tm = h1["time"].to_numpy(), m5["time"].to_numpy()
    h_at = lambda t: max(int(np.searchsorted(th, t, side="right")) - 1, 0)
    m_at = lambda t: int(np.searchsorted(tm, t))
    lo, hi = setup["fib_lo"], setup["fib_hi"]
    mid = (lo + hi) / 2
    title = f"{PAIR} {htf}/{ltf} {r.direction} | {e.type} | {r.outcome if isinstance(r.outcome, str) else 'open'}"

    def bands(x_of, x_end):
        return [dict(x0=x_of(p["idx"]), x1=x_end, bottom=p["bottom"], top=p["top"],
                     label=f"{htf} {p['kind']}", color="#ef6c00", alpha=0.2) for p in setup["pois"]]

    def fib(x0, x1, x_end):
        flat = [dict(x0=x0, x1=x_end, y0=v, y1=v, ls=ls) for v, ls in ((lo, "-"), (mid, "--"), (hi, "-"))]
        return [dict(x0=x0, x1=x1, y0=lo, y1=hi)] + flat

    # higher timeframe: the expansion, its fib and the POI bands
    entry_h = h_at(r.time)
    start = max(0, int(setup["lo_idx"]) - 40)
    end = min(len(h1), max(entry_h + 30, start + 120))
    plot_structure(h1, H["marks"], H["ev"], None, start, end, f"{outdir}/{name}_{htf}.png", title + f" | {htf}",
                   highlights=bands(lambda i: i, entry_h + 10),
                   lines=fib(int(setup["lo_idx"]), setup["top_idx"], entry_h + 10),
                   vlines=[(entry_h, "entry", "#1976d2")])

    # lower timeframe: MSS, entry FVG and the position
    i, x = int(r.idx), int(r.exit_idx)
    touch = int(r.touch_idx)
    start = max(0, min(int(r.mss_idx) - 90, touch - 20))
    end = min(len(m5), max(min(x + 15, i + 150), start + 160))
    box = dict(x0=int(r.fvg_c1), x1=i + 1, bottom=r.fvg_bottom, top=r.fvg_top,
               label=f"{ltf} FVG", color="#1976d2")
    band = dict(x0=start, x1=i + 1, bottom=r.poi_bottom, top=r.poi_top, label=f"{htf} {r.poi_kind}",
                color="#ef6c00", alpha=0.15)
    pos = dict(x0=i, x1=max(x, i + 3), entry=r.entry, sl=r.sl, tp=r.tp, sl_pips=r.sl_pips,
               tp_pips=r.tp_pips, outcome=r.outcome if isinstance(r.outcome, str) else None)
    plot_structure(m5, M["marks"], M["ev"], None, start, end, f"{outdir}/{name}_{ltf}.png", title + f" | {ltf}",
                   highlights=[band, box], positions=[pos],
                   vlines=[(touch, "POI touch", "#ef6c00"), (int(r.mss_idx), "MSS", "#6a1b9a")])


def report(label, s):
    print(f"[{label}] trades: {len(s)} | {s.direction.value_counts().to_dict()} | {s.outcome.value_counts(dropna=False).to_dict()}")
    done = s[s.outcome.notna()]
    if len(done):
        print(f"[{label}] win rate {(done.r > 0).mean():.1%} | expectancy {done.r.mean():.2f} R | total {done.r.sum():.1f} R")


def main():
    raw, pair = load()
    for tf in ("M5", "M15"):
        print(f"{tf} spread (pips):")
        print((raw[tf]["spread"] / 10).describe())   # 10 points = 1 pip on 5-digit EURUSD
    os.makedirs(OUTDIR, exist_ok=True)
    all_trades = []
    for htf, ltf in TF_PAIRS:
        label, outdir = f"{htf}/{ltf}", f"{OUTDIR}/{htf}_{ltf}"
        H, M = prepare(raw[htf]), prepare(raw[ltf])
        s = scan(H, M, pair)
        print(f"[{label}] funnel:", s.attrs["stats"])
        os.makedirs(outdir, exist_ok=True)
        for old in glob.glob(f"{outdir}/*.png"):
            os.remove(old)
        if s.empty:
            print(f"[{label}] no trades")
            continue
        report(label, s)
        s.assign(tf=label).to_csv(f"{outdir}/trades.csv", index=False)
        all_trades.append(s.assign(tf=label))
        pick = np.unique(np.linspace(0, len(s) - 1, min(len(s), MAX_CHARTS)).round().astype(int))
        for k in pick:
            r = s.iloc[k]
            out = r.outcome if isinstance(r.outcome, str) else "open"
            chart(H, M, s, r, f"{k + 1:03d}_{r.direction}_{out}_{pd.Timestamp(r.time):%Y%m%d_%H%M}", htf, ltf, outdir)
        print(f"[{label}] {len(pick)} trades charted in {outdir}/")
        if len(s) < 20:
            print(f"[{label}] fewer than 20 trades exist: raise DAYS")

    if len(all_trades) > 1:
        both = pd.concat(all_trades).sort_values("time").reset_index(drop=True)
        both.to_csv(f"{OUTDIR}/trades_all.csv", index=False)
        report("combined", both)


if __name__ == "__main__":
    main()