"""
Charts for structure/bos_mss.py on XAUUSD: 5 charts each for H4, H1, M15 and M5.

Run from the project root:
    py -m reviews.structure.run_structure_demo

Charts go to logs/bos_mss/<TF>/bos_mss_01.png ... bos_mss_05.png (oldest to newest, no overlap).
BOS and MSS only use final swings (the newest, still movable swing is ignored).
BOS = blue, MSS = purple (confirmed on the follow-up candle), SWEEP = orange.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from data.loader import fetch_tf
from structure.bos_mss import find_structure
from structure.swing import find_swings
from tools.plot import plot_structure

PAIR = "XAUUSD"
DAYS = {"H4": 365, "H1": 120, "M15": 45, "M5": 20}     # history fetched per timeframe
CHARTS = 5
SHOW = 160                                             # candles per chart
OUTDIR = "logs/bos_mss"


def make_charts(df, marks, events, tf):
    first = max(0, len(df) - CHARTS * SHOW)            # the newest CHARTS x SHOW candles
    step = (len(df) - first) // CHARTS
    for k in range(CHARTS):
        end = len(df) - (CHARTS - 1 - k) * step
        start = max(0, end - step)
        plot_structure(df, marks, events, None, start, end,
                       f"{OUTDIR}/{tf}/bos_mss_{k + 1:02d}.png",
                       f"{PAIR} {tf} BOS / MSS / SWEEP  ({k + 1}/{CHARTS})")


def main():
    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        for tf, days in DAYS.items():
            df = fetch_tf(broker, pair.broker_symbol, tf, end - timedelta(days=days), end)
            df = df.iloc[:-1].reset_index(drop=True)   # last candle may still be forming
            marks = find_swings(df)
            settled = marks.dropna(subset=["final_idx"]).copy()      # swings that can no longer move
            settled["confirmed_idx"] = settled["final_idx"].astype(int)   # usable only once final
            ev = find_structure(df, settled)
            sweeps = ev.attrs["sweeps"]
            shown = pd.concat([ev, sweeps], ignore_index=True)
            make_charts(df, settled, shown, tf)
            print(f"{tf:>3}: {len(df)} candles, BOS={int((ev.type == 'BOS').sum())} "
                  f"MSS={int((ev.type == 'MSS').sum())} SWEEP={len(sweeps)}, "
                  f"{CHARTS} charts in {OUTDIR}/{tf}/")
    finally:
        broker.disconnect()


if __name__ == "__main__":
    main()