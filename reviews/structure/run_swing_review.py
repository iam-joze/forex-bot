"""
Charts for structure/swing.py on XAUUSD: 5 charts each for H4, H1, M15 and M5.

Run from the project root:
    py -m reviews.structure.run_swing_review

Charts go to logs/swing/<TF>/swing_01.png ... swing_05.png (oldest to newest, no overlap).
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from data.loader import fetch_tf
from structure.swing import find_swings
from tools.plot import plot_structure

PAIR = "XAUUSD"
DAYS = {"H4": 365, "H1": 120, "M15": 45, "M5": 20}     # history fetched per timeframe
CHARTS = 5
SHOW = 160                                             # candles per chart
OUTDIR = "logs/swing"


def make_charts(df, swings, tf):
    no_events = pd.DataFrame(columns=["idx", "broken_idx", "level", "type"])
    first = max(0, len(df) - CHARTS * SHOW)            # the newest CHARTS x SHOW candles
    step = (len(df) - first) // CHARTS
    for k in range(CHARTS):
        end = len(df) - (CHARTS - 1 - k) * step
        start = max(0, end - step)
        plot_structure(df, swings, no_events, None, start, end,
                       f"{OUTDIR}/{tf}/swing_{k + 1:02d}.png",
                       f"{PAIR} {tf} swings  ({k + 1}/{CHARTS})")


def main():
    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        for tf, days in DAYS.items():
            df = fetch_tf(broker, pair.broker_symbol, tf, end - timedelta(days=days), end)
            df = df.iloc[:-1].reset_index(drop=True)   # last candle may still be forming
            swings = find_swings(df)
            make_charts(df, swings, tf)
            print(f"{tf:>3}: {len(df)} candles, {len(swings)} swings, "
                  f"{CHARTS} charts in {OUTDIR}/{tf}/")
    finally:
        broker.disconnect()


if __name__ == "__main__":
    main()