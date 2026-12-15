"""
reviews/structure/run_swing3_review.py

Saves 5 swing3 review charts each for H4, H1, M15 and M5 into <project root>/logs/

Run from the project root:
    py -m reviews.structure.run_swing3_review
    py -m reviews.structure.run_swing3_review --symbol XAUUSDm --window 120

Charts are spread evenly over the loaded history (5 non-overlapping windows per
timeframe). Times are UTC. Filenames: swing3_<n>_<timestamp>_<TF>.png

If you would rather use your own loader, replace load_rates() below: it only has to
return a DataFrame with columns time (UTC datetime), open, high, low, close.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from structure.swing3 import find_swings3, verify_swings3

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs/swing3"

# label -> (MT5 timeframe attribute, bars to load)
TIMEFRAMES = {
    "H4": ("TIMEFRAME_H4", 1500),
    "H1": ("TIMEFRAME_H1", 3000),
    "M15": ("TIMEFRAME_M15", 5000),
    "M5": ("TIMEFRAME_M5", 8000),
}
CHARTS_PER_TF = 5


def load_rates(symbol: str, tf_attr: str, bars: int) -> pd.DataFrame:
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)
    rates = mt5.copy_rates_from_pos(symbol, getattr(mt5, tf_attr), 0, bars)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No rates for {symbol} {tf_attr}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df[["time", "open", "high", "low", "close"]].reset_index(drop=True)


def draw_candles(ax, w: pd.DataFrame, x: np.ndarray) -> None:
    o, h, l, c = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    up = c >= o
    colors = np.where(up, "#26a69a", "#ef5350")
    ax.vlines(x, l, h, colors=colors, linewidth=0.9, zorder=2)
    body = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.0004)
    ax.bar(x, body, bottom=np.minimum(o, c), width=0.65, color=colors, zorder=3)


def plot_window(df, sw, a, b, tf, k, symbol, stamp) -> Path:
    w = df.iloc[a:b]
    x = np.arange(a, b)
    fig, ax = plt.subplots(figsize=(16, 8))
    draw_candles(ax, w, x)

    inside = sw[(sw["i"] >= a) & (sw["i"] < b)]
    pad = (w["high"].max() - w["low"].min()) * 0.02
    hi = inside[inside["kind"] == "high"]
    lo = inside[inside["kind"] == "low"]
    ax.scatter(hi["i"], hi["price"] + pad, marker="v", s=80, color="#1565c0", zorder=5)
    ax.scatter(lo["i"], lo["price"] - pad, marker="^", s=80, color="#e65100", zorder=5)

    ticks = np.linspace(a, b - 1, 12).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([df["time"].iloc[t].strftime("%m-%d %H:%M") for t in ticks], rotation=30, fontsize=8)
    ax.set_xlim(a - 1, b)
    ax.set_ylim(w["low"].min() - pad * 4, w["high"].max() + pad * 4)
    ax.set_title(f"swing3  {symbol}  {tf}  chart {k}/{CHARTS_PER_TF}  (UTC)   "
                 f"▼ swing high   ▲ swing low")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"swing3_{k}_{stamp}_{tf}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="XAUUSDm")
    ap.add_argument("--window", type=int, default=120, help="candles per chart")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for tf, (attr, bars) in TIMEFRAMES.items():
        df = load_rates(args.symbol, attr, bars)
        sw = find_swings3(df)
        problems = verify_swings3(df, sw)
        print(f"\n=== {args.symbol} {tf}: {len(df)} candles, {len(sw)} swings "
              f"({(sw['kind'] == 'high').sum()} high / {(sw['kind'] == 'low').sum()} low) ===")
        print("rule check:", "OK" if not problems else f"{len(problems)} PROBLEMS")
        for p in problems[:10]:
            print("   ", p)

        win = min(args.window, len(df) - 1)
        starts = np.linspace(0, len(df) - win, CHARTS_PER_TF + 2)[1:-1].astype(int)
        for k, a in enumerate(starts, 1):
            out = plot_window(df, sw, int(a), int(a) + win, tf, k, args.symbol, stamp)
            print("saved", out)


if __name__ == "__main__":
    main()