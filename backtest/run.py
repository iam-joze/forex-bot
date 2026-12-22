"""
Backtest strategy/pullback.py over every pair, timeframe pair and RR.
    py -m backtest.run
Saves logs/backtest/summary.csv and logs/backtest/trades.csv.

"older" is for choosing settings; "recent" (the last HOLDOUT_DAYS) is for confirming the choice.
"""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from strategy.pullback import prepare, scan

PAIRS = {                                   # pair -> timeframe pairs it trades
    "EURUSD": [("H1", "M5"), ("H4", "M15")],
    "GBPUSD": [("H1", "M5"), ("H4", "M15")],
    "USDCAD": [("H4", "M15")],
}
RRS = [3.0, 4.0, 5.0]
DAYS = {"H1": 347, "M5": 347, "H4": 1041, "M15": 1041}
HOLDOUT_DAYS = 90
OUTDIR = "logs/backtest"


def load(broker, symbol, end):
    raw = {}
    for tf, days in DAYS.items():
        df = broker.get_candles_range(symbol, tf, end - timedelta(days=days), end)
        raw[tf] = df.iloc[:-1].reset_index(drop=True)           # last candle may still be forming
        print(f"{symbol} {tf}: {len(raw[tf])} candles from {raw[tf]['time'].iloc[0]:%Y-%m-%d}")
    return raw

def mfe_r(df, t):
    """Best move in the trade's favour after the entry candle, in R (stop distance = 1R)."""
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    out = []
    for i, x, e, s, d in zip(t["idx"], t["exit_idx"], t["entry"], t["sl"], t["direction"]):
        seg = (hi[i + 1:x + 1] - e) if d == "bull" else (e - lo[i + 1:x + 1])
        out.append(max(seg.max() if len(seg) else 0.0, 0.0) / abs(e - s))
    return out

def run_pair(name, pair, raw, holdout_start, tf_pairs):
    out = []
    for htf, ltf in tf_pairs:
        H, M = prepare(raw[htf]), prepare(raw[ltf])              # once; only the scan depends on RR
        times = M["df"]["time"].to_numpy()
        for rr in RRS:
            t = scan(H, M, pair, rr=rr)
            if t.empty:
                continue
            t = t.drop_duplicates(["idx", "direction", "entry", "sl"])   # two setups can find the same entry: one trade
            t = t.assign(pair=name, tf=f"{htf}/{ltf}", exit_time=times[t["exit_idx"].to_numpy(int)])
            t["mfe_r"] = mfe_r(M["df"], t)
            t["period"] = (t["time"] >= holdout_start).map({True: "recent", False: "older"})
            out.append(t)
    return out


def stats(t):
    done = t[t["outcome"].notna()].sort_values("exit_time", kind="stable")
    if done.empty:
        return dict(trades=0, win_pct=0.0, total_r=0.0, avg_r=0.0, max_dd_r=0.0)
    equity = done["r"].cumsum()
    drawdown = equity.cummax().clip(lower=0) - equity
    return dict(trades=len(done), win_pct=round((done["r"] > 0).mean() * 100, 1),
                total_r=round(done["r"].sum(), 1), avg_r=round(done["r"].mean(), 2),
                max_dd_r=round(drawdown.max(), 1))


def summarise(trades):
    both = pd.concat([trades, trades.assign(pair="ALL")])
    rows = [dict(period=period, pair=pair, tf=tf, rr=rr, **stats(g))
            for (period, pair, tf, rr), g in both.groupby(["period", "pair", "tf", "rr"])]
    return pd.DataFrame(rows)


def main():
    settings = load_settings()
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    holdout_start = end - timedelta(days=HOLDOUT_DAYS)
    trades = []
    broker = MT5Broker()
    broker.connect()
    try:
        for name in PAIRS:
            pair = settings.pairs[name]
            trades += run_pair(name, pair, load(broker, pair.broker_symbol, end), holdout_start, PAIRS[name])
    finally:
        broker.disconnect()
    if not trades:
        raise SystemExit("no trades")

    trades = pd.concat(trades, ignore_index=True)
    summary = summarise(trades)
    os.makedirs(OUTDIR, exist_ok=True)
    trades.to_csv(f"{OUTDIR}/trades.csv", index=False)
    summary.to_csv(f"{OUTDIR}/summary.csv", index=False)
    print("\n" + summary[summary["pair"] == "ALL"].to_string(index=False))
    print("\n" + summary[(summary["pair"] != "ALL")].to_string(index=False))


if __name__ == "__main__":
    main()