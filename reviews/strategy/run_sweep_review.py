"""Sweep-reversal scan on XAUUSD (H1 -> M15): funnel, trade table, self-checks, charts, no-lookahead test.
Run from the project root:  py -m reviews.strategy.run_sweep_review"""
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from broker.mt5 import MT5Broker
from config.settings import load_settings
from data.loader import fetch_tf
from strategy import sweep_reversal as sr
from structure.swing_methods import SWING_METHOD
from tools.plot import plot_structure

PAIR = "XAUUSD"
DAYS = {"H1": 730, "M15": 365}
OUT = "logs/sweep"
KEY = ["time", "direction", "entry", "sl", "tp"]


def build(raw):
    return {tf: sr.prepare(df, tf) for tf, df in raw.items()}


def cut(raw, i_end):
    t = raw["M15"]["time"].to_numpy()[i_end]
    return {"M15": raw["M15"].iloc[:i_end + 1], "H1": raw["H1"][sr.close_times(raw["H1"], "H1") <= t]}


def self_check(P, s):
    """Every trade: H1 trend equals the direction, the target swing was confirmed and still unswept on the
    last closed H1 candle at entry, RR >= MIN_RR, and the stop lies beyond the OB's far edge."""
    d1, dm = P["H1"]["df"], P["M15"]["df"]
    k1 = np.searchsorted(sr.close_times(d1, "H1"), dm["time"].to_numpy(), side="right") - 1
    sw = P["H1"]["sw"].set_index("idx")
    bad = dict(trend=0, target_not_confirmed=0, target_already_swept=0, rr=0, stop_inside_ob=0)
    for r in s.itertuples():
        k = int(k1[int(r.idx)])
        bull = r.direction == "bull"
        bad["trend"] += r.h1_trend != r.direction
        t = sw.loc[int(r.tp_swing_idx)]
        bad["target_not_confirmed"] += int(t.confirmed_idx) > k
        seg = d1["high" if bull else "low"].to_numpy()[int(r.tp_swing_idx) + 1:k + 1]
        bad["target_already_swept"] += bool(len(seg) and ((seg.max() > t.price) if bull else (seg.min() < t.price)))
        bad["rr"] += r.rr < sr.MIN_RR - 1e-9
        bad["stop_inside_ob"] += (r.sl > r.ob_bottom) if bull else (r.sl < r.ob_top)
    return bad


def plot_trade(P, r, q):
    d1, dm = P["H1"]["df"], P["M15"]["df"]
    tm = dm["time"].to_numpy()
    k = int(np.searchsorted(sr.close_times(d1, "H1"), tm[int(r.idx)], side="right") - 1)
    tag = f"{PAIR}_{q}_{r.direction}_{pd.Timestamp(r.time):%Y%m%d_%H%M}"
    paths = []

    # --- M15: the OB that made the grab, the grabbed level, the position
    s0 = max(0, int(r.ob_idx) - 45)
    e0 = min(len(dm), max(int(r.exit_idx) if isinstance(r.outcome, str) else len(dm), int(r.idx) + 10) + 12)
    e0 = min(e0, s0 + 220)
    thin = (dm["high"].iloc[s0:e0].max() - dm["low"].iloc[s0:e0].min()) * 0.004
    hl = [dict(x0=int(r.ob_idx), x1=int(r.idx) + 1, bottom=r.ob_bottom, top=r.ob_top,
               color="#ef6c00", label="OB after grab")]
    if r.liq_level == r.liq_level:
        hl.append(dict(x0=max(s0, int(r.ob_idx) - 40), x1=int(r.ob_idx) + 1, bottom=r.liq_level,
                       top=r.liq_level + thin, color="#6a1b9a", label="grabbed level"))
    pos = [dict(x0=int(r.idx), x1=max(int(r.exit_idx) if isinstance(r.outcome, str) else e0, int(r.idx) + 3),
                entry=r.entry, sl=r.sl, tp=r.tp, sl_pips=r.sl_pips, tp_pips=r.tp_pips,
                outcome=r.outcome if isinstance(r.outcome, str) else None)]
    path = f"{OUT}/{tag}_M15.png"
    plot_structure(dm, P["M15"]["sw"], P["M15"]["ev"], P["M15"]["fv"], s0, e0, path,
                   f"M15 {r.direction} | sweep -> MSS -> OB | RR {r.rr:.1f} | {r.outcome}",
                   obs=P["M15"]["ob"], highlights=hl, positions=pos)
    paths.append(path)

    # --- H1: trend events, the unswept swing used as target
    s1, e1 = max(0, int(r.tp_swing_idx) - 40), min(len(d1), k + 40)
    e1 = min(e1, s1 + 220)
    path = f"{OUT}/{tag}_H1.png"
    plot_structure(d1, P["H1"]["sw"], P["H1"]["ev"], P["H1"]["fv"], s1, e1, path,
                   f"H1 trend {r.h1_trend} | target = unswept swing at {r.tp:.2f}",
                   obs=None, vlines=[(int(r.tp_swing_idx), "target swing", "#6a1b9a"), (k, "entry", "#1976d2")])
    paths.append(path)
    return paths


if __name__ == "__main__":
    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        raw = {tf: fetch_tf(broker, pair.broker_symbol, tf, end - timedelta(days=d), end).reset_index(drop=True)
               for tf, d in DAYS.items()}
    finally:
        broker.disconnect()

    P = build(raw)
    log = []
    s = sr.scan(P, pair, log=log)
    print("\nswing methods:", SWING_METHOD)
    print("settings:", dict(REQUIRE_MSS=sr.REQUIRE_MSS, ALIGN_H1=sr.ALIGN_H1, ENTRY_WINDOW=sr.ENTRY_WINDOW,
                            MIN_RR=sr.MIN_RR, MIN_LEG_ATR=sr.MIN_LEG_ATR))
    print("funnel:", s.attrs["stats"])
    if s.empty:
        raise SystemExit("no trades")
    won, lost = int((s.outcome == "TP").sum()), int((s.outcome == "SL").sum())
    print(f"trades: {len(s)}  (bull {int((s.direction == 'bull').sum())}, bear {int((s.direction == 'bear').sum())})"
          f" | outcomes {s.outcome.value_counts(dropna=False).to_dict()} | median RR {s.rr.median():.2f}"
          f" | median stop {s.sl_pips.median():.0f} pips")
    if won + lost:
        r_sum = float(s.loc[s.outcome == "TP", "rr"].sum()) - lost
        print(f"closed: win rate {won / (won + lost):.0%} | net {r_sum:+.1f} R (stop = 1 R, no costs)")
    print("self-check (all must be 0):", self_check(P, s))
    print(s[["time", "direction", "entry", "sl", "tp", "sl_pips", "tp_pips", "rr", "entry_mode", "outcome"]]
          .head(20).to_string(float_format=lambda v: f"{v:.2f}"))

    os.makedirs(OUT, exist_ok=True)
    for q, r in enumerate(s.itertuples(), 1):
        for path in plot_trade(P, r, q):
            print("   chart:", path)

    for frac in (0.4, 0.7, 0.9):
        i_end = int(len(raw["M15"]) * frac)
        c = sr.scan(build(cut(raw, i_end)), pair)
        f = s[s.idx <= i_end].reset_index(drop=True)[KEY]
        ok = f.equals(c[KEY].reset_index(drop=True)) if len(c) else len(f) == 0
        print(f"no-lookahead cut at {frac:.0%}: full {len(f)} vs cut {len(c)} -> {'OK' if ok else 'MISMATCH'}")