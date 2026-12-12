"""
Review of strategy/confluence.py on XAUUSD (H1 -> M15) with the guardrails built into strategy/confluence.py:
trade table, funnel, outcome statistics, self-checks, no-lookahead test, and charts for EVERY trade.

Run from the project root:
    py -m reviews.strategy.run_confluence_review
Offline, on an M15 candle CSV (columns time, open, high, low, close; H1 is built from it):
    py -m reviews.strategy.run_confluence_review --csv candles.csv --pip 0.1

Charts go to logs/confluence/ (old *.png there are deleted first): two files per trade, <tag>_H1.png (fib of the
H1 leg and the zone that was touched) and <tag>_M15.png (MSS, zone, the position, and for a trade closed by a
guardrail a vertical line at its exit). The tag holds the trade number, direction, outcome and time.
At least 20 trades are always charted: if the guardrails leave fewer, orders they rejected are charted to make up
the number (tag "skipped_<RULE>", showing what the rule cut). Also written: logs/confluence/trades.csv.

The guardrail checks recompute every rule from the raw candles with plain loops (not the code under test)
and compare: swing / FVG counts, stop width, RR, approach candles, and the exit of each trade replayed
candle by candle. Orders the rules reject must not appear as trades.
"""
import argparse
import dataclasses
import glob
import os
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from strategy.confluence import (DEFAULT_GUARDS, NO_GUARDS, EARLY_EXITS, PRE_FILL_REASONS,
                                 prepare, scan, close_times)
from structure.swing_methods import SWING_METHOD
from structure.utils import atr
from tools.plot_signal import plot_entry_set

PAIR = "XAUUSD"
DAYS = {"H1": 730, "M15": 365}
KEY = ["time", "direction", "entry", "sl", "tp", "kind", "seq"]
GUARD = DEFAULT_GUARDS
MIN_TRADES = 20         # the review warns when fewer trades than this exist to chart
CHART_MAX = None        # None = a chart pair for every trade; a number caps it (evenly spaced over the history)
CUTS = (0.25, 0.4, 0.55, 0.7, 0.8, 0.9)
OUTDIR = "logs/confluence"
FVG_MIN_ATR = 0.3


# ---------------------------------------------------------------- data
def build(raw):
    return {tf: prepare(df, tf, full=(tf == "M15")) for tf, df in raw.items()}


def cut(raw, i_end):
    t = raw["M15"]["time"].to_numpy()[i_end]
    return {"M15": raw["M15"].iloc[:i_end + 1], "H1": raw["H1"][close_times(raw["H1"], "H1") <= t]}


def load_mt5():
    from broker.mt5 import MT5Broker
    from config.settings import load_settings
    from data.loader import fetch_tf

    pair = load_settings().pairs[PAIR]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        raw = {tf: fetch_tf(broker, pair.broker_symbol, tf, end - timedelta(days=d), end).reset_index(drop=True)
               for tf, d in DAYS.items()}
    finally:
        broker.disconnect()
    return raw, pair


def load_csv(path, pip):
    m = pd.read_csv(path, parse_dates=["time"])
    if "volume" not in m:
        m["volume"] = 0
    h = (m.set_index("time").resample("1h")
         .agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna().reset_index())
    return {"H1": h.reset_index(drop=True), "M15": m.reset_index(drop=True)}, types.SimpleNamespace(pip_size=pip)


# ---------------------------------------------------------------- reference re-writes for the guardrail checks
def ref_swings(df, n):
    """(idx, confirmed_idx) of every fractal swing, written with plain max/min over lists."""
    h, l = list(df["high"]), list(df["low"])
    out = []
    for i in range(n, len(df) - n):
        if h[i] > max(h[i - n:i]) and h[i] >= max(h[i + 1:i + n + 1]):
            out.append((i, i + n))
        if l[i] < min(l[i - n:i]) and l[i] <= min(l[i + 1:i + n + 1]):
            out.append((i, i + n))
    return out


def ref_fvgs(df, min_atr):
    """(c2, c3, is_bull, size) of every raw FVG with the ATR size filter."""
    h, l, a = list(df["high"]), list(df["low"]), list(atr(df))
    out = []
    for c2 in range(1, len(df) - 1):
        c1, c3 = c2 - 1, c2 + 1
        if l[c3] > h[c1]:
            bull, size = True, l[c3] - h[c1]
        elif h[c3] < l[c1]:
            bull, size = False, l[c1] - h[c3]
        else:
            continue
        if a[c3] == a[c3] and size >= min_atr * a[c3]:
            out.append((c2, c3, bull, size))
    return out


def ref_exit(df, r, sw, g, a_in):
    """Candle-by-candle replay of one trade. Returns (exit_idx, outcome, price)."""
    h, l, c = list(df["high"]), list(df["low"]), list(df["close"])
    i, bull = int(r.idx), r.direction == "bull"
    for j in range(i, len(df)):
        if (l[j] <= r.sl) if bull else (h[j] >= r.sl):
            return j, "SL", r.sl
        if j > i and r.tp == r.tp and ((h[j] >= r.tp) if bull else (l[j] <= r.tp)):
            return j, "TP", r.tp
        k = j - i
        if g.trade_swings is not None and len([1 for ix, cf in sw if ix > i and cf <= j]) >= g.trade_swings:
            return j, "SWINGS", c[j]
        if g.progress_candle is not None and k == g.progress_candle:
            best = (max(h[i + 1:j + 1]) - r.entry) if bull else (r.entry - min(l[i + 1:j + 1]))
            if best < g.progress_atr * a_in:
                return j, "LOWMOM", c[j]
        if g.quiet_candle is not None and k == g.quiet_candle:
            rng = [h[m] - l[m] for m in range(i + 1, j + 1)]
            if sum(rng) / len(rng) < g.quiet_atr * a_in:
                return j, "QUIET", c[j]
    return len(df) - 1, None, np.nan


def reasons(df, r, sw, fv, g, pip, a):
    """Pre-fill rules that reject this order, recomputed from the candles. Also returns the two counts."""
    i, bull, trig = int(r.idx), r.direction == "bull", int(r.trig)
    h, l = list(df["high"]), list(df["low"])
    pb = len([1 for ix, cf in sw if ix > trig and cf <= i - 1])
    c2s = sorted({c2 for c2, c3, fb, size in fv if fb != bull and c2 > trig and c3 <= i - 1
                  and size >= g.stack_fvg_pips * pip})
    stk = run = 0                                    # longest run of FVGs on consecutive candles
    for k, c in enumerate(c2s):
        run = run + 1 if k and c == c2s[k - 1] + 1 else 1
        stk = max(stk, run)
    mom = max(h[i - 1] - l[i - 1], h[i - 2] - l[i - 2]) / a[i - 1] if i >= 2 and a[i - 1] == a[i - 1] else 0.0
    why = []
    if g.max_sl_pips is not None and r.sl_pips > g.max_sl_pips:
        why.append("SL_WIDE")
    if g.min_rr is not None and not (r.rr == r.rr and r.rr >= g.min_rr - 1e-9):
        why.append("LOW_RR")
    if g.pullback_swings is not None and pb >= g.pullback_swings:
        why.append("PB_SWINGS")
    if g.stack_fvgs is not None and stk >= g.stack_fvgs:
        why.append("STACKED_FVG")
    if g.fast_atr is not None and mom >= g.fast_atr:
        why.append("FAST_APPROACH")
    return why, pb, stk


def verdict(name, bad, extra=""):
    print(f"  {'PASS' if not bad else 'FAIL'}  {name}{(' - ' + extra) if extra else ''}")


def guardrail_checks(P, s, pair, raw_trades):
    """raw_trades = the scan with every guardrail except the approach rule off; used to prove rejected orders do not trade."""
    df = P["M15"]["df"]
    g, pip = GUARD, pair.pip_size
    a = atr(df).to_numpy()
    sw, fv = ref_swings(df, g.swing_n), ref_fvgs(df, FVG_MIN_ATR)
    bad = {k: [] for k in ("pre_fill", "pb_count", "stk_count", "exit", "exit_price", "r")}
    for r in s.itertuples():
        why, pb, stk = reasons(df, r, sw, fv, g, pip, a)
        if why:
            bad["pre_fill"].append((r.time, why))
        if pb != r.pb_swings:
            bad["pb_count"].append((r.time, pb, r.pb_swings))
        if stk != r.stacked_fvgs:
            bad["stk_count"].append((r.time, stk, r.stacked_fvgs))
        x, out, px = ref_exit(df, r, sw, g, a[int(r.idx) - 1])
        if (x, out) != (int(r.exit_idx), r.outcome if isinstance(r.outcome, str) else None):
            bad["exit"].append((r.time, (x, out), (r.exit_idx, r.outcome)))
        elif out is not None and not np.isclose(px, r.exit_price):
            bad["exit_price"].append((r.time, px, r.exit_price))
        dist = abs(r.entry - r.sl)
        want = ((px - r.entry) if r.direction == "bull" else (r.entry - px)) / dist
        if out is not None and not np.isclose(want, r.r):
            bad["r"].append((r.time, want, r.r))
    print("\nguardrail checks (every rule recomputed from the candles with plain loops):")
    verdict("no trade is rejected by a pre-fill rule (SL width, RR, pullback swings, stacked FVGs = a run on consecutive candles, approach)",
            bad["pre_fill"], str(bad["pre_fill"][:2]))
    verdict("pullback swing count of every trade matches", bad["pb_count"], str(bad["pb_count"][:2]))
    verdict("stacked FVG count of every trade matches", bad["stk_count"], str(bad["stk_count"][:2]))
    verdict("exit candle and outcome of every trade match a candle-by-candle replay", bad["exit"], str(bad["exit"][:2]))
    verdict("exit price and R of every trade match", bad["exit_price"] + bad["r"], str((bad["exit_price"] + bad["r"])[:2]))

    # orders the rules reject must not trade: every trade of the run without rules that a pre-fill rule rejects is absent
    if len(raw_trades):
        gone = 0
        wrongly_kept = []
        have = set(zip(s.time, s.entry.round(6)))
        for r in raw_trades.itertuples():
            why, _, _ = reasons(df, r, sw, fv, g, pip, a)
            if why and (r.time, round(r.entry, 6)) in have:
                wrongly_kept.append((r.time, why))
            gone += bool(why)
        verdict(f"orders a pre-fill rule rejects are absent ({gone} of {len(raw_trades)} unguarded trades rejected)",
                wrongly_kept, str(wrongly_kept[:2]))
    # in-trade rules actually fire where their condition holds: no later candle of a closed trade could have fired earlier
    # (covered by the replay above); no trade may stay open beyond a rule's trigger either:
    still = []
    for r in s[s.outcome.isna()].itertuples():
        x, out, _ = ref_exit(df, r, sw, g, a[int(r.idx) - 1])
        if out is not None:
            still.append((r.time, out))
    verdict("no open trade should already have been closed by a rule", still)
    return bad


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="M15 candle CSV instead of MT5")
    ap.add_argument("--pip", type=float, default=0.1, help="pip size for --csv")
    args = ap.parse_args()
    raw, pair = load_csv(args.csv, args.pip) if args.csv else load_mt5()

    P = build(raw)
    s = scan(P, pair, guard=GUARD)
    print("\nswing methods:", SWING_METHOD)
    print("guardrails:", {k: v for k, v in dataclasses.asdict(GUARD).items()})
    print("funnel:", s.attrs["stats"])
    if s.empty:
        raise SystemExit("no trades")
    print(f"trades: {len(s)}  (bull {int((s.direction == 'bull').sum())}, bear {int((s.direction == 'bear').sum())})"
          f" | outcomes {s.outcome.value_counts(dropna=False).to_dict()} | median RR {s.rr.median():.2f}")
    print("POI kind:", s.kind.value_counts().to_dict(), "| entry mode:", s.entry_mode.value_counts().to_dict(),
          "| attempt # in M15 leg:", s.seq.value_counts().sort_index().to_dict())

    done = s[s.outcome.notna()]
    if len(done):
        print("\nclosed trades by outcome (R = result in units of the stop distance, exit-price based):")
        t = done.groupby("outcome").agg(n=("r", "size"), mean_R=("r", "mean"), best_R=("r", "max"), worst_R=("r", "min"))
        print(t.to_string(float_format=lambda v: f"{v:.2f}"))
        print(f"win rate {(done.r > 0).mean():.1%} | expectancy {done.r.mean():.2f} R | total {done.r.sum():.1f} R "
              f"| still open: {int(s.outcome.isna().sum())}")

    # self-check: did any trade come after a close beyond the fib start (counted from the leg's end swing)
    # or beyond the touched zone's far edge (counted from the zone touch)?
    cl = P["M15"]["df"]["close"].to_numpy()
    tm = P["M15"]["df"]["time"].to_numpy()
    t1 = P["H1"]["df"]["time"].to_numpy()
    bad_start = bad_zone = 0
    for r in s.itertuples():
        seg = cl[int(np.searchsorted(tm, t1[int(r.fib_end_idx)])):int(r.idx)]
        zseg = cl[int(r.armed_idx):int(r.idx)]
        if r.direction == "bull":
            bad_start += bool(len(seg) and seg.min() < r.fib_start)
            bad_zone += bool(len(zseg) and zseg.min() < r.zone_bottom)
        else:
            bad_start += bool(len(seg) and seg.max() > r.fib_start)
            bad_zone += bool(len(zseg) and zseg.max() > r.zone_top)
    print(f"self-check: trades after a close beyond the fib start: {bad_start} (must be 0) | "
          f"beyond the zone's far edge: {bad_zone}")

    unguarded = scan(P, pair, guard=dataclasses.replace(NO_GUARDS, fast_atr=GUARD.fast_atr,
                                                        swing_n=GUARD.swing_n))
    guardrail_checks(P, s, pair, unguarded)
    print("\nrules in numbers (orders rejected, first failing rule only):",
          {w: s.attrs["stats"]["skip_" + w.lower()] for w in PRE_FILL_REASONS},
          "| closed by a rule:", {w: int((s.outcome == w).sum()) for w in EARLY_EXITS})

    print(s[["time", "direction", "entry", "sl", "tp", "sl_pips", "tp_pips", "rr", "kind", "entry_mode", "seq",
             "outcome", "r", "pb_swings", "stacked_fvgs"]].head(20).to_string(float_format=lambda v: f"{v:.2f}"))

    # charts: every trade (H1 + M15 each)
    os.makedirs(OUTDIR, exist_ok=True)
    for old in glob.glob(f"{OUTDIR}/*.png"):
        os.remove(old)
    s.to_csv(f"{OUTDIR}/trades.csv", index=False)
    pick = np.arange(len(s))
    if CHART_MAX and len(s) > CHART_MAX:
        pick = np.unique(np.linspace(0, len(s) - 1, CHART_MAX).round().astype(int))
    charts = []                                         # (tag, one-row table)
    for q in pick:
        r = s.iloc[q]
        out = r.outcome if isinstance(r.outcome, str) else "open"
        charts.append((f"{PAIR}_{q + 1:03d}_{r.direction}_{out}_{pd.Timestamp(r.time):%Y%m%d_%H%M}",
                       s.iloc[[q]].reset_index(drop=True)))
    if len(charts) < MIN_TRADES:                        # top up with orders the guardrails rejected
        have = set(zip(s.time, s.entry.round(6)))
        extra = unguarded[[(t, round(e, 6)) not in have for t, e in zip(unguarded.time, unguarded.entry)]]
        need = MIN_TRADES - len(charts)
        take = (np.unique(np.linspace(0, len(extra) - 1, need).round().astype(int)) if len(extra) > need
                else np.arange(len(extra)))
        sw, fv, a = ref_swings(P["M15"]["df"], GUARD.swing_n), ref_fvgs(P["M15"]["df"], FVG_MIN_ATR), atr(P["M15"]["df"]).to_numpy()
        for k, q in enumerate(take):
            r = extra.iloc[q]
            why, _, _ = reasons(P["M15"]["df"], r, sw, fv, GUARD, pair.pip_size, a)
            out = r.outcome if isinstance(r.outcome, str) else "open"
            charts.append((f"{PAIR}_X{k + 1:02d}_{r.direction}_skipped_{(why or ['NONE'])[0]}_{out}_{pd.Timestamp(r.time):%Y%m%d_%H%M}",
                           extra.iloc[[q]].reset_index(drop=True)))
        print(f"\nNOTE: the guardrails leave {len(pick)} trades; {len(take)} rejected orders are charted too "
              f"(tag 'skipped_<RULE>') to reach {MIN_TRADES}")
        if len(charts) < MIN_TRADES:
            print(f"NOTE: only {len(charts)} charts possible even with rejected orders (raise DAYS)")
    for tag, g1 in charts:
        for path in plot_entry_set(P, g1, OUTDIR, tag):
            print("   chart:", path)
    print(f"\n{len(charts)} setups charted ({len(pick)} trades), {2 * len(charts)} files in {OUTDIR}/")

    for frac in CUTS:
        i_end = int(len(raw["M15"]) * frac)
        c = scan(build(cut(raw, i_end)), pair, guard=GUARD)
        f = s[s.idx <= i_end].reset_index(drop=True)[KEY]
        ok = f.equals(c[KEY].reset_index(drop=True)) if len(c) else len(f) == 0
        print(f"no-lookahead cut at {frac:.0%}: full {len(f)} vs cut {len(c)} -> {'OK' if ok else 'MISMATCH'}")