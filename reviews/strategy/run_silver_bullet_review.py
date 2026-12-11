"""Review the ICT Silver Bullet strategy on M5 candles.

Examples (from the repository root):
    py -m reviews.strategy.run_silver_bullet_review --pair XAUUSD --days 180
    py -m reviews.strategy.run_silver_bullet_review --csv candles_m5.csv --pip 0.0001

The runner prints the order funnel and filled-trade statistics, simulates exits
for review only, checks for lookahead bias, and saves sampled filled-trade charts
under logs/silver_bullet/.
"""
import argparse
import glob
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from risk.rules import simulate
from strategy import silver_bullet as sb
from tools.plot import plot_structure


DEFAULT_PAIR = "XAUUSD"
DEFAULT_OUT = "logs/silver_bullet"
CHART_BEFORE = 35
CHART_AFTER = 18
MAX_CHARTS = 12


def load_mt5(pair_name, days):
    from broker.mt5 import MT5Broker
    from config.settings import load_settings
    from data.loader import fetch_tf

    settings = load_settings()
    if pair_name not in settings.pairs:
        raise ValueError(f"Unknown pair {pair_name!r}; configured pairs: {', '.join(settings.pairs)}")
    pair = settings.pairs[pair_name]
    broker = MT5Broker()
    broker.connect()
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        df = fetch_tf(broker, pair.broker_symbol, "M5", end - timedelta(days=days), end)
    finally:
        broker.disconnect()
    # MT5's last returned candle can still be forming.
    return df.iloc[:-1].reset_index(drop=True), pair


def load_csv(path, pip_size):
    if pip_size is None:
        raise ValueError("--pip is required when loading a CSV")
    df = pd.read_csv(path, parse_dates=["time"]).reset_index(drop=True)
    return df, SimpleNamespace(pip_size=float(pip_size))


def add_fvg_mitigation_state(df, fvgs):
    """Add the optional fields expected by tools.plot.plot_structure."""
    out = fvgs.copy()
    out["mitigated_idx"] = np.nan
    out["status"] = "active"
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for k, fvg in enumerate(out.itertuples(index=False)):
        start = int(fvg.c3) + 1
        if fvg.direction == "bull":
            hits = np.flatnonzero(low[start:] <= float(fvg.top))
        else:
            hits = np.flatnonzero(high[start:] >= float(fvg.bottom))
        if len(hits):
            out.loc[out.index[k], "mitigated_idx"] = start + int(hits[0])
            out.loc[out.index[k], "status"] = "mitigated"
    return out


def simulate_filled_orders(df, orders):
    """Use the repository's execution simulator for review statistics, not strategy selection."""
    filled = orders[orders["order_status"] == "filled"].copy()
    if filled.empty:
        for col in ("exit_idx", "outcome", "realized_r"):
            filled[col] = pd.Series(dtype=float if col != "outcome" else object)
        return filled

    low, high = df["low"].to_numpy(float), df["high"].to_numpy(float)
    exits, outcomes, realized = [], [], []
    for order in filled.itertuples(index=False):
        exit_idx, outcome = simulate(low, high, int(order.fill_idx), order.direction == "bull",
                                     float(order.sl), float(order.tp))
        exits.append(exit_idx)
        outcomes.append(outcome)
        if outcome == "TP":
            realized.append(float(order.rr))
        elif outcome == "SL":
            realized.append(-1.0)
        else:
            realized.append(np.nan)
    filled["exit_idx"] = exits
    filled["outcome"] = outcomes
    filled["realized_r"] = realized
    return filled


def _sweep_level_lines(order, start, end):
    lines = []
    for item in str(order.sweep_levels).split(";"):
        if "=" not in item:
            continue
        source, raw_price = item.rsplit("=", 1)
        try:
            price = float(raw_price)
        except ValueError:
            continue
        lines.append({
            "x0": max(start, int(order.sweep_idx) - 12),
            "x1": min(end - 1, int(order.sweep_idx) + 12),
            "y0": price, "y1": price,
            "color": "#6a1b9a", "ls": "--", "lw": 1.0,
        })
    return lines


def plot_trade(df, P, trade, number, outdir, pair_label):
    """Plot one filled trade, following the other strategy review scripts."""
    n = len(df)
    anchor = int(trade.sweep_idx)
    exit_idx = int(trade.exit_idx)
    is_closed = pd.notna(trade.outcome)
    start = max(0, anchor - CHART_BEFORE)
    end = min(n, max(exit_idx + CHART_AFTER, int(trade.fill_idx) + 8))
    end = max(end, min(n, anchor + 8))

    bull = trade.direction == "bull"
    color = "#089981" if bull else "#f23645"
    highlights = [
        {
            "x0": anchor, "x1": anchor + 1,
            "bottom": float(df["low"].iat[anchor]),
            "top": float(df["high"].iat[anchor]),
            "color": color, "alpha": 0.22, "lw": 1.5, "label": "liquidity sweep",
        },
        {
            "x0": int(trade.fvg_c1), "x1": max(int(trade.fill_idx) + 1, int(trade.fvg_c3) + 1),
            "bottom": float(trade.fvg_bottom), "top": float(trade.fvg_top),
            "color": "#2e7d32" if bull else "#c62828", "alpha": 0.20, "lw": 1.5,
            "label": f"selected FVG #{int(trade.fvg_rank)}",
        },
    ]
    lines = _sweep_level_lines(trade, start, end)
    lines.extend([
        {"x0": int(trade.fill_idx), "x1": end - 1,
         "y0": float(trade.entry), "y1": float(trade.entry), "color": "#455a64", "lw": 1.2},
        {"x0": int(trade.fill_idx), "x1": end - 1,
         "y0": float(trade.sl), "y1": float(trade.sl), "color": "#c62828", "ls": "--", "lw": 1.0},
        {"x0": int(trade.fill_idx), "x1": end - 1,
         "y0": float(trade.tp), "y1": float(trade.tp), "color": "#00695c", "ls": "--", "lw": 1.0},
    ])
    vlines = [
        (int(trade.sweep_idx), "sweep", "#6a1b9a"),
        (int(trade.mss_idx), "MSS", "#1565c0"),
        (int(trade.fvg_c3), "FVG known", "#ef6c00"),
        (int(trade.selected_idx), "order selected", "#455a64"),
        (int(trade.fill_idx), "filled", "#1976d2"),
    ]
    positions = [{
        "x0": int(trade.fill_idx), "x1": max(int(trade.fill_idx) + 1, exit_idx + 1),
        "entry": float(trade.entry), "sl": float(trade.sl), "tp": float(trade.tp),
        "sl_pips": float(trade.sl_pips), "tp_pips": float(trade.tp_pips),
        "outcome": trade.outcome if is_closed else None,
    }]
    vlines.append((exit_idx, str(trade.outcome) if is_closed else "open at data end", "#424242"))

    direction = "LONG" if bull else "SHORT"
    outcome = str(trade.outcome) if is_closed else "OPEN"
    title = (f"{pair_label} M5 Silver Bullet #{number}: {direction} | {trade.window} | "
             f"RR {trade.rr:.1f} | {outcome} ({pd.Timestamp(trade.time):%Y-%m-%d %H:%M})")
    path = os.path.join(outdir, f"trade_{number:02d}.png")
    plot_structure(
        df, P["sw"], P["events"], P["plot_fvg"], start, end, path, title,
        highlights=highlights, positions=positions, vlines=vlines, lines=lines,
    )
    return path


def make_charts(df, P, trades, pair_label, outdir, max_charts=MAX_CHARTS):
    """Save evenly spaced charts of actual filled trades, not unfilled orders."""
    os.makedirs(outdir, exist_ok=True)
    for old in glob.glob(os.path.join(outdir, "trade_*.png")):
        os.remove(old)
    if trades.empty or max_charts <= 0:
        return 0

    selected = np.unique(np.linspace(0, len(trades) - 1, min(max_charts, len(trades))).astype(int))
    for number, row_idx in enumerate(selected, 1):
        trade = trades.iloc[int(row_idx)]
        path = plot_trade(df, P, trade, number, outdir, pair_label)
        print("   chart:", path)
    return len(selected)


def no_lookahead_check(df, pair, rules, full_orders, cuts=5):
    """Compare decisions selected by each cut with the same decisions in the full run."""
    keys = ["sweep_idx", "mss_idx", "selected_idx", "direction", "window",
            "fvg_c1", "fvg_c2", "fvg_c3", "entry", "sl", "tp", "fvg_rank", "fvg_score"]
    checks = []
    if len(df) < 10:
        return [("not enough candles for truncation checks", False)]
    cut_points = np.unique(np.linspace(max(5, int(len(df) * 0.25)), len(df) - 1, cuts).astype(int))
    for cut in cut_points:
        part = sb.scan(sb.prepare(df.iloc[:cut + 1], rules), pair, rules)
        expected = full_orders[full_orders["selected_idx"] <= cut][keys].reset_index(drop=True)
        actual = part[part["selected_idx"] <= cut][keys].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
            ok = True
        except AssertionError:
            ok = False
        checks.append((f"no-lookahead through candle {cut}: {len(actual)} vs {len(expected)} selected orders", ok))
    return checks


def print_summary(orders, trades):
    stats = orders.attrs.get("stats", {})
    print("\nSilver Bullet order funnel")
    for key, label in (
        ("sweeps", "liquidity sweeps inside Silver Bullet windows"),
        ("mss", "sweeps paired with same-window MSS"),
        ("no_mss", "sweeps without a matching MSS"),
        ("no_displacement", "MSS rejected: insufficient displacement"),
        ("no_fvg_or_valid_target", "no fresh FVG with an opposing 1:3 target"),
        ("orders", "ranked limit orders placed"),
        ("filled", "orders filled inside their window"),
        ("expired", "unfilled orders expired at window end"),
        ("unresolved_at_data_end", "orders unresolved because the data ended early"),
    ):
        print(f"  {label:55} {stats.get(key, 0)}")

    if not orders.empty:
        print("\nOrder status:", orders["order_status"].value_counts(dropna=False).to_dict())
        order_columns = ["time", "window", "direction", "sweep_sources", "fvg_pips", "fvg_entry_mode",
                         "fvg_rank", "fvg_score", "entry", "sl", "tp", "rr", "order_status"]
        available_orders = [column for column in order_columns if column in orders.columns]
        print("\nSelected orders (one row per setup):")
        print(orders[available_orders].head(30).to_string(
            index=False, float_format=lambda value: f"{value:.5f}"))

    long_count = int((trades["direction"] == "bull").sum()) if "direction" in trades else 0
    short_count = int((trades["direction"] == "bear").sum()) if "direction" in trades else 0
    outcomes = trades["outcome"].value_counts(dropna=False).to_dict() if "outcome" in trades else {}
    print("\nTrades (only orders that were actually filled)")
    print(f"  trades: {len(trades)}  (long {long_count}, short {short_count}) | outcomes {outcomes}")
    if trades.empty:
        print("  no filled trades")
        return

    closed = trades[trades["outcome"].notna()]
    wins = int((closed["outcome"] == "TP").sum())
    realized = closed["realized_r"].dropna().to_numpy(float)
    if len(closed):
        print(f"  closed {len(closed)} | win rate {wins / len(closed):.1%} | "
              f"expectancy {realized.mean():+.2f} R per closed trade | net {realized.sum():+.1f} R")
    open_count = int(trades["outcome"].isna().sum())
    if open_count:
        print(f"  still open at data end: {open_count}")

    print(f"  median RR {trades['rr'].median():.2f} | median stop {trades['sl_pips'].median():.1f} pips | "
          f"median target {trades['tp_pips'].median():.1f} pips | median FVG {trades['fvg_pips'].median():.1f} pips")
    for direction, group in trades.groupby("direction"):
        direction_closed = group[group["outcome"].notna()]
        if len(direction_closed):
            r_values = direction_closed["realized_r"].dropna().to_numpy(float)
            label = "long" if direction == "bull" else "short"
            print(f"  {label:5} {len(group):4} trades | win rate "
                  f"{(direction_closed['outcome'] == 'TP').mean():.1%} | "
                  f"mean {r_values.mean():+.2f} R")

    columns = ["time", "window", "direction", "sweep_sources", "entry", "sl", "tp", "rr",
               "fvg_rank", "outcome", "realized_r"]
    available = [column for column in columns if column in trades.columns]
    print("\nTrade table:")
    print(trades[available].head(20).to_string(index=False, float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description="Review the ICT Silver Bullet M5 strategy")
    parser.add_argument("--pair", default=DEFAULT_PAIR, help="configured pair for MT5, e.g. XAUUSD")
    parser.add_argument("--days", type=int, default=180, help="history days when loading from MT5")
    parser.add_argument("--csv", help="offline M5 CSV with time, open, high, low, close columns")
    parser.add_argument("--pip", type=float, help="pip size for --csv input")
    parser.add_argument("--outdir", default=DEFAULT_OUT, help="chart output directory")
    parser.add_argument("--charts", type=int, default=MAX_CHARTS, help="maximum number of trade charts")
    parser.add_argument("--min-rr", type=float, default=3.0)
    parser.add_argument("--stop-buffer-pips", type=float, default=2.0)
    parser.add_argument("--equal-tolerance-pips", type=float, default=2.0)
    parser.add_argument("--min-displacement-atr", type=float, default=1.0)
    args = parser.parse_args()

    if args.csv:
        df, pair = load_csv(args.csv, args.pip)
    else:
        df, pair = load_mt5(args.pair, args.days)

    rules = sb.SilverBulletRules(
        min_rr=args.min_rr,
        stop_buffer_pips=args.stop_buffer_pips,
        equal_level_tolerance_pips=args.equal_tolerance_pips,
        min_displacement_atr=args.min_displacement_atr,
    )
    P = sb.prepare(df, rules)
    orders = sb.scan(P, pair, rules)
    trades = simulate_filled_orders(P["df"], orders)

    pair_label = args.pair if not args.csv else os.path.basename(args.csv)
    if len(P["df"]):
        first_time = pd.Timestamp(P["df"]["time"].iat[0])
        last_time = pd.Timestamp(P["df"]["time"].iat[-1])
        days = (last_time - first_time).total_seconds() / 86400
        period = f"{first_time:%Y-%m-%d} to {last_time:%Y-%m-%d} ({days:.0f} days)"
    else:
        period = "no candle data"
    print(f"\nSilver Bullet review: {pair_label} M5, {len(P['df'])} candles, {period}, pip size {pair.pip_size}")
    print("Windows: London 03:00-04:00, NY AM 10:00-11:00, NY PM 14:00-15:00 (America/New_York)")
    print("Rules:", rules)
    print_summary(orders, trades)

    P["plot_fvg"] = add_fvg_mitigation_state(P["df"], P["fvg"])
    charts = make_charts(P["df"], P, trades, pair_label, args.outdir, args.charts)
    print(f"\n{charts} trade charts saved to {args.outdir}/ (trade_01.png ...)")
    if not trades.empty:
        os.makedirs(args.outdir, exist_ok=True)
        output_path = os.path.join(args.outdir, "trades.csv")
        trades.to_csv(output_path, index=False)
        print(f"trade table saved to {output_path}")

    for label, ok in no_lookahead_check(P["df"], pair, rules, orders):
        print(f"{'PASS' if ok else 'FAIL'}  {label}")


if __name__ == "__main__":
    main()
