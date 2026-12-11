"""ICT Silver Bullet strategy on 5-minute candles.

The strategy scans the three New York Silver Bullet windows, detects sweeps of
pre-existing liquidity, requires a same-window MSS with displacement, and
selects one ranked FVG from that MSS impulse leg. Pending orders expire at the
end of their originating window; a selected FVG is never replaced by a runner-up.

Candle ``time`` values follow the repository contract: naive timestamps are UTC
candle-open times. All session calculations are converted to America/New_York.
"""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.silver_bullet_fvg import entry_price, rank_candidates
from structure.choch_mss import find_structure
from structure.fvg import find_fvgs
from structure.swings import find_swings
from structure.utils import atr


NEW_YORK = ZoneInfo("America/New_York")
ENTRY_TIMEFRAME_MINUTES = 5
WINDOW_TIMES = {
    "london": (time(3, 0), time(4, 0)),
    "ny_am": (time(10, 0), time(11, 0)),
    "ny_pm": (time(14, 0), time(15, 0)),
}
PREVIOUS_SESSION = {"london": "asia", "ny_am": "london", "ny_pm": "ny_am"}
SESSION_TIMES = {
    "asia": (time(19, 0), time(0, 0)),       # previous calendar day 19:00 -> current day 00:00
    "london": (time(0, 0), time(5, 0)),
    "ny_am": (time(7, 0), time(12, 0)),
}


@dataclass(frozen=True)
class SilverBulletRules:
    """Strategy-specific thresholds. Price pip size is supplied by PairConfig."""

    min_rr: float = 3.0
    stop_buffer_pips: float = 2.0
    equal_level_tolerance_pips: float = 2.0
    swing_n: int = 2
    swing_lookback_bars: int = 2000
    min_displacement_atr: float = 1.0
    fvg_min_atr: float = 0.3
    big_fvg_pips: float = 40.0
    atr_period: int = 14


DEFAULT_RULES = SilverBulletRules()

ORDER_COLS = [
    "time", "idx", "direction", "window", "window_start", "window_end",
    "sweep_idx", "sweep_time", "sweep_sources", "sweep_levels", "sweep_extreme",
    "mss_idx", "mss_time", "mss_level", "mss_leg_atr", "mss_quality",
    "fvg_c1", "fvg_c2", "fvg_c3", "fvg_bottom", "fvg_top", "fvg_pips",
    "fvg_atr_ratio", "fvg_entry_mode", "fvg_rank", "fvg_score", "candidate_count",
    "entry", "sl", "tp", "tp_source", "rr", "sl_pips", "tp_pips",
    "selected_idx", "fill_idx", "order_status", "expiry_time",
]


def window_bounds(day, window_name):
    """Return timezone-aware New York start/end datetimes for a named window."""
    if window_name not in WINDOW_TIMES:
        raise ValueError(f"window_name must be one of {tuple(WINDOW_TIMES)}")
    if isinstance(day, str):
        day = date.fromisoformat(day)
    start_time, end_time = WINDOW_TIMES[window_name]
    start = datetime.combine(day, start_time, tzinfo=NEW_YORK)
    end = datetime.combine(day, end_time, tzinfo=NEW_YORK)
    return start, end


def choose_target(targets, entry, sl, direction, min_rr=3.0):
    """Choose the nearest opposing liquidity target that meets the minimum RR."""
    if direction not in ("bull", "bear"):
        raise ValueError("direction must be 'bull' or 'bear'")
    entry, sl = float(entry), float(sl)
    risk = abs(entry - sl)
    if risk <= 0:
        return None

    valid = []
    for target in targets:
        price = float(target["price"])
        distance = price - entry if direction == "bull" else entry - price
        if distance <= 0:
            continue
        rr = distance / risk
        if rr + 1e-9 >= min_rr:
            chosen = dict(target)
            chosen["rr"] = rr
            valid.append(chosen)
    if not valid:
        return None
    return min(valid, key=lambda x: (abs(float(x["price"]) - entry), str(x.get("source", ""))))


def _ny_times(df):
    """Convert repository UTC candle-open timestamps to America/New_York."""
    return pd.to_datetime(df["time"], utc=True).dt.tz_convert(NEW_YORK)


def _window_by_index(local_times):
    found = {}
    for i, stamp in enumerate(local_times):
        day = stamp.date()
        for name in WINDOW_TIMES:
            start, end = window_bounds(day, name)
            if start <= stamp < end:
                found[i] = {"name": name, "start": start, "end": end}
                break
    return found


def _period_levels(local_times, high, low, start, end, prefix):
    mask = (local_times >= pd.Timestamp(start)) & (local_times < pd.Timestamp(end))
    idxs = np.flatnonzero(mask.to_numpy())
    if not len(idxs):
        return []
    last_idx = int(idxs[-1])
    rows = []
    for side, values in (("high", high), ("low", low)):
        offset = int(np.argmax(values[idxs]) if side == "high" else np.argmin(values[idxs]))
        source_idx = int(idxs[offset])
        rows.append({
            "side": side,
            "price": float(values[source_idx]),
            "source": f"{prefix}_{side}",
            "source_idx": source_idx,
            "known_idx": last_idx,
            "members": 1,
        })
    return rows


def _session_levels(local_times, high, low, day, window_name):
    """Prior NY trading day (17:00-17:00) and the previous named session.

    Monday setups use Friday's completed 17:00 NY close as the previous day;
    the weekend is not treated as a separate trading day.
    """
    previous_day = day - timedelta(days=1)
    while previous_day.weekday() >= 5:  # Saturday/Sunday: step back to Friday.
        previous_day -= timedelta(days=1)
    end = datetime.combine(previous_day, time(17, 0), tzinfo=NEW_YORK)
    start = end - timedelta(days=1)
    levels = _period_levels(local_times, high, low, start, end, "previous_day")

    session_name = PREVIOUS_SESSION[window_name]
    start_time, end_time = SESSION_TIMES[session_name]
    session_day = day - timedelta(days=1) if session_name == "asia" else day
    session_start = datetime.combine(session_day, start_time, tzinfo=NEW_YORK)
    session_end_day = day if session_name == "asia" else day
    session_end = datetime.combine(session_end_day, end_time, tzinfo=NEW_YORK)
    if session_name == "asia":
        # The 19:00 -> 00:00 range crosses midnight.
        session_end = datetime.combine(day, time(0, 0), tzinfo=NEW_YORK)
    levels.extend(_period_levels(local_times, high, low, session_start, session_end,
                                 f"previous_{session_name}"))
    return levels


def _level_untouched(level, until_idx, high, low, include_until=False):
    """Whether a known liquidity level has remained untaken through ``until_idx``."""
    start = max(int(level["known_idx"]), int(level["source_idx"])) + 1
    end = int(until_idx) + (1 if include_until else 0)
    if end <= start:
        return True
    segment = high[start:end] if level["side"] == "high" else low[start:end]
    if not len(segment):
        return True
    return not (np.any(segment >= level["price"]) if level["side"] == "high"
                else np.any(segment <= level["price"]))


def _swing_levels(swings, idx, high, low, rules):
    levels = []
    recent = swings[(swings["confirmed_idx"] < idx)
                    & (swings["idx"] >= idx - rules.swing_lookback_bars)]
    for swing in recent.itertuples(index=False):
        side = str(swing.kind)
        level = {
            "side": side,
            "price": float(swing.price),
            "source": f"recent_swing_{side}",
            "source_idx": int(swing.idx),
            "known_idx": int(swing.confirmed_idx),
            "members": 1,
        }
        if _level_untouched(level, idx, high, low):
            levels.append(level)
    return levels


def _equal_levels(swings, idx, pip_size, high, low, rules):
    """Build equal-high/low pools from at least two prior confirmed, untaken swings."""
    tolerance = rules.equal_level_tolerance_pips * pip_size
    if tolerance <= 0:
        return []
    levels = []
    recent = swings[(swings["confirmed_idx"] < idx)
                    & (swings["idx"] >= idx - rules.swing_lookback_bars)]

    for side in ("high", "low"):
        points = []
        for swing in recent[recent["kind"] == side].itertuples(index=False):
            level = {
                "side": side,
                "price": float(swing.price),
                "source": f"recent_swing_{side}",
                "source_idx": int(swing.idx),
                "known_idx": int(swing.confirmed_idx),
                "members": 1,
            }
            if _level_untouched(level, idx, high, low):
                points.append(level)
        points.sort(key=lambda x: x["price"])
        clusters = []
        for point in points:
            if not clusters or point["price"] - clusters[-1][0]["price"] > tolerance:
                clusters.append([point])
            else:
                clusters[-1].append(point)
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            # Use the outer edge as the pool price: all clustered highs/lows must be taken.
            price = max(x["price"] for x in cluster) if side == "high" else min(x["price"] for x in cluster)
            level = {
                "side": side,
                "price": price,
                "source": "equal_highs" if side == "high" else "equal_lows",
                "source_idx": max(x["source_idx"] for x in cluster),
                "known_idx": max(x["known_idx"] for x in cluster),
                "members": len(cluster),
            }
            if _level_untouched(level, idx, high, low):
                levels.append(level)
    return levels


def _liquidity_levels_at(idx, window_name, local_times, high, low, swings, pip_size, rules):
    day = local_times.iloc[idx].date()
    levels = _session_levels(local_times, high, low, day, window_name)
    levels.extend(_swing_levels(swings, idx, high, low, rules))
    levels.extend(_equal_levels(swings, idx, pip_size, high, low, rules))
    return [level for level in levels if int(level["known_idx"]) < idx]


def _detect_sweeps(df, local_times, window_by_idx, swings, pip_size, rules):
    high, low, close = (df[col].to_numpy(float) for col in ("high", "low", "close"))
    sweeps = []
    for idx, window in window_by_idx.items():
        # A sweep becomes known at candle close. Do not accept a signal that closes at
        # the window boundary, because no time remains to stage an order in that window.
        close_time = local_times.iloc[idx] + timedelta(minutes=ENTRY_TIMEFRAME_MINUTES)
        if close_time >= window["end"]:
            continue
        levels = _liquidity_levels_at(idx, window["name"], local_times, high, low,
                                      swings, pip_size, rules)
        for direction, side, pierced, returned in (
            ("bear", "high", high[idx], close[idx]),
            ("bull", "low", low[idx], close[idx]),
        ):
            hit = []
            for level in levels:
                if level["side"] != side or not _level_untouched(level, idx, high, low):
                    continue
                swept = pierced > level["price"] if side == "high" else pierced < level["price"]
                closed_back = returned < level["price"] if side == "high" else returned > level["price"]
                if swept and closed_back:
                    hit.append(level)
            if hit:
                sources = sorted({x["source"] for x in hit})
                sweeps.append({
                    "idx": int(idx),
                    "direction": direction,
                    "window": window["name"],
                    "window_start": window["start"],
                    "window_end": window["end"],
                    "sources": sources,
                    "levels": hit,
                })
    return sweeps


def _mss_sweep_pairs(sweeps, events, window_by_idx):
    """Assign each same-window MSS to the most recent preceding same-direction sweep."""
    assigned = set()
    pairs = []
    if events.empty:
        return pairs
    for event in events[events["type"] == "MSS"].sort_values("idx").itertuples(index=False):
        event_idx = int(event.idx)
        window = window_by_idx.get(event_idx)
        if window is None:
            continue
        eligible = [s for s in sweeps if s["idx"] < event_idx
                    and s["direction"] == event.direction
                    and s["window"] == window["name"]
                    and (s["idx"], s["direction"]) not in assigned]
        if not eligible:
            continue
        sweep = max(eligible, key=lambda x: x["idx"])
        assigned.add((sweep["idx"], sweep["direction"]))
        pairs.append((sweep, event))
    return pairs


def _fvg_is_fresh(fvg, selection_idx, direction, high, low):
    start = int(fvg.c3) + 1
    end = int(selection_idx) + 1
    if end <= start:
        return True
    if direction == "bull":
        return not np.any(low[start:end] <= float(fvg.top))
    return not np.any(high[start:end] >= float(fvg.bottom))


def _candidate_fvgs(sweep, event, window, P, pair, rules, atr_values, high, low):
    df, fv = P["df"], P["fvg"]
    local_times = P["local_time"]
    sweep_idx, mss_idx = int(sweep["idx"]), int(event.idx)
    leg_start = max(sweep_idx, int(event.origin_idx))
    candidates = fv[(fv["direction"] == event.direction)
                    & (fv["c1"] >= leg_start)
                    & (fv["c2"] <= mss_idx)
                    & (fv["c3"] <= mss_idx + 1)].copy()
    candidates = candidates[
        candidates["c1"].map(lambda x: local_times.iloc[int(x)] >= window["start"])
        & candidates["c3"].map(lambda x: local_times.iloc[int(x)] < window["end"])
        & candidates["c3"].map(lambda x: local_times.iloc[int(x)] + timedelta(minutes=ENTRY_TIMEFRAME_MINUTES)
                               < window["end"])
    ]
    if candidates.empty:
        return None, [], max(mss_idx, mss_idx + 1)

    selection_idx = max(mss_idx, int(candidates["c3"].max()))
    selection_time = local_times.iloc[selection_idx] + timedelta(minutes=ENTRY_TIMEFRAME_MINUTES)
    if selection_time >= window["end"]:
        return None, [], selection_idx

    bull = event.direction == "bull"
    sweep_extreme = float(df["low"].iat[sweep_idx] if bull else df["high"].iat[sweep_idx])
    sl = (sweep_extreme - rules.stop_buffer_pips * pair.pip_size if bull
          else sweep_extreme + rules.stop_buffer_pips * pair.pip_size)
    target_levels = _liquidity_levels_at(selection_idx, window["name"], local_times,
                                         high, low, P["sw"], pair.pip_size, rules)
    target_levels = [x for x in target_levels if x["side"] == ("high" if bull else "low")
                     and _level_untouched(x, selection_idx, high, low, include_until=True)]

    close = df["close"].to_numpy(float)
    atr_mss = float(atr_values[mss_idx]) if np.isfinite(atr_values[mss_idx]) else np.nan
    break_distance = ((close[mss_idx] - float(event.level)) if bull
                      else (float(event.level) - close[mss_idx]))
    mss_quality = max(0.0, break_distance / atr_mss) if np.isfinite(atr_mss) and atr_mss > 0 else 0.0
    displacement = float(event.leg_atr) if np.isfinite(event.leg_atr) else 0.0

    rows = []
    for fvg in candidates.itertuples(index=False):
        if not _fvg_is_fresh(fvg, selection_idx, event.direction, high, low):
            continue
        size_pips, entry, mode = entry_price(fvg.bottom, fvg.top, event.direction,
                                             pair.pip_size, rules.big_fvg_pips)
        target = choose_target(target_levels, entry, sl, event.direction, rules.min_rr)
        if target is None:
            continue
        atr_fvg = float(atr_values[int(fvg.c3)]) if np.isfinite(atr_values[int(fvg.c3)]) else np.nan
        size_atr = float(fvg.size) / atr_fvg if np.isfinite(atr_fvg) and atr_fvg > 0 else 0.0
        rows.append({
            "c1": int(fvg.c1), "c2": int(fvg.c2), "c3": int(fvg.c3),
            "bottom": float(fvg.bottom), "top": float(fvg.top), "size": float(fvg.size),
            "size_pips": size_pips, "entry": float(entry), "entry_mode": mode,
            "sl": float(sl), "tp": float(target["price"]), "tp_source": target["source"],
            "rr": float(target["rr"]), "sl_pips": abs(entry - sl) / pair.pip_size,
            "tp_pips": abs(float(target["price"]) - entry) / pair.pip_size,
            "displacement_atr": displacement, "mss_quality": mss_quality,
            "freshness_bars": selection_idx - int(fvg.c3), "fvg_atr_ratio": size_atr,
            "atr_fvg": atr_fvg,
        })
    return selection_idx, rows, selection_idx


def prepare(df, rules=DEFAULT_RULES):
    """Build the 5-minute structure tables used by ``scan``.

    Input candles must be chronological UTC-open candles with columns
    ``time, open, high, low, close``. Naive ``time`` values are interpreted as UTC.
    """
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"candle table is missing columns: {sorted(missing)}")
    out = df.reset_index(drop=True).copy()
    utc = pd.to_datetime(out["time"], utc=True)
    if not utc.is_monotonic_increasing:
        raise ValueError("5-minute candles must be sorted by time ascending")
    if utc.duplicated().any():
        raise ValueError("5-minute candle times must be unique")
    out["time"] = pd.to_datetime(out["time"])
    if len(out) == 0:
        empty_sw = pd.DataFrame(columns=["idx", "time", "price", "kind", "confirmed_idx"])
        empty_ev = pd.DataFrame(columns=["idx", "time", "direction", "type", "broken_idx", "level",
                                         "origin_idx", "leg_atr"])
        return {"df": out, "local_time": pd.Series(dtype="datetime64[ns, America/New_York]"),
                "sw": empty_sw, "events": empty_ev,
                "fvg": pd.DataFrame(columns=["c1", "c2", "c3", "time", "direction", "bottom", "top", "size"]),
                "atr": np.array([], dtype=float)}

    local_times = _ny_times(out)
    swings = find_swings(out, rules.swing_n)
    events = find_structure(out, swings, atr_period=rules.atr_period)
    fvgs = find_fvgs(out, min_atr_mult=rules.fvg_min_atr, atr_period=rules.atr_period)
    atr_values = atr(out, rules.atr_period).to_numpy(float)
    return {"df": out, "local_time": local_times, "sw": swings, "events": events,
            "fvg": fvgs, "atr": atr_values}


def scan(P, pair, rules=DEFAULT_RULES, log=None):
    """Return one row per selected Silver Bullet limit order, including expired orders.

    An order's FVG is selected once from the complete, knowable FVG set on its
    MSS impulse leg. The selected FVG is locked: no runner-up is activated if it
    is not filled. The order is active only until the end of that same NY window.
    """
    df = P["df"]
    if df.empty:
        out = pd.DataFrame(columns=ORDER_COLS)
        out.attrs["stats"] = {"sweeps": 0, "mss": 0, "orders": 0, "filled": 0, "expired": 0}
        return out
    if not hasattr(pair, "pip_size") or float(pair.pip_size) <= 0:
        raise ValueError("pair must provide a positive pip_size")

    local_times = P["local_time"]
    window_by_idx = _window_by_index(local_times)
    high, low = (df[col].to_numpy(float) for col in ("high", "low"))
    tm = df["time"].to_numpy()
    atr_values = P["atr"]
    sweeps = _detect_sweeps(df, local_times, window_by_idx, P["sw"], pair.pip_size, rules)
    pairs = _mss_sweep_pairs(sweeps, P["events"], window_by_idx)
    stats = {
        "sweeps": len(sweeps), "mss": len(pairs),
        "no_mss": max(0, len(sweeps) - len(pairs)), "no_displacement": 0,
        "no_fvg_or_valid_target": 0,
        "orders": 0, "filled": 0, "expired": 0, "unresolved_at_data_end": 0,
    }

    def note(idx, message):
        if log is not None:
            log.append((tm[min(max(int(idx), 0), len(tm) - 1)], message))

    orders = []
    for sweep, event in pairs:
        displacement = float(event.leg_atr) if np.isfinite(event.leg_atr) else 0.0
        if displacement < rules.min_displacement_atr:
            stats["no_displacement"] += 1
            note(event.idx, f"{sweep['window']} {sweep['direction']} sweep: MSS displacement "
                              f"{displacement:.2f} ATR is below {rules.min_displacement_atr:.2f}")
            continue

        window = {"name": sweep["window"], "start": sweep["window_start"], "end": sweep["window_end"]}
        selection_idx, candidate_rows, _ = _candidate_fvgs(
            sweep, event, window, P, pair, rules, atr_values, high, low)
        if not candidate_rows:
            stats["no_fvg_or_valid_target"] += 1
            note(event.idx, f"{window['name']} {sweep['direction']} setup: no fresh FVG on the MSS leg "
                             "with a valid opposing liquidity target at 1:3 or better")
            continue

        ranked = rank_candidates(pd.DataFrame(candidate_rows))
        chosen = ranked.iloc[0]
        selection_idx = int(selection_idx)
        selection_time = local_times.iloc[selection_idx] + timedelta(minutes=ENTRY_TIMEFRAME_MINUTES)
        end_idx = int(np.searchsorted(local_times.array.asi8, pd.Timestamp(window["end"]).value, side="left"))
        fill_idx = None
        bull = sweep["direction"] == "bull"
        for j in range(selection_idx + 1, min(end_idx, len(df))):
            if (low[j] <= float(chosen.entry)) if bull else (high[j] >= float(chosen.entry)):
                fill_idx = j
                break

        data_reaches_end = bool(len(local_times) and
                                local_times.iloc[-1] + timedelta(minutes=ENTRY_TIMEFRAME_MINUTES) >= window["end"])
        status = "filled" if fill_idx is not None else ("expired" if data_reaches_end else "unresolved")
        stats["orders"] += 1
        if status == "filled":
            stats["filled"] += 1
            note(fill_idx, f"{window['name']} {sweep['direction']} order filled at {chosen.entry:.5f}; "
                           f"FVG rank {int(chosen.candidate_rank)} score {chosen.score:.3f}")
        elif status == "expired":
            stats["expired"] += 1
            note(selection_idx, f"{window['name']} order expired at window end; selected FVG was not filled")
        else:
            stats["unresolved_at_data_end"] += 1
            note(selection_idx, f"{window['name']} order remains unresolved because the data ends before window expiry")

        source_names = ",".join(sweep["sources"])
        level_text = ";".join(f"{x['source']}={x['price']:.8g}" for x in sweep["levels"])
        row = {
            "time": tm[fill_idx] if fill_idx is not None else tm[selection_idx],
            "idx": fill_idx if fill_idx is not None else np.nan,
            "direction": sweep["direction"], "window": window["name"],
            "window_start": window["start"].isoformat(), "window_end": window["end"].isoformat(),
            "sweep_idx": int(sweep["idx"]), "sweep_time": tm[int(sweep["idx"])],
            "sweep_sources": source_names, "sweep_levels": level_text,
            "sweep_extreme": float(df["low"].iat[int(sweep["idx"])] if bull
                                    else df["high"].iat[int(sweep["idx"])]),
            "mss_idx": int(event.idx), "mss_time": tm[int(event.idx)],
            "mss_level": float(event.level), "mss_leg_atr": displacement,
            "mss_quality": float(chosen.mss_quality),
            "fvg_c1": int(chosen.c1), "fvg_c2": int(chosen.c2), "fvg_c3": int(chosen.c3),
            "fvg_bottom": float(chosen.bottom), "fvg_top": float(chosen.top),
            "fvg_pips": float(chosen.size_pips), "fvg_atr_ratio": float(chosen.fvg_atr_ratio),
            "fvg_entry_mode": chosen.entry_mode, "fvg_rank": int(chosen.candidate_rank),
            "fvg_score": float(chosen.score), "candidate_count": len(ranked),
            "entry": float(chosen.entry), "sl": float(chosen.sl), "tp": float(chosen.tp),
            "tp_source": chosen.tp_source, "rr": float(chosen.rr),
            "sl_pips": float(chosen.sl_pips), "tp_pips": float(chosen.tp_pips),
            "selected_idx": selection_idx, "fill_idx": fill_idx,
            "order_status": status, "expiry_time": window["end"].isoformat(),
        }
        orders.append(row)

    out = pd.DataFrame(orders, columns=ORDER_COLS)
    if len(out):
        out = out.sort_values(["selected_idx", "sweep_idx"], kind="stable").reset_index(drop=True)
    out.attrs["stats"] = stats
    return out
