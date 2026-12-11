from datetime import date, datetime, timezone
import unittest

from strategy.silver_bullet import choose_target, window_bounds
from strategy.silver_bullet_fvg import entry_price, rank_candidates


class SilverBulletWindowTests(unittest.TestCase):
    def test_new_york_windows_follow_daylight_saving_time(self):
        winter_start, winter_end = window_bounds(date(2026, 1, 15), "ny_am")
        summer_start, summer_end = window_bounds(date(2026, 7, 15), "ny_am")

        self.assertEqual(winter_start.astimezone(timezone.utc), datetime(2026, 1, 15, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(winter_end.astimezone(timezone.utc), datetime(2026, 1, 15, 16, 0, tzinfo=timezone.utc))
        self.assertEqual(summer_start.astimezone(timezone.utc), datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc))
        self.assertEqual(summer_end.astimezone(timezone.utc), datetime(2026, 7, 15, 15, 0, tzinfo=timezone.utc))

    def test_all_three_windows_have_one_hour_duration(self):
        for name in ("london", "ny_am", "ny_pm"):
            start, end = window_bounds(date(2026, 12, 9), name)
            self.assertEqual((end - start).total_seconds(), 3600)


class SilverBulletFvgTests(unittest.TestCase):
    def test_small_bullish_fvg_uses_near_edge(self):
        size, entry, mode = entry_price(1.1000, 1.1020, "bull", 0.0001)
        self.assertAlmostEqual(size, 20.0)
        self.assertAlmostEqual(entry, 1.1020)
        self.assertEqual(mode, "near_edge")

    def test_small_bearish_fvg_uses_near_edge(self):
        _, entry, mode = entry_price(1.1000, 1.1020, "bear", 0.0001)
        self.assertAlmostEqual(entry, 1.1000)
        self.assertEqual(mode, "near_edge")

    def test_fvg_over_40_pips_uses_midpoint(self):
        size, entry, mode = entry_price(1.1000, 1.1050, "bull", 0.0001)
        self.assertAlmostEqual(size, 50.0)
        self.assertAlmostEqual(entry, 1.1025)
        self.assertEqual(mode, "midpoint")

    def test_exactly_40_pips_still_uses_near_edge(self):
        _, entry, mode = entry_price(1.1000, 1.1040, "bull", 0.0001)
        self.assertAlmostEqual(entry, 1.1040)
        self.assertEqual(mode, "near_edge")

    def test_candidate_ranking_prefers_higher_composite_score(self):
        import pandas as pd

        candidates = pd.DataFrame([
            dict(candidate="A", displacement_atr=1.2, mss_quality=0.4, rr=3.2,
                 freshness_bars=1, fvg_atr_ratio=0.3),
            dict(candidate="B", displacement_atr=2.5, mss_quality=0.9, rr=5.0,
                 freshness_bars=0, fvg_atr_ratio=0.7),
        ])
        ranked = rank_candidates(candidates)
        self.assertEqual(ranked.iloc[0]["candidate"], "B")
        self.assertGreater(ranked.iloc[0]["score"], ranked.iloc[1]["score"])


class SilverBulletTargetTests(unittest.TestCase):
    def test_nearest_target_below_minimum_rr_is_skipped(self):
        targets = [
            dict(price=1.1010, source="recent_swing"),
            dict(price=1.1060, source="previous_day_high"),
        ]
        chosen = choose_target(targets, entry=1.1000, sl=1.0980, direction="bull", min_rr=3.0)
        self.assertEqual(chosen["source"], "previous_day_high")
        self.assertAlmostEqual(chosen["rr"], 3.0)

    def test_no_target_meeting_three_to_one_returns_none(self):
        chosen = choose_target(
            [dict(price=1.1040, source="equal_highs")],
            entry=1.1000, sl=1.0985, direction="bull", min_rr=3.0,
        )
        self.assertIsNone(chosen)

    def test_target_must_be_on_opposing_side(self):
        chosen = choose_target(
            [dict(price=1.0990, source="recent_swing")],
            entry=1.1000, sl=1.0980, direction="bull", min_rr=3.0,
        )
        self.assertIsNone(chosen)


if __name__ == "__main__":
    unittest.main()

class SilverBulletLifecycleTests(unittest.TestCase):
    def test_selected_fvg_is_locked_and_runner_up_is_not_activated(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        import pandas as pd

        from strategy import silver_bullet as sb

        local = pd.Series(pd.date_range("2026-07-15 09:00", periods=25, freq="5min", tz="America/New_York"))
        utc_naive = local.dt.tz_convert("UTC").dt.tz_localize(None)
        df = pd.DataFrame({
            "time": utc_naive,
            "open": np.full(25, 1.1080),
            "high": np.full(25, 1.1150),
            "low": np.full(25, 1.1050),
            "close": np.full(25, 1.1100),
        })
        df.loc[14, ["low", "close"]] = [1.1000, 1.1060]  # the sweep candle
        df.loc[18, ["open", "high", "low", "close"]] = [1.1060, 1.1120, 1.1050, 1.1110]  # MSS close

        sweep = {
            "idx": 14, "direction": "bull", "window": "ny_am",
            "window_start": sb.window_bounds(date(2026, 7, 15), "ny_am")[0],
            "window_end": sb.window_bounds(date(2026, 7, 15), "ny_am")[1],
            "sources": ["previous_day_low"],
            "levels": [dict(source="previous_day_low", price=1.0990)],
        }
        events = pd.DataFrame([{
            "idx": 18, "time": df.time.iat[18], "direction": "bull", "type": "MSS",
            "broken_idx": 10, "level": 1.1050, "origin_idx": 15, "leg_atr": 2.0,
        }])
        swings = pd.DataFrame([{
            "idx": 8, "time": df.time.iat[8], "price": 1.1300,
            "kind": "high", "confirmed_idx": 10,
        }])
        fvgs = pd.DataFrame([
            # This is the stronger candidate: lower entry, higher RR, and more recent.
            dict(c1=18, c2=18, c3=19, time=df.time.iat[18], direction="bull",
                 bottom=1.1000, top=1.1040, size=0.0040),
            # This runner-up would fill, but must not replace the selected FVG.
            dict(c1=16, c2=16, c3=17, time=df.time.iat[16], direction="bull",
                 bottom=1.1020, top=1.1060, size=0.0040),
        ])
        prepared = {
            "df": df, "local_time": local, "sw": swings, "events": events,
            "fvg": fvgs, "atr": np.full(25, 0.0010),
        }

        with patch("strategy.silver_bullet._detect_sweeps", return_value=[sweep]):
            orders = sb.scan(prepared, SimpleNamespace(pip_size=0.0001))

        self.assertEqual(len(orders), 1)
        order = orders.iloc[0]
        self.assertEqual(order.order_status, "expired")
        self.assertEqual(int(order.fvg_c3), 19)
        self.assertIsNone(order.fill_idx)
        self.assertEqual(int(order.fvg_rank), 1)

    def test_sweep_at_the_window_boundary_is_not_actionable(self):
        import pandas as pd

        from strategy.silver_bullet import DEFAULT_RULES, _detect_sweeps, window_bounds

        local = pd.Series(pd.date_range("2026-07-15 03:45", periods=3, freq="5min", tz="America/New_York"))
        utc_naive = local.dt.tz_convert("UTC").dt.tz_localize(None)
        df = pd.DataFrame({
            "time": utc_naive,
            "open": [1.1000] * 3,
            "high": [1.1010, 1.1010, 1.1060],
            "low": [1.0990] * 3,
            "close": [1.1000, 1.1000, 1.1040],
        })
        swings = pd.DataFrame([{
            "idx": 0, "time": df.time.iat[0], "price": 1.1050,
            "kind": "high", "confirmed_idx": 1,
        }])
        start, end = window_bounds(date(2026, 7, 15), "london")
        # Candle 2 opens at 03:55, but only closes at the 04:00 window boundary.
        window_by_idx = {2: {"name": "london", "start": start, "end": end}}
        sweeps = _detect_sweeps(df, local, window_by_idx, swings, 0.0001, DEFAULT_RULES)
        self.assertEqual(sweeps, [])

    def test_recent_swing_high_sweep_is_recorded_with_its_source(self):
        import pandas as pd

        from strategy.silver_bullet import DEFAULT_RULES, _detect_sweeps, window_bounds

        local = pd.Series(pd.date_range("2026-07-15 03:40", periods=4, freq="5min", tz="America/New_York"))
        utc_naive = local.dt.tz_convert("UTC").dt.tz_localize(None)
        df = pd.DataFrame({
            "time": utc_naive,
            "open": [1.1000] * 4,
            "high": [1.1050, 1.1010, 1.1060, 1.1010],
            "low": [1.0990] * 4,
            "close": [1.1000, 1.1000, 1.1040, 1.1000],
        })
        swings = pd.DataFrame([{
            "idx": 0, "time": df.time.iat[0], "price": 1.1050,
            "kind": "high", "confirmed_idx": 1,
        }])
        start, end = window_bounds(date(2026, 7, 15), "london")
        window_by_idx = {2: {"name": "london", "start": start, "end": end}}
        sweeps = _detect_sweeps(df, local, window_by_idx, swings, 0.0001, DEFAULT_RULES)
        self.assertEqual(len(sweeps), 1)
        self.assertEqual(sweeps[0]["direction"], "bear")
        self.assertIn("recent_swing_high", sweeps[0]["sources"])

class SilverBulletLiquiditySourceTests(unittest.TestCase):
    def test_monday_previous_day_uses_fridays_completed_ny_trading_day(self):
        import numpy as np
        import pandas as pd

        from strategy.silver_bullet import _session_levels

        thursday_friday = pd.date_range(
            "2026-07-09 17:00", "2026-07-10 16:55", freq="5min", tz="America/New_York"
        )
        monday = pd.DatetimeIndex([pd.Timestamp("2026-07-13 03:00", tz="America/New_York")])
        local = pd.Series(thursday_friday.append(monday))
        high = np.full(len(local), 1.1000)
        low = np.full(len(local), 1.0000)
        friday_high_idx = int(np.flatnonzero((local.dt.date == date(2026, 7, 10)).to_numpy())[0])
        high[friday_high_idx] = 1.2000

        levels = _session_levels(local, high, low, date(2026, 7, 13), "ny_am")
        previous_day_high = next(x for x in levels if x["source"] == "previous_day_high")
        self.assertAlmostEqual(previous_day_high["price"], 1.2000)
        self.assertEqual(local.iloc[previous_day_high["known_idx"]].date(), date(2026, 7, 10))

    def test_previous_day_previous_session_swings_and_equal_pools_are_available(self):
        import numpy as np
        import pandas as pd

        from strategy.silver_bullet import DEFAULT_RULES, _liquidity_levels_at

        local = pd.Series(pd.date_range(
            "2026-07-13 17:00", "2026-07-15 10:10", freq="5min", tz="America/New_York"
        ))
        utc_naive = local.dt.tz_convert("UTC").dt.tz_localize(None)
        high = np.full(len(local), 1.1000)
        low = np.full(len(local), 1.0000)

        previous_day = (local.dt.date == date(2026, 7, 13)) & (local.dt.hour == 18)
        high[np.flatnonzero(previous_day.to_numpy())[0]] = 1.2000
        low[np.flatnonzero(previous_day.to_numpy())[1]] = 0.9000

        london = (local.dt.date == date(2026, 7, 15)) & (local.dt.hour == 1)
        high[np.flatnonzero(london.to_numpy())[0]] = 1.1500
        low[np.flatnonzero(london.to_numpy())[1]] = 1.0500

        swings = pd.DataFrame([
            dict(idx=100, time=utc_naive.iloc[100], price=1.2100, kind="high", confirmed_idx=102),
            dict(idx=130, time=utc_naive.iloc[130], price=1.2101, kind="high", confirmed_idx=132),
            dict(idx=160, time=utc_naive.iloc[160], price=0.8801, kind="low", confirmed_idx=162),
            dict(idx=190, time=utc_naive.iloc[190], price=0.8800, kind="low", confirmed_idx=192),
        ])
        target_time = pd.Timestamp("2026-07-15 10:05", tz="America/New_York")
        idx = int(np.flatnonzero((local == target_time).to_numpy())[0])
        levels = _liquidity_levels_at(idx, "ny_am", local, high, low, swings,
                                      0.0001, DEFAULT_RULES)
        sources = {x["source"] for x in levels}

        self.assertIn("previous_day_high", sources)
        self.assertIn("previous_day_low", sources)
        self.assertIn("previous_london_high", sources)
        self.assertIn("previous_london_low", sources)
        self.assertIn("recent_swing_high", sources)
        self.assertIn("recent_swing_low", sources)
        self.assertIn("equal_highs", sources)
        self.assertIn("equal_lows", sources)
