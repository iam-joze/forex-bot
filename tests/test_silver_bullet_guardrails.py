import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from strategy import silver_bullet as sb


def prepared_frame(length=24, fill_idx=8, candle_range=0.0002, atr_value=0.0010):
    times = pd.date_range("2026-07-15 13:00", periods=length, freq="5min")
    close = np.full(length, 1.1000)
    high = close + candle_range / 2
    low = close - candle_range / 2
    df = pd.DataFrame({
        "time": times,
        "open": close.copy(),
        "high": high,
        "low": low,
        "close": close.copy(),
    })
    swings = pd.DataFrame(columns=["idx", "time", "price", "kind", "confirmed_idx"])
    fvgs = pd.DataFrame(columns=["c1", "c2", "c3", "direction", "bottom", "top", "size"])
    return {
        "df": df,
        "atr": np.full(length, atr_value, dtype=float),
        "guardrail_sw": swings,
        "fvg": fvgs,
    }


class SilverBulletPreFillGuardrailTests(unittest.TestCase):
    def test_two_confirmed_swings_before_fill_cancel_the_pullback(self):
        prepared = prepared_frame()
        prepared["guardrail_sw"] = pd.DataFrame([
            dict(idx=3, time=prepared["df"].time.iat[3], price=1.1010,
                 kind="high", confirmed_idx=5),
            dict(idx=5, time=prepared["df"].time.iat[5], price=1.0990,
                 kind="low", confirmed_idx=7),
        ])

        reason = sb._pre_fill_guardrail_reason(
            prepared, setup_start_idx=2, fill_idx=8, direction="bull",
            pip_size=0.0001, rules=sb.DEFAULT_RULES,
        )

        self.assertEqual(reason, "pullback_swings")

    def test_swing_confirmed_on_fill_candle_is_not_a_pullback_swing(self):
        prepared = prepared_frame()
        prepared["guardrail_sw"] = pd.DataFrame([
            dict(idx=3, time=prepared["df"].time.iat[3], price=1.1010,
                 kind="high", confirmed_idx=5),
            dict(idx=5, time=prepared["df"].time.iat[5], price=1.0990,
                 kind="low", confirmed_idx=8),
        ])

        reason = sb._pre_fill_guardrail_reason(
            prepared, setup_start_idx=2, fill_idx=8, direction="bull",
            pip_size=0.0001, rules=sb.DEFAULT_RULES,
        )

        self.assertIsNone(reason)

    def test_two_opposing_fvgs_of_at_least_30_pips_cancel_the_pullback(self):
        prepared = prepared_frame()
        prepared["fvg"] = pd.DataFrame([
            dict(c1=3, c2=4, c3=5, direction="bear", bottom=1.1000,
                 top=1.1035, size=0.0035),
            dict(c1=5, c2=6, c3=7, direction="bear", bottom=1.1000,
                 top=1.1032, size=0.0032),
        ])

        reason = sb._pre_fill_guardrail_reason(
            prepared, setup_start_idx=2, fill_idx=8, direction="bull",
            pip_size=0.0001, rules=sb.DEFAULT_RULES,
        )

        self.assertEqual(reason, "stacked_fvgs")

    def test_fast_approach_uses_the_two_candles_before_the_fill(self):
        prepared = prepared_frame()
        prepared["df"].loc[6, "high"] = 1.1010
        prepared["df"].loc[6, "low"] = 1.0990

        reason = sb._pre_fill_guardrail_reason(
            prepared, setup_start_idx=2, fill_idx=8, direction="bull",
            pip_size=0.0001, rules=sb.DEFAULT_RULES,
        )

        self.assertEqual(reason, "fast_approach")

    def test_fill_candle_range_is_not_part_of_fast_approach_check(self):
        prepared = prepared_frame()
        prepared["df"].loc[8, "high"] = 1.1010
        prepared["df"].loc[8, "low"] = 1.0990

        reason = sb._pre_fill_guardrail_reason(
            prepared, setup_start_idx=2, fill_idx=8, direction="bull",
            pip_size=0.0001, rules=sb.DEFAULT_RULES,
        )

        self.assertIsNone(reason)


class SilverBulletOpenTradeGuardrailTests(unittest.TestCase):
    def make_order(self, fill_idx=8, sl=1.0900, tp=1.1300):
        return SimpleNamespace(
            order_status="filled", fill_idx=fill_idx, direction="bull",
            entry=1.1000, sl=sl, tp=tp,
        )

    def test_four_confirmed_swings_close_trade_with_swings_outcome(self):
        prepared = prepared_frame(candle_range=0.0002)
        prepared["guardrail_sw"] = pd.DataFrame([
            dict(idx=4, time=prepared["df"].time.iat[4], price=1.1010,
                 kind="high", confirmed_idx=8),
            dict(idx=6, time=prepared["df"].time.iat[6], price=1.0990,
                 kind="low", confirmed_idx=9),
            dict(idx=7, time=prepared["df"].time.iat[7], price=1.1010,
                 kind="high", confirmed_idx=10),
            dict(idx=9, time=prepared["df"].time.iat[9], price=1.0990,
                 kind="low", confirmed_idx=11),
        ])
        rules = sb.SilverBulletRules(no_progress_enabled=False, quiet_market_enabled=False)

        result = sb.simulate_trade(prepared, self.make_order(), rules)

        self.assertEqual(result["outcome"], "SWINGS")
        self.assertEqual(result["exit_idx"], 11)
        self.assertAlmostEqual(result["exit_price"], prepared["df"].close.iat[11])

    def test_candle_five_without_one_atr_progress_closes_with_lowmom(self):
        prepared = prepared_frame(candle_range=0.0002)
        rules = sb.SilverBulletRules(
            trade_swings_enabled=False, no_progress_enabled=True,
            quiet_market_enabled=False,
        )

        result = sb.simulate_trade(prepared, self.make_order(), rules)

        self.assertEqual(result["outcome"], "LOWMOM")
        self.assertEqual(result["exit_idx"], 12)
        self.assertAlmostEqual(result["exit_price"], prepared["df"].close.iat[12])

    def test_candle_ten_with_quiet_average_range_closes_with_quiet(self):
        prepared = prepared_frame(candle_range=0.0002)
        rules = sb.SilverBulletRules(
            trade_swings_enabled=False, no_progress_enabled=False,
            quiet_market_enabled=True,
        )

        result = sb.simulate_trade(prepared, self.make_order(), rules)

        self.assertEqual(result["outcome"], "QUIET")
        self.assertEqual(result["exit_idx"], 17)
        self.assertAlmostEqual(result["exit_price"], prepared["df"].close.iat[17])

    def test_stop_loss_wins_over_a_guardrail_exit_on_the_same_candle(self):
        prepared = prepared_frame(candle_range=0.0002)
        prepared["df"].loc[12, "low"] = 1.0800
        rules = sb.SilverBulletRules(
            trade_swings_enabled=False, no_progress_enabled=True,
            quiet_market_enabled=False,
        )

        result = sb.simulate_trade(prepared, self.make_order(), rules)

        self.assertEqual(result["outcome"], "SL")
        self.assertEqual(result["exit_idx"], 12)
        self.assertAlmostEqual(result["exit_price"], 1.0900)

    def test_swing_confirmed_on_fill_candle_counts_as_in_trade_swing(self):
        prepared = prepared_frame(candle_range=0.0002)
        prepared["guardrail_sw"] = pd.DataFrame([
            dict(idx=3, time=prepared["df"].time.iat[3], price=1.1010,
                 kind="high", confirmed_idx=8),
            dict(idx=6, time=prepared["df"].time.iat[6], price=1.0990,
                 kind="low", confirmed_idx=9),
            dict(idx=7, time=prepared["df"].time.iat[7], price=1.1010,
                 kind="high", confirmed_idx=10),
            dict(idx=9, time=prepared["df"].time.iat[9], price=1.0990,
                 kind="low", confirmed_idx=11),
        ])
        rules = sb.SilverBulletRules(no_progress_enabled=False, quiet_market_enabled=False)

        result = sb.simulate_trade(prepared, self.make_order(), rules)

        self.assertEqual(result["outcome"], "SWINGS")
        self.assertEqual(result["exit_idx"], 11)


if __name__ == "__main__":
    unittest.main()
