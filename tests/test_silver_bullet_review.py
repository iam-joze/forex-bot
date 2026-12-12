import contextlib
import io
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from reviews.strategy import run_silver_bullet_review as review


class SilverBulletPositionReportTests(unittest.TestCase):
    def make_data(self, count):
        trades = pd.DataFrame([
            {
                "fill_idx": i,
                "exit_idx": i + 2,
                "window": "ny_am",
                "direction": "bull" if i % 2 == 0 else "bear",
                "entry": 1.1000 + i * 0.0001,
                "sl": 1.0990 + i * 0.0001,
                "tp": 1.1030 + i * 0.0001,
                "exit_price": 1.1030 + i * 0.0001,
                "outcome": "TP",
                "rr": 3.0,
                "realized_r": 3.0,
                "bars_held": 3,
            }
            for i in range(count)
        ])
        candles = pd.DataFrame({
            "time": pd.date_range("2026-07-15", periods=count + 3, freq="5min"),
        })
        return candles, trades

    def test_prints_at_least_twenty_positions_when_twenty_or_more_exist(self):
        candles, trades = self.make_data(25)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            shown = review.print_positions(candles, trades)

        report = output.getvalue()
        self.assertEqual(shown, 20)
        self.assertIn("Positions shown: 20 / 25", report)
        self.assertIn("Exit", report)
        self.assertIn("Realized R", report)

    def test_prints_all_available_positions_when_fewer_than_twenty_exist(self):
        candles, trades = self.make_data(3)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            shown = review.print_positions(candles, trades)

        self.assertEqual(shown, 3)
        self.assertIn("Positions shown: 3 / 3", output.getvalue())

    def test_reports_zero_positions_when_no_orders_filled(self):
        candles = pd.DataFrame({"time": pd.to_datetime(["2026-07-15 00:00"])})
        trades = pd.DataFrame(columns=["fill_idx", "exit_idx", "outcome"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            shown = review.print_positions(candles, trades)

        self.assertEqual(shown, 0)
        self.assertIn("Positions shown: 0 / 0", output.getvalue())
        self.assertIn("No filled positions", output.getvalue())


class SilverBulletHistoryTests(unittest.TestCase):
    def test_history_request_is_never_less_than_one_year(self):
        self.assertEqual(review.effective_history_days(180), 365)
        self.assertEqual(review.effective_history_days(365), 365)
        self.assertEqual(review.effective_history_days(730), 730)

    def test_mt5_history_expands_until_twenty_filled_positions_are_available(self):
        now = datetime(2026, 12, 12)
        pair = object()
        calls = []

        def fake_loader(pair_name, days, end=None):
            calls.append(days)
            first = end - pd.Timedelta(days=days)
            df = pd.DataFrame({"time": [first, end - pd.Timedelta(minutes=5)]})
            return df, pair

        def fake_review(df, current_pair, rules):
            count = 1 if len(calls) == 1 else 20
            positions = pd.DataFrame({"fill_idx": range(count)})
            return object(), pd.DataFrame(), positions

        with patch.object(review, "load_mt5", side_effect=fake_loader), patch.object(
            review, "scan_review_data", side_effect=fake_review
        ):
            result = review.load_mt5_review(
                "XAUUSD", requested_days=180, rules=object(), target_positions=20, now=now
            )

        self.assertEqual(calls, [365, 730])
        self.assertEqual(len(result["trades"]), 20)
        self.assertEqual(result["days_requested"], 730)
        self.assertEqual(result["history_stop_reason"], "target_reached")

    def test_mt5_history_stops_when_the_broker_returns_no_older_bars(self):
        now = datetime(2026, 12, 12)
        pair = object()
        calls = []
        first = pd.Timestamp("2025-12-12")

        def fake_loader(pair_name, days, end=None):
            calls.append(days)
            df = pd.DataFrame({"time": [first, pd.Timestamp(end)]})
            return df, pair

        def fake_review(df, current_pair, rules):
            return object(), pd.DataFrame(), pd.DataFrame(columns=["fill_idx"])

        with patch.object(review, "load_mt5", side_effect=fake_loader), patch.object(
            review, "scan_review_data", side_effect=fake_review
        ):
            result = review.load_mt5_review(
                "XAUUSD", requested_days=365, rules=object(), target_positions=20, now=now
            )

        self.assertEqual(calls, [365, 730])
        self.assertEqual(result["history_stop_reason"], "broker_history_limit")
        self.assertEqual(result["days_requested"], 365)


class SilverBulletChartTests(unittest.TestCase):
    def make_data(self, count):
        candles = pd.DataFrame({"time": pd.date_range("2026-07-15", periods=count + 5, freq="5min")})
        trades = pd.DataFrame([
            {"fill_idx": i, "sweep_idx": i, "selected_idx": i, "direction": "bull"}
            for i in range(count)
        ])
        return candles, trades

    def test_default_chart_export_creates_twenty_distinct_chart_files_when_available(self):
        candles, trades = self.make_data(25)
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            review, "plot_order", side_effect=lambda df, P, order, trade, number, outdir:
                str(Path(outdir) / f"trade_{number:02d}.png")
        ) as mocked_plot:
            paths = review.save_trade_charts(candles, object(), trades, temp_dir)

        self.assertEqual(len(paths), 20)
        self.assertEqual(len(set(paths)), 20)
        self.assertEqual(mocked_plot.call_count, 20)
        self.assertTrue(paths[0].endswith("trade_01.png"))
        self.assertTrue(paths[-1].endswith("trade_20.png"))

    def test_chart_export_uses_every_available_trade_when_fewer_than_twenty_exist(self):
        candles, trades = self.make_data(2)
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            review, "plot_order", side_effect=lambda df, P, order, trade, number, outdir:
                str(Path(outdir) / f"trade_{number:02d}.png")
        ) as mocked_plot:
            paths = review.save_trade_charts(candles, object(), trades, temp_dir)

        self.assertEqual(len(paths), 2)
        self.assertEqual(mocked_plot.call_count, 2)


if __name__ == "__main__":
    unittest.main()
