import contextlib
import io
import unittest

import pandas as pd

from reviews.strategy.run_silver_bullet_review import print_summary


class SilverBulletReviewSummaryTests(unittest.TestCase):
    def test_prints_zero_trade_count_when_no_orders_exist(self):
        orders = pd.DataFrame()
        orders.attrs["stats"] = {
            "sweeps": 0,
            "mss": 0,
            "no_mss": 0,
            "no_displacement": 0,
            "no_fvg_or_valid_target": 0,
            "orders": 0,
            "filled": 0,
            "expired": 0,
            "unresolved_at_data_end": 0,
        }
        trades = pd.DataFrame(columns=["direction", "outcome"])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_summary(orders, trades)

        self.assertIn("trades: 0", output.getvalue().lower())
        self.assertIn("long 0", output.getvalue().lower())
        self.assertIn("short 0", output.getvalue().lower())

    def test_prints_trade_count_and_direction_breakdown(self):
        orders = pd.DataFrame({"order_status": ["filled", "expired", "filled"]})
        orders.attrs["stats"] = {
            "sweeps": 4,
            "mss": 3,
            "no_mss": 1,
            "no_displacement": 0,
            "no_fvg_or_valid_target": 0,
            "orders": 3,
            "filled": 2,
            "expired": 1,
            "unresolved_at_data_end": 0,
        }
        trades = pd.DataFrame({
            "direction": ["bull", "bear"],
            "outcome": ["TP", "SL"],
            "realized_r": [3.0, -1.0],
            "rr": [3.0, 3.5],
            "sl_pips": [10.0, 12.0],
            "tp_pips": [30.0, 42.0],
            "fvg_pips": [20.0, 50.0],
        })

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_summary(orders, trades)

        rendered = output.getvalue().lower()
        self.assertIn("trades: 2", rendered)
        self.assertIn("long 1", rendered)
        self.assertIn("short 1", rendered)
        self.assertIn("win rate", rendered)

    def test_chart_generation_outputs_filled_trades_not_pending_orders(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import numpy as np

        from reviews.strategy.run_silver_bullet_review import make_charts

        df = pd.DataFrame({
            "time": pd.date_range("2026-07-15", periods=60, freq="5min"),
            "open": np.full(60, 1.1000),
            "high": np.full(60, 1.1020),
            "low": np.full(60, 1.0980),
            "close": np.full(60, 1.1005),
        })
        trades = pd.DataFrame([{
            "sweep_idx": 20, "exit_idx": 36, "outcome": "TP", "direction": "bull",
            "fill_idx": 28, "fvg_c1": 24, "fvg_c3": 26, "fvg_bottom": 1.0990,
            "fvg_top": 1.1000, "fvg_rank": 1, "sweep_levels": "previous_day_low=1.0975",
            "mss_idx": 25, "selected_idx": 27, "entry": 1.1000, "sl": 1.0980,
            "tp": 1.1060, "sl_pips": 20.0, "tp_pips": 60.0, "rr": 3.0,
            "window": "ny_am", "time": pd.Timestamp("2026-07-15 14:20"),
        }])
        empty_swings = pd.DataFrame(columns=["idx", "price", "kind"])
        empty_events = pd.DataFrame(columns=["idx", "broken_idx", "level", "type"])
        empty_fvgs = pd.DataFrame(columns=["c1", "c3", "direction", "bottom", "top", "mitigated_idx", "status"])
        prepared = {"sw": empty_swings, "events": empty_events, "plot_fvg": empty_fvgs}

        with tempfile.TemporaryDirectory() as outdir:
            def fake_plot(*args, **kwargs):
                Path(args[6]).touch()

            with patch("reviews.strategy.run_silver_bullet_review.plot_structure", side_effect=fake_plot):
                count = make_charts(df, prepared, trades, "EURUSD", outdir, max_charts=5)

            self.assertEqual(count, 1)
            self.assertTrue((Path(outdir) / "trade_01.png").exists())
            self.assertFalse((Path(outdir) / "order_001.png").exists())


if __name__ == "__main__":
    unittest.main()
