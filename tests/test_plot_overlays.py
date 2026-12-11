import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.axes
import pandas as pd

from tools.plot import plot_structure


class PlotOverlayBoundsTests(unittest.TestCase):
    def test_position_target_is_included_in_chart_vertical_bounds(self):
        df = pd.DataFrame({
            "time": pd.date_range("2026-01-01", periods=3, freq="5min"),
            "open": [1.0, 1.01, 1.02],
            "high": [1.02, 1.03, 1.04],
            "low": [0.99, 1.00, 1.01],
            "close": [1.01, 1.02, 1.03],
        })
        empty_swings = pd.DataFrame(columns=["idx", "price", "kind"])
        empty_events = pd.DataFrame(columns=["idx", "broken_idx", "level", "type"])
        empty_fvgs = pd.DataFrame(columns=["c1", "direction", "bottom", "top",
                                          "mitigated_idx", "status"])
        limits = []
        original = matplotlib.axes.Axes.set_ylim

        def capture(ax, bottom=None, top=None, *args, **kwargs):
            if bottom is not None and top is not None:
                limits.append((float(bottom), float(top)))
            return original(ax, bottom, top, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(matplotlib.axes.Axes, "set_ylim", capture):
            plot_structure(
                df, empty_swings, empty_events, empty_fvgs, 0, 3,
                str(Path(tmp) / "position.png"),
                positions=[dict(x0=0, x1=2, entry=1.01, sl=0.98, tp=1.20,
                                sl_pips=3, tp_pips=19, outcome=None)],
            )

        self.assertTrue(limits)
        self.assertGreater(limits[-1][1], 1.20)


if __name__ == "__main__":
    unittest.main()
