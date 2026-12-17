"""Unit tests for the DCA accounting helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.dca import (
    DcaConfig,
    dca_metrics,
    max_drawdown,
    roi_multiple_curve,
    simulate_dca,
    xirr,
    yearly_dca_returns,
)


def _bars(opens, closes, start="2024-01-01"):
    dates = pd.bdate_range(start=start, periods=len(closes), name="date")
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float)
    return pd.DataFrame(
        {
            "open": o,
            "high": np.maximum(o, c) * 1.01,
            "low": np.minimum(o, c) * 0.99,
            "close": c,
            "volume": np.full(len(c), 1_000_000.0),
        },
        index=dates,
    )


class TestDca(unittest.TestCase):
    def test_daily_dca_exact_accounting_and_fees(self) -> None:
        bars = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 110.0, 121.0])
        mask = pd.Series(True, index=bars.index)
        cfg = DcaConfig(contribution=100.0, commission_bps=10.0, slippage_bps=0.0)
        res = simulate_dca(bars, mask, cfg)

        self.assertEqual(res.buy_count, 3)
        self.assertAlmostEqual(res.total_contributions, 300.0, places=6)
        # Gross shares: 1.0 + 1.0 + 100/110 = 2.9090909; final close 121 -> 352.0
        self.assertAlmostEqual(res.final_value_gross, 352.0, places=6)
        net_shares = 100.0 / 1.001
        expected_net = net_shares * (121.0 / 100.0 + 121.0 / 100.0 + 121.0 / 110.0)
        self.assertAlmostEqual(res.final_value_net, expected_net, places=6)
        self.assertGreater(res.final_value_gross, res.final_value_net)
        self.assertAlmostEqual(
            res.total_return_net,
            res.final_value_net / 300.0 - 1.0,
            places=10,
        )
        self.assertIsNotNone(res.irr_net)
        self.assertIsNotNone(res.irr_gross)
        self.assertGreater(res.irr_gross, res.irr_net)

    def test_roi_multiple_curve_ends_at_one_plus_roi(self) -> None:
        bars = _bars(opens=[100.0, 120.0], closes=[110.0, 132.0])
        mask = pd.Series([True, True], index=bars.index)
        res = simulate_dca(bars, mask, DcaConfig(contribution=100.0, commission_bps=0.0, slippage_bps=0.0))
        curve = roi_multiple_curve(res, "net")
        self.assertAlmostEqual(curve.iloc[0], 1.0, places=12)
        self.assertAlmostEqual(curve.iloc[-1], 1.0 + res.total_return_net, places=10)

    def test_buy_mask_is_execution_date(self) -> None:
        # Buy only on day index 2 at its open (160), not day index 1.
        bars = _bars(opens=[100.0, 110.0, 160.0], closes=[105.0, 120.0, 170.0])
        mask = pd.Series([False, False, True], index=bars.index)
        res = simulate_dca(bars, mask, DcaConfig(contribution=100.0, commission_bps=0.0, slippage_bps=0.0))
        self.assertEqual(res.buy_count, 1)
        self.assertAlmostEqual(res.shares_net.iloc[-1], 100.0 / 160.0, places=12)
        self.assertAlmostEqual(res.final_value_net, 100.0 * 170.0 / 160.0, places=10)
        self.assertAlmostEqual(res.total_return_net, 170.0 / 160.0 - 1.0, places=12)

    def test_xirr_simple_one_year(self) -> None:
        dates = [pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")]
        self.assertAlmostEqual(xirr([-100.0, 110.0], dates), 0.10, places=3)

    def test_yearly_returns_and_ratio_drawdown(self) -> None:
        dates = pd.bdate_range(start="2023-01-02", periods=300, name="date")
        closes = np.linspace(100.0, 130.0, len(dates))
        opens = closes * 0.995
        bars = pd.DataFrame(
            {
                "open": opens,
                "high": closes * 1.01,
                "low": closes * 0.99,
                "close": closes,
                "volume": np.full(len(dates), 1_000_000.0),
            },
            index=dates,
        )
        mask = pd.Series(True, index=bars.index)
        res = simulate_dca(bars, mask, DcaConfig(contribution=100.0, commission_bps=0.0, slippage_bps=0.0))
        rows = yearly_dca_returns(res)
        self.assertEqual([r["year"] for r in rows], [2023, 2024])
        self.assertIsNotNone(rows[0]["net"])
        self.assertIsNotNone(rows[1]["net"])
        self.assertIsNotNone(rows[1]["benchmark"])
        self.assertAlmostEqual(max_drawdown([1.0, 0.8, 1.2]), -0.2, places=12)


if __name__ == "__main__":
    unittest.main()
