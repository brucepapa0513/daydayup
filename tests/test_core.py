"""Unit tests for core backtest engine and report exporter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import core.data as core_data
from core.backtest import BacktestConfig, run_backtest
from core.data import (
    _cn_stock_prefix,
    _fetch_sina_stock_qfq,
    _reconstruct_multiplicative_qfq,
    _standardize_ohlcv,
    load_bars,
    normalize_symbol_key,
    parse_symbol,
)
from core.report import generate_report


def _make_synthetic_bars(closes: list[float], opens: list[float] | None = None, start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes), name="date")
    c = np.array(closes, dtype=float)
    o = np.array(opens, dtype=float) if opens is not None else c.copy()
    h = np.maximum(o, c) * 1.01
    l = np.minimum(o, c) * 0.99
    v = np.full(len(closes), 1_000_000.0)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=dates)


class TestBacktestCore(unittest.TestCase):
    def test_anti_lookahead_strict(self) -> None:
        """Mutating bars after day t must not affect NAV or trades on or before day t."""
        bars1 = _make_synthetic_bars([100, 102, 104, 106, 108, 110, 112])
        bars2 = bars1.copy()
        # Mutate days 4, 5, 6 drastically
        bars2.iloc[4:, bars2.columns.get_loc("open")] = [500.0, 600.0, 700.0]
        bars2.iloc[4:, bars2.columns.get_loc("close")] = [520.0, 620.0, 720.0]

        w1 = pd.Series([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], index=bars1.index, name="US:QQQ")
        w2 = w1.copy()

        res1 = run_backtest(bars1, w1)
        res2 = run_backtest(bars2, w2)

        pd.testing.assert_series_equal(res1.nav_net.iloc[:4], res2.nav_net.iloc[:4])
        trades1_before = [t for t in res1.trades if t.date <= bars1.index[3]]
        trades2_before = [t for t in res2.trades if t.date <= bars2.index[3]]
        self.assertEqual(len(trades1_before), len(trades2_before))

    def test_single_asset_next_open_exact_accounting(self) -> None:
        """Signal at day 0 close executes at day 1 open; Gross >= Net when fees > 0."""
        # Day 0: close 100 (signal=1.0)
        # Day 1: open 100, close 110 -> +10% return on day 1!
        # Day 2: open 110, close 121 (signal=0.0 at day 1 close -> sells at day 2 open=110!)
        opens = [100.0, 100.0, 110.0, 110.0]
        closes = [100.0, 110.0, 121.0, 121.0]
        bars = _make_synthetic_bars(closes=closes, opens=opens)
        weights = pd.Series([1.0, 0.0, 0.0, 0.0], index=bars.index, name="US:QQQ")

        cfg = BacktestConfig(
            execution="next_open",
            commission_bps=10.0,
            slippage_bps=0.0,
            initial_capital=10_000.0,
        )
        res = run_backtest(bars, weights, config=cfg)

        # Day 0: stay in cash -> 10000
        self.assertAlmostEqual(res.nav_gross.iloc[0], 10_000.0, places=6)
        # Day 1: buy at open=100, close=110 -> gross 11000
        self.assertAlmostEqual(res.nav_gross.iloc[1], 11_000.0, places=6)
        # Day 2: sell at open=110 (due to day 1 signal=0.0) -> gross stays 11000
        self.assertAlmostEqual(res.nav_gross.iloc[2], 11_000.0, places=6)

        self.assertGreater(res.nav_gross.iloc[-1], res.nav_net.iloc[-1])
        self.assertEqual([t.side for t in res.trades], ["BUY", "SELL"])
        self.assertEqual(res.trades[0].date, bars.index[1])
        self.assertEqual(res.trades[1].date, bars.index[2])
        self.assertEqual(len(res.closed_trades), 1)
        self.assertAlmostEqual(res.closed_trades[0].return_pct, 0.10, places=6)

    def test_leverage_2x_amplifies_return(self) -> None:
        """A 2x target should buy 2x equity at the next open, cash going negative."""
        opens = [100.0, 100.0, 110.0, 110.0]
        closes = [100.0, 110.0, 121.0, 121.0]
        bars = _make_synthetic_bars(closes=closes, opens=opens)
        weights = pd.Series([2.0, 0.0, 0.0, 0.0], index=bars.index, name="US:QQQ")

        cfg = BacktestConfig(
            execution="next_open",
            commission_bps=0.0,
            slippage_bps=0.0,
            initial_capital=100_000.0,
            max_gross_leverage=2.0,
        )
        res = run_backtest(bars, weights, config=cfg)
        # Day 1: buy 2x at 100, close 110 -> +20% on equity.
        self.assertAlmostEqual(res.nav_net.iloc[1], 120_000.0, places=6)
        # Day 2: sell at 110, equity unchanged.
        self.assertAlmostEqual(res.nav_net.iloc[2], 120_000.0, places=6)
        self.assertEqual([t.side for t in res.trades], ["BUY", "SELL"])
        self.assertEqual(res.margin_calls, 0)

    def test_margin_call_forced_deleveraging(self) -> None:
        """A -40% close on 2x leverage must breach 30% maintenance and force a sale."""
        opens = [100.0, 100.0, 60.0, 60.0]
        closes = [100.0, 60.0, 60.0, 60.0]
        bars = _make_synthetic_bars(closes=closes, opens=opens)
        weights = pd.Series([2.0, 0.0, 0.0, 0.0], index=bars.index, name="US:QQQ")

        cfg = BacktestConfig(
            execution="next_open",
            commission_bps=0.0,
            slippage_bps=0.0,
            initial_capital=100_000.0,
            max_gross_leverage=2.0,
            maintenance_margin=0.30,
        )
        res = run_backtest(bars, weights, config=cfg)
        # Equity = -100k cash + 200k * 0.6 = 20k. Forced sale to 20k/0.30 gross.
        self.assertAlmostEqual(res.nav_net.iloc[1], 20_000.0, places=6)
        self.assertEqual(res.margin_calls, 1)
        # Remaining equity/gross must satisfy the maintenance ratio.
        self.assertGreaterEqual(
            1.0 / float(res.weights_history["US:QQQ"].iloc[1]),
            0.30 - 1e-9,
        )

    def test_rotation_switching_and_report_json(self) -> None:
        """Multi-asset rotation emits SELL on A and BUY on B, and exports strict JSON."""
        bars_a = _make_synthetic_bars([100, 105, 110, 110, 110])
        bars_b = _make_synthetic_bars([50, 50, 50, 55, 60])
        universe = {"US:QQQ": bars_a, "CN_ETF:159915": bars_b}

        # Day 0 signal -> A, Day 1 signal -> B
        weights = pd.DataFrame(
            {
                "US:QQQ": [1.0, 0.0, 0.0, 0.0, 0.0],
                "CN_ETF:159915": [0.0, 1.0, 1.0, 1.0, 1.0],
            },
            index=bars_a.index,
        )

        res = run_backtest(universe, weights, config=BacktestConfig(execution="next_close", commission_bps=5.0, slippage_bps=5.0))
        sides = [(t.date.strftime("%Y-%m-%d"), t.symbol, t.side) for t in res.trades]
        self.assertEqual(
            sides,
            [
                (bars_a.index[1].strftime("%Y-%m-%d"), "US:QQQ", "BUY"),
                (bars_a.index[2].strftime("%Y-%m-%d"), "US:QQQ", "SELL"),
                (bars_a.index[2].strftime("%Y-%m-%d"), "CN_ETF:159915", "BUY"),
            ],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            indicators = {
                "US:QQQ": {"MA2": bars_a["close"].rolling(2).mean()},
                "CN_ETF:159915": {"MA2": bars_b["close"].rolling(2).mean()},
            }
            report_path = generate_report(
                exp_id="test_rotation",
                name="测试轮动",
                hypothesis="验证多资产轮动导出",
                result=res,
                benchmark_nav=bars_a["close"],
                benchmark_name="QQQ",
                oos_start="2024-01-03",
                indicators=indicators,
                conclusion="单元测试通过",
                experiments_dir=tmp_path,
            )
            raw_text = report_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            payload = json.loads(raw_text)
            meta = json.loads(report_path.with_name("meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["metrics"]["all"]["cagr"], payload["metrics"]["all"]["net"]["cagr"])
            self.assertNotIn("equity_curve", meta)
            self.assertEqual(payload["id"], "test_rotation")
            self.assertIn("US:QQQ", payload["charts"])
            self.assertIn("CN_ETF:159915", payload["charts"])
            self.assertTrue((tmp_path / "LOG.md").exists())

    def test_rebalance_on_signal_change_only_no_drift_addback(self) -> None:
        """Holding a trimmed weight through a drawdown must not trigger drift re-buys."""
        # Day 0: close=100 (signal=1.0 -> buys on Day 1 open)
        # Day 1: open=100, close=110 (signal=0.8 -> sells to 80% on Day 2 open)
        # Day 2: open=110, close=93.5 (-15% drop while signal stays 0.8 -> must NOT buy back!)
        # Day 3: open=93.5, close=93.5 (signal=0.6 -> sells to 60% on Day 4 open)
        # Day 4: open=93.5, close=93.5 (signal=0.0 -> exits to 0% on Day 5 open)
        # Day 5: open=93.5, close=93.5
        opens = [100.0, 100.0, 110.0, 93.5, 93.5, 93.5]
        closes = [100.0, 110.0, 93.5, 93.5, 93.5, 93.5]
        bars = _make_synthetic_bars(closes=closes, opens=opens)
        weights = pd.Series([1.0, 0.8, 0.8, 0.6, 0.0, 0.0], index=bars.index, name="US:TQQQ")

        cfg = BacktestConfig(
            execution="next_open",
            commission_bps=0.0,
            slippage_bps=0.0,
            initial_capital=10_000.0,
            rebalance_on_signal_change_only=True,
        )
        res = run_backtest(bars, weights, config=cfg)

        self.assertEqual([t.side for t in res.trades], ["BUY", "SELL", "SELL", "SELL"])
        self.assertEqual(
            [t.date for t in res.trades],
            [bars.index[1], bars.index[2], bars.index[4], bars.index[5]],
        )

    def test_parse_symbol_hk(self) -> None:
        self.assertEqual(parse_symbol("HK:01810"), ("HK", "01810"))
        self.assertEqual(parse_symbol("HK:1810"), ("HK", "01810"))
        self.assertEqual(parse_symbol("0700.HK"), ("HK", "00700"))
        self.assertEqual(normalize_symbol_key("1810.HK"), "HK_01810")

    def test_parse_symbol_cn_stock(self) -> None:
        self.assertEqual(parse_symbol("CN_STOCK:600036"), ("CN_STOCK", "600036"))
        self.assertEqual(normalize_symbol_key("CN_STOCK:600036"), "CN_STOCK_600036")
        self.assertEqual(normalize_symbol_key("CN_STOCK:000333"), "CN_STOCK_000333")
        # Bare 6-digit codes keep their legacy CN_ETF/CN_IDX meaning.
        self.assertEqual(parse_symbol("600036")[0], "CN_IDX")
        self.assertEqual(parse_symbol("510300")[0], "CN_ETF")
        self.assertEqual(_cn_stock_prefix("600036"), "sh")
        self.assertEqual(_cn_stock_prefix("000333"), "sz")

    def test_fetch_sina_stock_qfq_uses_factor_division(self) -> None:
        """qfq = raw / factor (Sina's factor is 1.0 on the latest bar)."""
        dates = pd.bdate_range("2024-01-02", periods=4, name="date")
        raw_df = pd.DataFrame(
            {
                "open": [10.0, 10.4, 10.6, 11.0],
                "high": [10.2, 10.6, 10.8, 11.2],
                "low": [9.8, 10.2, 10.4, 10.8],
                "close": [10.0, 10.5, 10.5, 11.0],
                "volume": [1000.0] * 4,
            },
            index=dates,
        )
        factor_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["1900-01-01", "2024-01-02", "2024-01-04"]),
                "qfq_factor": [2.5, 2.0, 1.0],
            }
        )
        with patch.object(core_data.ak, "stock_zh_a_hist_sina", return_value=factor_df):
            adj = _fetch_sina_stock_qfq(raw_df, "sh", "600036")

        self.assertTrue((adj.index == dates).all())
        expected_close = [10.0 / 2.0, 10.5 / 2.0, 10.5 / 1.0, 11.0 / 1.0]
        np.testing.assert_allclose(adj["close"].to_numpy(), expected_close, rtol=1e-12)
        expected_open = [10.0 / 2.0, 10.4 / 2.0, 10.6 / 1.0, 11.0 / 1.0]
        np.testing.assert_allclose(adj["open"].to_numpy(), expected_open, rtol=1e-12)
        # OHLC integrity is preserved after adjustment.
        self.assertTrue((adj["high"] >= adj[["open", "close"]].max(axis=1) - 1e-9).all())

    def test_reconstruct_multiplicative_qfq_dividends(self) -> None:
        """Multiplicative dividend adjustment preserves raw non-ex-div returns and exact ex-div total return."""
        dates = pd.bdate_range("2024-01-02", periods=4, name="date")
        # Day 0->1: +10% (10.0 -> 11.0); Day 1->2: ex-div 1.0, raw 11.0 -> 10.0 (0% total return);
        # Day 2->3: +5% (10.0 -> 10.5)
        raw_df = pd.DataFrame(
            {
                "open": [10.0, 11.0, 10.0, 10.5],
                "high": [10.0, 11.0, 10.0, 10.5],
                "low": [10.0, 11.0, 10.0, 10.5],
                "close": [10.0, 11.0, 10.0, 10.5],
                "volume": [1000.0, 1000.0, 1000.0, 1000.0],
            },
            index=dates,
        )
        fac_df = pd.DataFrame(
            {"f": [1.0, 1.0], "s": [1.0, 1.0], "u": [0.0, 1.0]},
            index=pd.DatetimeIndex([pd.Timestamp("1900-01-01"), dates[2]], name="date"),
        )
        adj = _reconstruct_multiplicative_qfq(raw_df, fac_df)
        rets = adj["close"].pct_change().dropna()
        self.assertAlmostEqual(float(rets.iloc[0]), 0.10, places=9)
        self.assertAlmostEqual(float(rets.iloc[1]), 0.00, places=9)
        self.assertAlmostEqual(float(rets.iloc[2]), 0.05, places=9)
        self.assertAlmostEqual(float(adj["close"].iloc[-1]), 10.5, places=9)

    def test_reconstruct_multiplicative_qfq_split_date_snap(self) -> None:
        """Duplicate record/ex-split factor rows snap to the trading day where raw price actually splits."""
        dates = pd.bdate_range("2022-08-24", periods=4, name="date")
        # Day 0: 10.0, Day 1 (record date): 10.2 (+2%), Day 2 (ex-split 1:2): 5.1 (0% true return), Day 3: 5.355 (+5%)
        raw_df = pd.DataFrame(
            {
                "open": [10.0, 10.2, 5.1, 5.355],
                "high": [10.0, 10.2, 5.1, 5.355],
                "low": [10.0, 10.2, 5.1, 5.355],
                "close": [10.0, 10.2, 5.1, 5.355],
                "volume": [100.0, 100.0, 200.0, 200.0],
            },
            index=dates,
        )
        # Sina-style factor table where s changes on record date (Day 1) and repeats on Day 2
        fac_df = pd.DataFrame(
            {"f": [1.0, 1.0, 1.0], "s": [1.0, 2.0, 2.0], "u": [0.0, 0.0, 0.0]},
            index=pd.DatetimeIndex([pd.Timestamp("1900-01-01"), dates[1], dates[2]], name="date"),
        )
        adj = _reconstruct_multiplicative_qfq(raw_df, fac_df)
        rets = adj["close"].pct_change().dropna()
        self.assertAlmostEqual(float(rets.iloc[0]), 0.02, places=9)
        self.assertAlmostEqual(float(rets.iloc[1]), 0.00, places=9)
        self.assertAlmostEqual(float(rets.iloc[2]), 0.05, places=9)
        self.assertAlmostEqual(float(adj["close"].iloc[-1]), 5.355, places=9)
        self.assertAlmostEqual(float(adj["volume"].iloc[0]), 200.0, places=6)

    def test_standardize_ohlcv_drops_invalid_bars(self) -> None:
        """Non-positive prices and inverted OHLC rows must be dropped during standardization."""
        dates = pd.bdate_range("2024-01-02", periods=4, name="date")
        df = pd.DataFrame(
            {
                "open": [10.0, 10.0, 0.0, 10.0],
                "high": [11.0, 9.5, 10.0, 10.5],
                "low": [9.5, 10.2, 9.0, 9.8],
                "close": [10.5, 10.0, 9.5, 10.2],
                "volume": [100.0, 100.0, 100.0, 100.0],
            },
            index=dates,
        )
        cleaned = _standardize_ohlcv(df)
        self.assertEqual(list(cleaned.index), [dates[0], dates[3]])

    def test_load_bars_overwrites_cache_without_concat(self) -> None:
        """Refreshing cache must overwrite stale QFQ anchor data instead of concatenating."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_data_dir = Path(tmpdir)
            old_dates = pd.bdate_range("2024-01-02", periods=3, name="date")
            stale_cached = _make_synthetic_bars([10.0, 10.5, 11.0], start="2024-01-02")
            cache_path = tmp_data_dir / "CN_ETF_510300.parquet"
            stale_cached.to_parquet(cache_path)

            new_dates = pd.bdate_range("2024-01-02", periods=4, name="date")
            fresh_df = _make_synthetic_bars([5.0, 5.25, 5.5, 5.6], start="2024-01-02")

            with patch.object(core_data, "DATA_DIR", tmp_data_dir), patch.object(
                core_data, "_fetch_remote", return_value=fresh_df
            ) as mock_fetch:
                loaded = load_bars("CN_ETF:510300", start="2024-01-02", refresh=True)
                mock_fetch.assert_called_once_with("CN_ETF:510300", start="2024-01-02", end=None)

            self.assertEqual(len(loaded), 4)
            pd.testing.assert_frame_equal(loaded, fresh_df, check_freq=False)
            persisted = pd.read_parquet(cache_path)
            pd.testing.assert_frame_equal(persisted, fresh_df, check_freq=False)

    def test_load_bars_extends_cache_without_rewriting_history(self) -> None:
        """A shorter/other-regime fetch must neither shrink nor rewrite the cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_data_dir = Path(tmpdir)
            long_cached = _make_synthetic_bars([10.0, 11.0, 12.0, 13.0], start="2024-01-01")
            cache_path = tmp_data_dir / "US_QQQ.parquet"
            long_cached.to_parquet(cache_path)

            # A fallback source with a shorter history, a different price regime
            # and one genuinely new session.
            short_fresh = _make_synthetic_bars([20.0, 21.0], start="2024-01-04")

            with patch.object(core_data, "DATA_DIR", tmp_data_dir), patch.object(
                core_data, "_cache_covers", return_value=False
            ), patch.object(core_data, "_fetch_remote", return_value=short_fresh):
                loaded = load_bars("US:QQQ", start="2024-01-01")

            self.assertEqual(len(loaded), 5)
            persisted = pd.read_parquet(cache_path)
            self.assertEqual(len(persisted), 5)
            # Overlapping sessions keep the cached (canonical) values.
            self.assertAlmostEqual(float(persisted.loc["2024-01-04", "close"]), 13.0)
            self.assertAlmostEqual(float(persisted.loc["2024-01-01", "close"]), 10.0)
            # The new session is appended.
            self.assertAlmostEqual(float(persisted.loc["2024-01-05", "close"]), 21.0)

    def test_generate_report_starred_and_preserve(self) -> None:
        """generate_report supports starred=True/False and preserves star when starred=None."""
        from viewer.metadata import load_stars

        bars = _make_synthetic_bars([100.0, 102.0, 104.0, 106.0])
        weights = pd.Series([1.0, 1.0, 1.0, 1.0], index=bars.index, name="US:QQQ")
        res = run_backtest(bars, weights)

        with tempfile.TemporaryDirectory() as tmpdir:
            exp_dir = Path(tmpdir)
            log_path = exp_dir / "LOG.md"

            generate_report(
                exp_id="exp_star_test",
                name="Star Strategy | Test",
                hypothesis="Test starring persistence in report generation.",
                result=res,
                experiments_dir=exp_dir,
                starred=True,
            )
            self.assertEqual(load_stars(exp_dir), {"exp_star_test"})
            self.assertIn("| `exp_star_test` |", log_path.read_text(encoding="utf-8"))
            self.assertIn("★ Star Strategy | Test |", log_path.read_text(encoding="utf-8"))

            # Re-run with default starred=None should preserve existing star.
            generate_report(
                exp_id="exp_star_test",
                name="Star Strategy | Test",
                hypothesis="Re-run preserving star.",
                result=res,
                experiments_dir=exp_dir,
            )
            self.assertEqual(load_stars(exp_dir), {"exp_star_test"})
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("★ Star Strategy | Test |", log_text)
            self.assertNotIn("★ ★ ", log_text)

            # Explicit starred=False removes star and strips ★ from LOG.md.
            generate_report(
                exp_id="exp_star_test",
                name="Star Strategy | Test",
                hypothesis="Unstar explicitly.",
                result=res,
                experiments_dir=exp_dir,
                starred=False,
            )
            self.assertEqual(load_stars(exp_dir), set())
            log_text = log_path.read_text(encoding="utf-8")
            self.assertNotIn("★ Star Strategy | Test", log_text)
            self.assertIn("Star Strategy | Test |", log_text)


if __name__ == "__main__":
    unittest.main()
