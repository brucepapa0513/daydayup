"""Core utilities for lightweight daily quantitative backtesting."""

from core.backtest import BacktestConfig, BacktestResult, ClosedTrade, TradeRecord, run_backtest
from core.data import align_close_matrix, load_bars, load_universe, normalize_symbol_key, parse_symbol
from core.dca import DcaConfig, DcaResult, dca_metrics, roi_multiple_curve, simulate_dca, xirr, yearly_dca_returns
from core.report import generate_report
from core.valuation import load_china_10y_yield, load_csi300_valuation

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "DcaConfig",
    "DcaResult",
    "ClosedTrade",
    "TradeRecord",
    "align_close_matrix",
    "dca_metrics",
    "generate_report",
    "load_bars",
    "load_china_10y_yield",
    "load_csi300_valuation",
    "load_universe",
    "normalize_symbol_key",
    "parse_symbol",
    "roi_multiple_curve",
    "run_backtest",
    "simulate_dca",
    "xirr",
    "yearly_dca_returns",
]
