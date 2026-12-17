"""Dev-only exploration harness (NEVER touches >= 2025-01-01).

Usage: .venv/bin/python research/topics/tqqq_qqq_risk_budget/_agent_scratch/explore.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from core.backtest import BacktestConfig, run_backtest
from core.data import load_universe
from core.report import _compute_scope_metrics

HOLDOUT = pd.Timestamp("2025-01-01")
START = pd.Timestamp("2015-01-01")
VAL = pd.Timestamp("2020-01-01")

SYMS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def load_dev():
    bars = load_universe(SYMS + ["US:QQQ"], start="2013-01-01", end="2024-12-31")
    out = {}
    for s in SYMS:
        df = bars[s].sort_index()
        out[s] = df.loc[df.index < HOLDOUT].copy()
    bench = bars["US:QQQ"]["close"].astype(float)
    bench = bench.loc[bench.index < HOLDOUT]
    return out, bench


def run(weights: pd.DataFrame, bars, bench, label="", cost_bps_one_way=None):
    comm = 5.0 if cost_bps_one_way is None else cost_bps_one_way * 0.5
    slip = 5.0 if cost_bps_one_way is None else cost_bps_one_way * 0.5
    cfg = BacktestConfig(
        execution="next_open", commission_bps=comm, slippage_bps=slip,
        rebalance_threshold=0.01, cash_rate_annual=0.0,
        rebalance_on_signal_change_only=False, max_gross_leverage=1.0,
    )
    w = weights.loc[weights.index >= START]
    res = run_backtest(bars, w, config=cfg)
    net = res.nav_net / res.nav_net.iloc[0]
    gross = res.nav_gross / res.nav_gross.iloc[0]
    b = bench.reindex(res.dates).ffill().bfill()
    b = b / b.iloc[0]
    m_all = _compute_scope_metrics(net, gross, b, res.turnover_daily, res.trades, res.closed_trades)
    m_is = _compute_scope_metrics(net, gross, b, res.turnover_daily, res.trades, res.closed_trades, end_dt=VAL - pd.Timedelta(days=1))
    m_val = _compute_scope_metrics(net, gross, b, res.turnover_daily, res.trades, res.closed_trades, start_dt=VAL)
    closed = res.closed_trades
    pos = sorted([c for c in closed if c.pnl > 0], key=lambda c: c.pnl, reverse=True)
    tot = sum(c.pnl for c in pos)
    top2 = sum(c.pnl for c in pos[:2]) / tot if tot > 1e-9 else 0.0
    n = m_all["net"]

    def f(m):
        return f"CAGR {m['net']['cagr']*100:6.1f}% SH {m['net']['sharpe']:5.2f} DD {m['net']['max_drawdown']*100:6.1f}% TO {m['net']['annual_turnover']*100:5.0f}%"

    print(f"[{label}] ALL {f(m_all)} | IS {f(m_is)} | VAL {f(m_val)} | top2 {top2*100:.0f}% trades {len(closed)}")
    return {"all": m_all, "is": m_is, "val": m_val, "top2": top2, "res": res, "net": net}
