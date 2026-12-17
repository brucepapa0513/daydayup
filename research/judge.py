"""Immutable evaluation harness (Judge) for autonomous quantitative research.

Design invariants:
1. During the research loop (`unlock_holdout=False`), market bars are strictly
   truncated to `< holdout_start` BEFORE being passed into candidate strategy code.
   Holdout data never enters strategy memory until explicit `finalize`.
2. Every candidate undergoes an automated causal prefix-invariance check to detect
   lookahead bias (e.g. `shift(-1)`, `bfill`, full-sample normalization, `center=True`).
3. Every candidate is stress-tested for trade concentration (top-2 trade removal),
   2x transaction cost resilience, parameter perturbation stability, and yearly
   consistency.
4. On finalization (`unlock_holdout=True`), the winning strategy is evaluated once
   on the locked Holdout period and exported to `experiments/<exp_id>/` for
   TradingView Viewer inspection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from core.backtest import BacktestConfig, BacktestResult, run_backtest
from core.data import load_universe
from core.report import (
    _compute_drawdown_series,
    _compute_scope_metrics,
    _compute_yearly_returns,
    _sanitize_json,
    generate_report,
)
from research.schema import EvaluationResult, TopicConfig


def _load_strategy_module(strategy_path: Path):
    spec = importlib.util.spec_from_file_location(
        f"_candidate_strategy_{int(time.time() * 1e6)}",
        strategy_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load strategy module from {strategy_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "generate_signals") or not callable(module.generate_signals):
        raise AttributeError("Strategy module must define a callable `generate_signals(bars, params=None)`.")
    return module


def _slice_bars(
    bars: dict[str, pd.DataFrame],
    start: str | None = None,
    end: str | None = None,
    end_exclusive: str | None = None,
) -> dict[str, pd.DataFrame]:
    sliced: dict[str, pd.DataFrame] = {}
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None
    end_excl_ts = pd.Timestamp(end_exclusive) if end_exclusive else None
    for sym, df in bars.items():
        sub = df.sort_index()
        if start_ts is not None:
            sub = sub.loc[sub.index >= start_ts]
        if end_ts is not None:
            sub = sub.loc[sub.index <= end_ts]
        if end_excl_ts is not None:
            sub = sub.loc[sub.index < end_excl_ts]
        sliced[sym] = sub.copy()
    return sliced


def _normalize_signal_output(
    raw: Any,
    symbols: list[str],
    max_leverage: float,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any] | None, dict[str, Any]]:
    if isinstance(raw, pd.DataFrame):
        weights = raw.copy()
        reasons = None
        indicators = None
        eff_params: dict[str, Any] = {}
    elif isinstance(raw, pd.Series):
        if len(symbols) != 1:
            raise ValueError("Multi-symbol topic requires DataFrame weights, got Series.")
        weights = raw.to_frame(name=symbols[0])
        reasons = None
        indicators = None
        eff_params = {}
    elif isinstance(raw, dict):
        if "weights" not in raw:
            raise KeyError("`generate_signals` dict output must contain key 'weights'.")
        w = raw["weights"]
        if isinstance(w, pd.Series):
            if len(symbols) != 1:
                raise ValueError("Multi-symbol topic requires DataFrame weights, got Series.")
            weights = w.to_frame(name=symbols[0])
        elif isinstance(w, pd.DataFrame):
            weights = w.copy()
        else:
            raise TypeError(f"'weights' must be DataFrame or Series, got {type(w).__name__}")
        reasons = raw.get("reasons")
        indicators = raw.get("indicators")
        eff_params = dict(raw.get("params") or {})
    else:
        raise TypeError(f"Unsupported return type from generate_signals: {type(raw).__name__}")

    if weights.empty:
        raise ValueError("Strategy returned empty weights.")

    weights.index = pd.to_datetime(weights.index).normalize()
    weights = weights.sort_index()
    weights = weights[~weights.index.duplicated(keep="last")]

    unknown = [c for c in weights.columns if c not in symbols]
    if unknown:
        raise ValueError(f"Strategy produced weights for unknown symbols outside topic universe: {unknown}")

    weights = weights.reindex(columns=symbols, fill_value=0.0).astype(np.float64)
    if not np.isfinite(weights.to_numpy()).all():
        # Replace NaN warmup with 0 only if finite elsewhere; reject Inf
        if np.isinf(weights.to_numpy()).any():
            raise ValueError("Strategy produced Inf weights.")
        weights = weights.fillna(0.0)

    if (weights.to_numpy() < -1e-9).any():
        raise ValueError("Negative weights are not supported by long-only backtester.")
    row_sums = weights.sum(axis=1)
    if (row_sums > max_leverage + 1e-4).any():
        max_seen = float(row_sums.max())
        raise ValueError(
            f"Strategy weight sum {max_seen:.4f} exceeds max_gross_leverage {max_leverage:.4f}."
        )

    return weights, reasons, indicators, eff_params


def _check_causal_prefix_invariance(
    module: Any,
    bars_full: dict[str, pd.DataFrame],
    weights_full: pd.DataFrame,
    symbols: list[str],
    max_leverage: float,
    checkpoint_date: pd.Timestamp,
    params: dict[str, Any] | None = None,
) -> tuple[bool, float, str]:
    """Verify signals at <= checkpoint_date do not change when future bars are hidden."""
    bars_prefix = _slice_bars(bars_full, end=checkpoint_date.strftime("%Y-%m-%d"))
    if any(len(df) < 30 for df in bars_prefix.values()):
        return True, 0.0, "Prefix too short; skipped."

    raw_prefix = module.generate_signals(bars_prefix, params) if params is not None else module.generate_signals(bars_prefix)
    w_prefix, _, _, _ = _normalize_signal_output(raw_prefix, symbols, max_leverage)

    common_idx = w_prefix.index.intersection(weights_full.index)
    common_idx = common_idx[common_idx <= checkpoint_date]
    if len(common_idx) == 0:
        return False, float("inf"), "Prefix evaluation produced no overlapping dates."

    diff = (w_prefix.loc[common_idx] - weights_full.loc[common_idx]).abs()
    max_diff = float(diff.to_numpy().max())
    if max_diff > 1e-6:
        bad_mask = diff.max(axis=1) > 1e-6
        first_bad = common_idx[bad_mask][0].strftime("%Y-%m-%d")
        return (
            False,
            max_diff,
            f"Lookahead bias detected: weights changed by {max_diff:.6f} on {first_bad} when future bars after {checkpoint_date.strftime('%Y-%m-%d')} were hidden.",
        )
    return True, max_diff, "Passed causal prefix invariance."


def _make_backtest_config(topic: TopicConfig, one_way_cost_bps: float | None = None) -> BacktestConfig:
    if one_way_cost_bps is None:
        comm = topic.commission_bps
        slip = topic.slippage_bps
    else:
        comm = one_way_cost_bps * 0.5
        slip = one_way_cost_bps * 0.5
    return BacktestConfig(
        execution=topic.execution,  # type: ignore[arg-type]
        commission_bps=comm,
        slippage_bps=slip,
        initial_capital=topic.initial_capital,
        rebalance_threshold=topic.rebalance_threshold,
        cash_rate_annual=topic.cash_rate_annual,
        rebalance_on_signal_change_only=topic.rebalance_on_signal_change_only,
        max_gross_leverage=topic.max_gross_leverage,
        borrow_rate_annual=topic.borrow_rate_annual,
        maintenance_margin=topic.maintenance_margin,
    )


def _compute_top2_concentration(result: BacktestResult) -> dict[str, Any]:
    """Measure dependency on the top-2 winning closed trades."""
    closed = result.closed_trades
    if not closed:
        return {
            "closed_trades": 0,
            "top2_pnl_share": 0.0,
            "cagr_without_top2_approx": None,
            "top2_trades": [],
        }

    pos_trades = sorted([ct for ct in closed if ct.pnl > 0], key=lambda x: x.pnl, reverse=True)
    total_pos_pnl = sum(ct.pnl for ct in pos_trades)
    top2 = pos_trades[:2]
    top2_pnl = sum(ct.pnl for ct in top2)
    top2_share = float(top2_pnl / total_pos_pnl) if total_pos_pnl > 1e-9 else 0.0

    # Approximate total net profit remaining if top 2 positive trades' PnL were removed
    init_cap = float(result.nav_net.iloc[0])
    final_cap = float(result.nav_net.iloc[-1])
    adj_final = max(final_cap - top2_pnl, 1e-6)
    cal_days = max((result.dates[-1] - result.dates[0]).days, 1)
    years = cal_days / 365.25
    cagr_wo_top2 = float((adj_final / init_cap) ** (1.0 / years) - 1.0) if years > 0 else None

    return {
        "closed_trades": len(closed),
        "top2_pnl_share": top2_share,
        "cagr_without_top2_approx": cagr_wo_top2,
        "top2_trades": [
            {
                "symbol": ct.symbol,
                "entry_date": ct.entry_date.strftime("%Y-%m-%d"),
                "exit_date": ct.exit_date.strftime("%Y-%m-%d"),
                "return_pct": float(ct.return_pct),
                "pnl": float(ct.pnl),
            }
            for ct in top2
        ],
    }


def _find_worst_drawdown_episode(nav: pd.Series) -> dict[str, Any]:
    if len(nav) < 2:
        return {}
    dd = _compute_drawdown_series(nav)
    trough_dt = dd.idxmin()
    depth = float(dd.at[trough_dt])
    peak_slice = nav.loc[:trough_dt]
    peak_dt = peak_slice.idxmax()
    after_trough = nav.loc[trough_dt:]
    peak_val = float(nav.at[peak_dt])
    recovered = after_trough[after_trough >= peak_val]
    recovery_dt = recovered.index[0].strftime("%Y-%m-%d") if not recovered.empty else "unrecovered"
    return {
        "depth": depth,
        "peak_date": peak_dt.strftime("%Y-%m-%d"),
        "trough_date": trough_dt.strftime("%Y-%m-%d"),
        "recovery_date": recovery_dt,
    }


def _run_param_perturbation(
    module: Any,
    bars_dev: dict[str, pd.DataFrame],
    topic: TopicConfig,
    base_params: dict[str, Any],
    base_val_sharpe: float | None,
    bench_nav: pd.Series | None,
) -> dict[str, Any]:
    """Perturb up to 3 key numeric params by +-15% (max 6 runs) to check plateau stability."""
    numeric_keys = [
        k for k, v in base_params.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
    ]
    if not numeric_keys:
        return {"tested": 0, "median_val_sharpe": base_val_sharpe, "min_val_sharpe": base_val_sharpe, "stability_ratio": 1.0}

    cfg = _make_backtest_config(topic)
    val_dt = pd.Timestamp(topic.val_start)
    sharpes: list[float] = []
    cagrs: list[float] = []
    details: list[dict[str, Any]] = []

    for key in numeric_keys[:3]:
        orig = base_params[key]
        for mult in (0.85, 1.15):
            cand_params = dict(base_params)
            if isinstance(orig, int):
                new_val: int | float = max(1, int(round(orig * mult)))
                if new_val == orig:
                    new_val = orig + (1 if mult > 1 else -1)
                    if new_val < 1:
                        continue
            else:
                new_val = round(float(orig) * mult, 6)
            cand_params[key] = new_val
            try:
                raw = module.generate_signals(bars_dev, cand_params)
                w, _, _, _ = _normalize_signal_output(raw, topic.symbols, topic.max_gross_leverage)
                res = run_backtest(bars_dev, w, config=cfg)
                norm_net = res.nav_net / float(res.nav_net.iloc[0])
                norm_gross = res.nav_gross / float(res.nav_gross.iloc[0])
                m_val = _compute_scope_metrics(
                    norm_net, norm_gross, bench_nav, res.turnover_daily,
                    res.trades, res.closed_trades, start_dt=val_dt,
                )
                v_sh = (m_val or {}).get("net", {}).get("sharpe")
                v_cg = (m_val or {}).get("net", {}).get("cagr")
                if v_sh is not None and math.isfinite(v_sh):
                    sharpes.append(float(v_sh))
                if v_cg is not None and math.isfinite(v_cg):
                    cagrs.append(float(v_cg))
                details.append({"param": key, "value": new_val, "val_sharpe": v_sh, "val_cagr": v_cg})
            except Exception:
                sharpes.append(-1.0)
                details.append({"param": key, "value": new_val, "error": True})

    if not sharpes:
        return {"tested": 0, "median_val_sharpe": base_val_sharpe, "min_val_sharpe": base_val_sharpe, "stability_ratio": 1.0}

    med_sh = float(np.median(sharpes))
    min_sh = float(np.min(sharpes))
    denom = max(float(base_val_sharpe or 0.0), 0.15)
    stability_ratio = float(np.clip(med_sh / denom, 0.0, 1.2))
    return {
        "tested": len(sharpes),
        "median_val_sharpe": med_sh,
        "min_val_sharpe": min_sh,
        "median_val_cagr": float(np.median(cagrs)) if cagrs else None,
        "stability_ratio": stability_ratio,
        "details": details,
    }


def _score_and_gate(
    topic: TopicConfig,
    m_dev: dict[str, Any],
    m_is: dict[str, Any],
    m_val: dict[str, Any],
    m_stress_val: dict[str, Any],
    top2_info: dict[str, Any],
    perturbation: dict[str, Any],
    causal_ok: bool,
    causal_msg: str,
) -> tuple[float, bool, bool, list[str]]:
    failures: list[str] = []
    if not causal_ok:
        return -1e9, False, False, [f"LOOKAHEAD: {causal_msg}"]

    is_net = m_is["net"]
    val_net = m_val["net"]
    dev_net = m_dev["net"]
    stress_net = m_stress_val["net"]

    is_sh = float(is_net["sharpe"]) if is_net.get("sharpe") is not None else -5.0
    val_sh = float(val_net["sharpe"]) if val_net.get("sharpe") is not None else -5.0
    val_cagr = float(val_net["cagr"]) if val_net.get("cagr") is not None else -1.0
    val_dd = float(val_net["max_drawdown"]) if val_net.get("max_drawdown") is not None else -1.0
    dev_dd = float(dev_net["max_drawdown"]) if dev_net.get("max_drawdown") is not None else -1.0
    val_calmar = float(val_net["calmar"]) if val_net.get("calmar") is not None else -2.0
    turnover = float(dev_net["annual_turnover"]) if dev_net.get("annual_turnover") is not None else 0.0
    val_trades = int((m_val.get("trades") or {}).get("total_trades") or 0)
    stress_cagr = float(stress_net["cagr"]) if stress_net.get("cagr") is not None else -1.0
    stress_sh = float(stress_net["sharpe"]) if stress_net.get("sharpe") is not None else -5.0
    top2_share = float(top2_info.get("top2_pnl_share") or 0.0)
    stab_ratio = float(perturbation.get("stability_ratio") or 1.0)

    # Hard gates
    if dev_dd < topic.max_drawdown_limit:
        failures.append(f"DEV_MAX_DD {dev_dd*100:.2f}% worse than limit {topic.max_drawdown_limit*100:.2f}%")
    if val_dd < topic.max_drawdown_limit:
        failures.append(f"VAL_MAX_DD {val_dd*100:.2f}% worse than limit {topic.max_drawdown_limit*100:.2f}%")
    if is_sh < topic.min_is_sharpe:
        failures.append(f"IS_SHARPE {is_sh:.2f} < {topic.min_is_sharpe:.2f}")
    if val_trades < topic.min_val_trades:
        failures.append(f"VAL_TRADES {val_trades} < {topic.min_val_trades}")
    if turnover > topic.max_annual_turnover:
        failures.append(f"TURNOVER {turnover*100:.0f}%/yr > {topic.max_annual_turnover*100:.0f}%/yr")
    if stress_cagr <= 0.0:
        failures.append(f"STRESS_COST_VAL_CAGR {stress_cagr*100:+.2f}% <= 0% at {topic.stress_cost_bps_one_way:.0f}bps")
    if top2_share > topic.max_top2_pnl_share and top2_info.get("closed_trades", 0) >= 6:
        failures.append(f"TOP2_CONCENTRATION {top2_share*100:.1f}% > {topic.max_top2_pnl_share*100:.0f}%")

    # Composite score (higher is better)
    cagr_term = float(np.clip(val_cagr, -0.50, 0.50)) * 3.0
    calmar_term = float(np.clip(val_calmar, -2.0, 3.0)) * 0.25
    gen_gap_penalty = max(0.0, is_sh - val_sh - 0.35) * 0.25
    conc_penalty = max(0.0, top2_share - 0.50) * 0.60
    dd_excess_penalty = max(0.0, abs(dev_dd) - abs(topic.max_drawdown_limit)) * 3.0
    stability_bonus = (stab_ratio - 0.80) * 0.30 if perturbation.get("tested", 0) > 0 else 0.0

    score = (
        0.45 * val_sh
        + 0.20 * is_sh
        + 0.20 * cagr_term
        + calmar_term
        + 0.20 * float(np.clip(stress_sh, -2.0, 3.0))
        + stability_bonus
        - gen_gap_penalty
        - conc_penalty
        - dd_excess_penalty
    )

    passed_gates = len(failures) == 0
    target_met = (
        passed_gates
        and val_cagr >= topic.target_val_cagr
        and val_sh >= topic.target_val_sharpe
    )
    return float(round(score, 6)), passed_gates, target_met, failures


def evaluate_strategy(
    topic: TopicConfig,
    strategy_path: Path,
    unlock_holdout: bool = False,
    export_exp_id: str | None = None,
    conclusion: str = "",
) -> EvaluationResult:
    """Evaluate a strategy file strictly against TopicConfig."""
    t0 = time.perf_counter()
    try:
        module = _load_strategy_module(strategy_path)
        strategy_name = str(getattr(module, "STRATEGY_NAME", strategy_path.stem))
        strategy_hypothesis = str(getattr(module, "STRATEGY_HYPOTHESIS", ""))
        default_params = dict(getattr(module, "DEFAULT_PARAMS", {}) or {})

        # Load universe with warm-up buffer (2 years prior to start_date for MA250/300)
        warmup_start = (pd.Timestamp(topic.start_date) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
        fetch_symbols = list(dict.fromkeys(topic.symbols + [topic.benchmark_symbol]))
        bars_raw = load_universe(fetch_symbols, start=warmup_start, end=topic.end_date)

        # Strictly slice dev bars (< holdout_start) so strategy NEVER sees Holdout during loop!
        bars_trade_dev = _slice_bars(
            {s: bars_raw[s] for s in topic.symbols},
            end_exclusive=topic.holdout_start,
        )
        bench_full_close = bars_raw[topic.benchmark_symbol]["close"].astype(float)

        # 1. Run candidate strategy on dev timeline (< holdout_start)
        raw_dev = module.generate_signals(bars_trade_dev, default_params) if default_params else module.generate_signals(bars_trade_dev)
        weights_dev, reasons_dev, indicators_dev, eff_params = _normalize_signal_output(
            raw_dev, topic.symbols, topic.max_gross_leverage
        )
        if not eff_params:
            eff_params = default_params

        # Trim weights & bars to official start_date..holdout_start-1 for backtesting
        start_ts = pd.Timestamp(topic.start_date)
        val_ts = pd.Timestamp(topic.val_start)
        is_end_ts = val_ts - pd.Timedelta(days=1)

        weights_dev_eval = weights_dev.loc[weights_dev.index >= start_ts]
        if len(weights_dev_eval) < 40:
            raise ValueError(f"Too few trading days ({len(weights_dev_eval)}) in dev window >= {topic.start_date}.")

        # 2. Causal prefix invariance check at val_start
        causal_ok, max_prefix_diff, causal_msg = _check_causal_prefix_invariance(
            module=module,
            bars_full=bars_trade_dev,
            weights_full=weights_dev,
            symbols=topic.symbols,
            max_leverage=topic.max_gross_leverage,
            checkpoint_date=val_ts,
            params=default_params if default_params else None,
        )

        # 3. Run baseline backtest on dev window
        cfg_base = _make_backtest_config(topic)
        res_dev = run_backtest(bars_trade_dev, weights_dev_eval, config=cfg_base, reasons=reasons_dev)
        norm_net = res_dev.nav_net / float(res_dev.nav_net.iloc[0])
        norm_gross = res_dev.nav_gross / float(res_dev.nav_gross.iloc[0])
        bench_dev = bench_full_close.reindex(res_dev.dates).ffill().bfill()
        bench_dev = bench_dev / float(bench_dev.iloc[0])

        m_dev = _compute_scope_metrics(
            norm_net, norm_gross, bench_dev, res_dev.turnover_daily,
            res_dev.trades, res_dev.closed_trades,
        )
        m_is = _compute_scope_metrics(
            norm_net, norm_gross, bench_dev, res_dev.turnover_daily,
            res_dev.trades, res_dev.closed_trades, end_dt=is_end_ts,
        )
        m_val = _compute_scope_metrics(
            norm_net, norm_gross, bench_dev, res_dev.turnover_daily,
            res_dev.trades, res_dev.closed_trades, start_dt=val_ts,
        )
        if m_dev is None or m_is is None or m_val is None:
            raise ValueError("Failed to compute IS or Val metrics; check date ranges.")

        # 4. High-cost stress test (e.g. 20 bps one-way)
        cfg_stress = _make_backtest_config(topic, one_way_cost_bps=topic.stress_cost_bps_one_way)
        res_stress = run_backtest(bars_trade_dev, weights_dev_eval, config=cfg_stress)
        s_norm_net = res_stress.nav_net / float(res_stress.nav_net.iloc[0])
        s_norm_gross = res_stress.nav_gross / float(res_stress.nav_gross.iloc[0])
        m_stress_val = _compute_scope_metrics(
            s_norm_net, s_norm_gross, bench_dev, res_stress.turnover_daily,
            res_stress.trades, res_stress.closed_trades, start_dt=val_ts,
        )
        if m_stress_val is None:
            raise ValueError("Failed to compute stress Val metrics.")

        # 5. Top-2 trade concentration & parameter perturbation stability
        top2_info = _compute_top2_concentration(res_dev)
        perturbation = _run_param_perturbation(
            module, bars_trade_dev, topic, eff_params,
            m_val["net"].get("sharpe"), bench_dev,
        )

        # 6. Yearly breakdown & failure diagnostics
        yearly = _compute_yearly_returns(norm_net, norm_gross, bench_dev)
        worst_years = sorted(
            [y for y in yearly if y.get("net") is not None],
            key=lambda y: float(y["net"]),
        )[:3]
        avg_exposure = float(res_dev.weights_history.sum(axis=1).mean())
        avg_weights = {
            s: round(float(res_dev.weights_history[s].mean()), 4)
            for s in topic.symbols
        }
        gross_cagr = m_val["gross"].get("cagr")
        net_cagr = m_val["net"].get("cagr")
        cost_drag_val = (gross_cagr - net_cagr) if (gross_cagr is not None and net_cagr is not None) else None

        score, passed_gates, target_met, gate_failures = _score_and_gate(
            topic=topic,
            m_dev=m_dev,
            m_is=m_is,
            m_val=m_val,
            m_stress_val=m_stress_val,
            top2_info=top2_info,
            perturbation=perturbation,
            causal_ok=causal_ok,
            causal_msg=causal_msg,
        )

        # 7. Optional Holdout unlock & TradingView Viewer report export (ONLY on finalize!)
        holdout_payload: dict[str, Any] | None = None
        if unlock_holdout:
            bars_trade_all = {s: bars_raw[s].sort_index().copy() for s in topic.symbols}
            raw_all = module.generate_signals(bars_trade_all, default_params) if default_params else module.generate_signals(bars_trade_all)
            weights_all, reasons_all, indicators_all, _ = _normalize_signal_output(
                raw_all, topic.symbols, topic.max_gross_leverage
            )

            # Verify causal invariance across the holdout boundary as well!
            holdout_boundary = pd.Timestamp(topic.holdout_start) - pd.Timedelta(days=1)
            common_dev = weights_dev.index.intersection(weights_all.index)
            common_dev = common_dev[common_dev <= holdout_boundary]
            holdout_leak_diff = (
                float((weights_dev.loc[common_dev] - weights_all.loc[common_dev]).abs().to_numpy().max())
                if len(common_dev) > 0
                else 0.0
            )
            holdout_causal_ok = holdout_leak_diff <= 1e-6

            weights_all_eval = weights_all.loc[weights_all.index >= start_ts]
            res_all = run_backtest(bars_trade_all, weights_all_eval, config=cfg_base, reasons=reasons_all)
            all_net = res_all.nav_net / float(res_all.nav_net.iloc[0])
            all_gross = res_all.nav_gross / float(res_all.nav_gross.iloc[0])
            bench_all = bench_full_close.reindex(res_all.dates).ffill().bfill()
            bench_all = bench_all / float(bench_all.iloc[0])

            holdout_ts = pd.Timestamp(topic.holdout_start)
            m_full = _compute_scope_metrics(
                all_net, all_gross, bench_all, res_all.turnover_daily,
                res_all.trades, res_all.closed_trades,
            )
            m_holdout = _compute_scope_metrics(
                all_net, all_gross, bench_all, res_all.turnover_daily,
                res_all.trades, res_all.closed_trades, start_dt=holdout_ts,
            )
            yearly_full = _compute_yearly_returns(all_net, all_gross, bench_all)

            exported_report_path: str | None = None
            if export_exp_id:
                report_path = generate_report(
                    exp_id=export_exp_id,
                    name=f"[AutoResearch] {topic.name} — {strategy_name}",
                    result=res_all,
                    benchmark_nav=bench_full_close,
                    benchmark_name=topic.benchmark_name,
                    oos_start=topic.val_start,
                    hypothesis=strategy_hypothesis or topic.description,
                    params=eff_params,
                    indicators=indicators_all,
                    conclusion=conclusion or f"AutoResearch 优胜策略（Holdout 盲测解锁起点 {topic.holdout_start}）",
                    update_log=True,
                )
                exported_report_path = str(report_path)

            holdout_payload = _sanitize_json(
                {
                    "holdout_start": topic.holdout_start,
                    "holdout_causal_ok": holdout_causal_ok,
                    "holdout_boundary_max_diff": holdout_leak_diff,
                    "holdout_metrics": m_holdout,
                    "full_metrics": m_full,
                    "yearly_full": yearly_full,
                    "exported_exp_id": export_exp_id,
                    "exported_report_path": exported_report_path,
                }
            )

        elapsed = round(time.perf_counter() - t0, 3)
        return EvaluationResult(
            ok=True,
            score=score,
            passed_gates=passed_gates,
            target_met=target_met,
            gate_failures=gate_failures,
            strategy_name=strategy_name,
            strategy_hypothesis=strategy_hypothesis,
            params=_sanitize_json(eff_params),
            metrics=_sanitize_json({"dev": m_dev, "is": m_is, "val": m_val}),
            robustness=_sanitize_json(
                {
                    "causal_ok": causal_ok,
                    "causal_max_diff": max_prefix_diff,
                    "causal_msg": causal_msg,
                    "stress_cost_bps_one_way": topic.stress_cost_bps_one_way,
                    "stress_val": m_stress_val,
                    "top2_concentration": top2_info,
                    "param_perturbation": perturbation,
                }
            ),
            diagnostics=_sanitize_json(
                {
                    "yearly_dev": yearly,
                    "worst_years": worst_years,
                    "worst_drawdown_episode": _find_worst_drawdown_episode(norm_net),
                    "avg_gross_exposure": round(avg_exposure, 4),
                    "avg_symbol_weights": avg_weights,
                    "val_cost_drag_cagr": cost_drag_val,
                    "margin_calls": int(res_dev.margin_calls),
                }
            ),
            holdout=holdout_payload,
            elapsed_sec=elapsed,
        )
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        return EvaluationResult(
            ok=False,
            score=-1e9,
            passed_gates=False,
            target_met=False,
            gate_failures=[f"RUNTIME_ERROR: {exc}"],
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}",
            elapsed_sec=elapsed,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Immutable Quant AutoResearch Judge")
    parser.add_argument("--topic-config", required=True, help="Path to topic.json")
    parser.add_argument("--strategy", required=True, help="Path to strategy.py")
    parser.add_argument("--unlock-holdout", action="store_true", help="Unlock Holdout blind test (finalize only)")
    parser.add_argument("--export-exp-id", default=None, help="Export final TradingView report to experiments/<exp_id>")
    parser.add_argument("--conclusion", default="", help="Conclusion text for LOG.md")
    parser.add_argument("--output-json", default=None, help="Optional path to write EvaluationResult JSON")
    args = parser.parse_args()

    topic = TopicConfig.load(Path(args.topic_config))
    res = evaluate_strategy(
        topic=topic,
        strategy_path=Path(args.strategy),
        unlock_holdout=args.unlock_holdout,
        export_exp_id=args.export_exp_id,
        conclusion=args.conclusion,
    )
    payload = json.dumps(_sanitize_json(res.to_dict()), ensure_ascii=False, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(payload, encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
