"""Performance metrics, TradingView JSON report export, and experiment ledger."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from viewer.metadata import load_stars, save_json, set_star, signature, summarize

import numpy as np
import pandas as pd

from core.backtest import BacktestResult, ClosedTrade, TradeRecord

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments"
TRADING_DAYS_PER_YEAR = 252.0


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy/pandas scalars into strict JSON values."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _compute_drawdown_series(nav: pd.Series) -> pd.Series:
    peak = nav.cummax()
    return (nav / peak) - 1.0


def _max_dd_duration_days(nav: pd.Series) -> int:
    if nav.empty:
        return 0
    peak = nav.cummax()
    is_underwater = nav < peak
    if not is_underwater.any():
        return 0

    max_days = 0
    dd_start: pd.Timestamp | None = None
    for dt, underwater in is_underwater.items():
        if underwater:
            if dd_start is None:
                dd_start = dt
            days = (dt - dd_start).days
            if days > max_days:
                max_days = days
        else:
            dd_start = None
    return int(max_days)


def compute_nav_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
) -> dict[str, float | None]:
    """Compute standardized return and risk metrics for a NAV series."""
    clean = nav.dropna()
    if len(clean) < 2 or clean.iloc[0] <= 0:
        return {
            "total_return": None,
            "cagr": None,
            "volatility": None,
            "sharpe": None,
            "sortino": None,
            "max_drawdown": None,
            "max_dd_duration_days": 0,
            "calmar": None,
            "annual_turnover": None,
        }

    norm_nav = clean / float(clean.iloc[0])
    total_return = float(norm_nav.iloc[-1] - 1.0)
    cal_days = max((norm_nav.index[-1] - norm_nav.index[0]).days, 1)
    years = cal_days / 365.25
    cagr = float((norm_nav.iloc[-1] ** (1.0 / years)) - 1.0) if norm_nav.iloc[-1] > 0 and years > 0 else None

    rets = norm_nav.pct_change().dropna()
    if len(rets) > 1:
        vol = float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        mean_ann = float(rets.mean() * TRADING_DAYS_PER_YEAR)
        sharpe = float(mean_ann / vol) if vol > 1e-12 else None

        downside = rets[rets < 0.0]
        if len(downside) > 0:
            down_dev = float(math.sqrt(float((downside**2).mean())) * math.sqrt(TRADING_DAYS_PER_YEAR))
            sortino = float(mean_ann / down_dev) if down_dev > 1e-12 else None
        else:
            sortino = None
    else:
        vol = None
        sharpe = None
        sortino = None

    dd = _compute_drawdown_series(norm_nav)
    max_dd = float(dd.min())
    max_dd_days = _max_dd_duration_days(norm_nav)
    calmar = float(cagr / abs(max_dd)) if (cagr is not None and max_dd < -1e-12) else None

    ann_turnover: float | None = None
    if turnover is not None:
        to_slice = turnover.reindex(norm_nav.index).fillna(0.0)
        ann_turnover = float(to_slice.mean() * TRADING_DAYS_PER_YEAR)

    return {
        "total_return": total_return,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_dd_duration_days": max_dd_days,
        "calmar": calmar,
        "annual_turnover": ann_turnover,
    }


def _compute_trade_stats(
    trades: list[TradeRecord],
    closed_trades: list[ClosedTrade],
    start_dt: pd.Timestamp | None = None,
    end_dt: pd.Timestamp | None = None,
) -> dict[str, Any]:
    filtered_trades = [
        t for t in trades
        if (start_dt is None or t.date >= start_dt) and (end_dt is None or t.date <= end_dt)
    ]
    filtered_closed = [
        ct for ct in closed_trades
        if (start_dt is None or ct.exit_date >= start_dt) and (end_dt is None or ct.exit_date <= end_dt)
    ]

    total_trades = len(filtered_trades)
    if filtered_closed:
        wins = [ct for ct in filtered_closed if ct.return_pct > 0]
        gross_profit = sum(ct.pnl for ct in filtered_closed if ct.pnl > 0)
        gross_loss = abs(sum(ct.pnl for ct in filtered_closed if ct.pnl < 0))
        win_rate = len(wins) / len(filtered_closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-12 else (float("inf") if gross_profit > 0 else None)
        if profit_factor is not None and not math.isfinite(profit_factor):
            profit_factor = None
        avg_holding_days = sum(ct.holding_days for ct in filtered_closed) / len(filtered_closed)
    else:
        win_rate = None
        profit_factor = None
        avg_holding_days = None

    return {
        "total_trades": total_trades,
        "closed_count": len(filtered_closed),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_holding_days": avg_holding_days,
    }


def _compute_scope_metrics(
    nav_net: pd.Series,
    nav_gross: pd.Series,
    bench_nav: pd.Series | None,
    turnover: pd.Series,
    trades: list[TradeRecord],
    closed_trades: list[ClosedTrade],
    start_dt: pd.Timestamp | None = None,
    end_dt: pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    mask = pd.Series(True, index=nav_net.index)
    if start_dt is not None:
        mask &= nav_net.index >= start_dt
    if end_dt is not None:
        mask &= nav_net.index <= end_dt

    s_net = nav_net.loc[mask]
    if len(s_net) < 2:
        return None

    s_gross = nav_gross.loc[mask]
    s_to = turnover.loc[mask]
    m_net = compute_nav_metrics(s_net, s_to)
    m_gross = compute_nav_metrics(s_gross, s_to)

    m_bench = None
    excess_cagr = None
    if bench_nav is not None:
        s_bench = bench_nav.reindex(s_net.index).ffill().dropna()
        if len(s_bench) >= 2:
            m_bench = compute_nav_metrics(s_bench, None)
            if m_net["cagr"] is not None and m_bench["cagr"] is not None:
                excess_cagr = float(m_net["cagr"] - m_bench["cagr"])

    t_stats = _compute_trade_stats(trades, closed_trades, start_dt=s_net.index[0], end_dt=s_net.index[-1])
    return {
        "start": s_net.index[0].strftime("%Y-%m-%d"),
        "end": s_net.index[-1].strftime("%Y-%m-%d"),
        "days": int(len(s_net)),
        "net": m_net,
        "gross": m_gross,
        "benchmark": m_bench,
        "excess_cagr": excess_cagr,
        "trades": t_stats,
    }


def _compute_yearly_returns(
    nav_net: pd.Series,
    nav_gross: pd.Series,
    bench_nav: pd.Series | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    years = sorted(nav_net.index.year.unique())

    for yr in years:
        yr_mask = nav_net.index.year == yr
        yr_net = nav_net.loc[yr_mask]
        yr_gross = nav_gross.loc[yr_mask]
        if yr_net.empty:
            continue

        prev_mask = nav_net.index < yr_net.index[0]
        base_net = float(nav_net.loc[prev_mask].iloc[-1]) if prev_mask.any() else float(yr_net.iloc[0])
        base_gross = float(nav_gross.loc[prev_mask].iloc[-1]) if prev_mask.any() else float(yr_gross.iloc[0])

        ret_net = (float(yr_net.iloc[-1]) / base_net) - 1.0 if base_net > 0 else None
        ret_gross = (float(yr_gross.iloc[-1]) / base_gross) - 1.0 if base_gross > 0 else None
        max_dd = float(_compute_drawdown_series(yr_net).min())

        ret_bench = None
        excess = None
        if bench_nav is not None:
            b_aligned = bench_nav.reindex(nav_net.index).ffill()
            yr_bench = b_aligned.loc[yr_mask].dropna()
            if not yr_bench.empty:
                b_prev = b_aligned.loc[prev_mask].dropna()
                base_bench = float(b_prev.iloc[-1]) if not b_prev.empty else float(yr_bench.iloc[0])
                if base_bench > 0:
                    ret_bench = (float(yr_bench.iloc[-1]) / base_bench) - 1.0
                    if ret_net is not None:
                        excess = float(ret_net - ret_bench)

        rows.append(
            {
                "year": int(yr),
                "net": ret_net,
                "gross": ret_gross,
                "benchmark": ret_bench,
                "excess": excess,
                "max_dd": max_dd,
            }
        )
    return rows


def _normalize_indicators(
    indicators: dict[str, Any] | None,
    symbols: list[str],
) -> dict[str, dict[str, pd.Series]]:
    if not indicators:
        return {}
    if len(symbols) == 1 and all(isinstance(v, pd.Series) for v in indicators.values()):
        return {symbols[0]: {str(k): v for k, v in indicators.items()}}
    out: dict[str, dict[str, pd.Series]] = {}
    for sym, ind_map in indicators.items():
        if isinstance(ind_map, dict):
            out[str(sym)] = {str(k): v for k, v in ind_map.items() if isinstance(v, pd.Series)}
    return out


def _build_charts_payload(
    result: BacktestResult,
    indicators: dict[str, dict[str, pd.Series]],
) -> dict[str, Any]:
    charts: dict[str, Any] = {}
    start_dt = result.dates[0]
    end_dt = result.dates[-1]

    for sym, df in result.bars.items():
        sliced = df.loc[start_dt:end_dt].sort_index()
        sliced = sliced[~sliced.index.duplicated(keep="last")]

        bars_list = [
            {
                "time": dt.strftime("%Y-%m-%d"),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]) if pd.notna(row["volume"]) else 0.0,
            }
            for dt, row in sliced.iterrows()
        ]

        sym_trades = sorted(
            [t for t in result.trades if t.symbol == sym],
            key=lambda t: t.date,
        )
        markers_list = []
        for t in sym_trades:
            is_buy = t.side == "BUY"
            wt_pct = round(t.new_weight * 100)
            markers_list.append(
                {
                    "time": t.date.strftime("%Y-%m-%d"),
                    "position": "belowBar" if is_buy else "aboveBar",
                    "color": "#26a69a" if is_buy else "#ef5350",
                    "shape": "arrowUp" if is_buy else "arrowDown",
                    "text": f"{'B' if is_buy else 'S'} {wt_pct}%",
                    "side": t.side,
                    "price": float(t.price),
                    "new_weight": float(t.new_weight),
                    "reason": t.reason,
                }
            )

        ind_payload: dict[str, list[dict[str, Any]]] = {}
        for ind_name, ser in indicators.get(sym, {}).items():
            s_aligned = ser.reindex(sliced.index).dropna()
            ind_payload[ind_name] = [
                {"time": dt.strftime("%Y-%m-%d"), "value": float(val)}
                for dt, val in s_aligned.items()
                if math.isfinite(float(val))
            ]

        charts[sym] = {
            "bars": bars_list,
            "markers": markers_list,
            "indicators": ind_payload,
        }
    return charts


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:+.2f}%" if val is not None else "N/A"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def _build_summary_markdown(report: dict[str, Any]) -> str:
    m_all = report["metrics"]["all"]
    m_is = report["metrics"].get("is")
    m_oos = report["metrics"].get("oos")

    lines = [
        f"# {report['name']} (`{report['id']}`)",
        "",
        f"- **生成时间**: {report['created_at']}",
        f"- **标的池**: {', '.join(report['symbols'])}",
        f"- **基准**: {report['benchmark_name']}",
        f"- **OOS 起点**: {report['oos_start'] or '未划分'}",
        f"- **撮合设定**: `{report['config']['execution']}`, 佣金 `{report['config']['commission_bps']} bps`, 滑点 `{report['config']['slippage_bps']} bps`",
        "",
        "## 核心假设",
        "",
        report["hypothesis"],
        "",
        "## 核心绩效总览",
        "",
        "| 区间 | 口径 | 累计收益 | 年化收益 | 年化波动 | 夏普 | 索提诺 | 最大回撤 | 回撤修复(天) | 年化换手 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for scope_label, scope in [("全样本", m_all), ("样本内 (IS)", m_is), ("样本外 (OOS)", m_oos)]:
        if not scope:
            continue
        for key, label in [("net", "Net (扣费)"), ("gross", "Gross (免佣)"), ("benchmark", "Benchmark")]:
            item = scope.get(key)
            if not item:
                continue
            lines.append(
                f"| {scope_label} | {label} | {_fmt_pct(item['total_return'])} | {_fmt_pct(item['cagr'])} | "
                f"{_fmt_pct(item['volatility'])} | {_fmt_num(item['sharpe'])} | {_fmt_num(item['sortino'])} | "
                f"{_fmt_pct(item['max_drawdown'])} | {item['max_dd_duration_days']} | "
                f"{_fmt_pct(item['annual_turnover']) if item['annual_turnover'] is not None else '-'} |"
            )

    t_all = m_all["trades"]
    lines.extend(
        [
            "",
            "## 交易统计",
            "",
            f"- **总成交笔数**: {t_all['total_trades']} (已平仓 {t_all['closed_count']} 笔)",
            f"- **胜率**: {_fmt_pct(t_all['win_rate'])} | **盈亏比**: {_fmt_num(t_all['profit_factor'])} | **平均持仓天数**: {_fmt_num(t_all['avg_holding_days'], 1)}",
            "",
            "## 分年度收益",
            "",
            "| 年份 | Net | Gross | Benchmark | 超额 | 年内最大回撤 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for yr in report["yearly_returns"]:
        lines.append(
            f"| {yr['year']} | {_fmt_pct(yr['net'])} | {_fmt_pct(yr['gross'])} | "
            f"{_fmt_pct(yr['benchmark'])} | {_fmt_pct(yr['excess'])} | {_fmt_pct(yr['max_dd'])} |"
        )

    return "\n".join(lines) + "\n"


def _update_experiment_log(
    log_path: Path,
    report: dict[str, Any],
    conclusion: str,
    starred: bool = False,
) -> None:
    header = (
        "# 实验总账 (Experiments Log)\n\n"
        "| ID | 日期 | 名称 | 标的 | OOS起点 | 全期净年化 | 全期夏普 | 最大回撤 | OOS净夏普 | OOS年化 | 交易次数 | 结论/备注 |\n"
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"
    )
    m_all_net = report["metrics"]["all"]["net"]
    m_oos = report["metrics"].get("oos")
    oos_sharpe = _fmt_num(m_oos["net"]["sharpe"]) if m_oos else "-"
    oos_cagr = _fmt_pct(m_oos["net"]["cagr"]) if m_oos else "-"
    date_str = report["created_at"][:10]
    symbols_str = ", ".join(report["symbols"])
    safe_conclusion = (conclusion or "-").replace("|", "/").replace("\n", " ").strip()
    display_name = report["name"]
    if starred and not display_name.startswith("★ "):
        display_name = f"★ {display_name}"

    row = (
        f"| `{report['id']}` | {date_str} | {display_name} | {symbols_str} | "
        f"{report['oos_start'] or '-'} | {_fmt_pct(m_all_net['cagr'])} | {_fmt_num(m_all_net['sharpe'])} | "
        f"{_fmt_pct(m_all_net['max_drawdown'])} | {oos_sharpe} | {oos_cagr} | "
        f"{report['metrics']['all']['trades']['total_trades']} | {safe_conclusion} |\n"
    )

    if not log_path.exists():
        log_path.write_text(header + row, encoding="utf-8")
        return

    existing_lines = log_path.read_text(encoding="utf-8").splitlines(keepends=True)
    target_token = f"| `{report['id']}` |"
    replaced = False
    new_lines: list[str] = []
    for line in existing_lines:
        if line.startswith(target_token):
            new_lines.append(row)
            replaced = True
        else:
            new_lines.append(line)

    if not replaced:
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        new_lines.append(row)

    log_path.write_text("".join(new_lines), encoding="utf-8")


def generate_report(
    exp_id: str,
    name: str,
    hypothesis: str,
    result: BacktestResult,
    benchmark_nav: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
    oos_start: str | None = None,
    params: dict[str, Any] | None = None,
    indicators: dict[str, Any] | None = None,
    conclusion: str = "",
    update_log: bool = True,
    experiments_dir: Path | None = None,
    starred: bool | None = None,
) -> Path:
    """Export report.json, summary.md, and optionally update experiments/LOG.md."""
    base_dir = experiments_dir or EXPERIMENTS_DIR
    exp_dir = base_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    symbols = list(result.bars.keys())
    norm_net = result.nav_net / float(result.nav_net.iloc[0])
    norm_gross = result.nav_gross / float(result.nav_gross.iloc[0])

    norm_bench: pd.Series | None = None
    if benchmark_nav is not None and not benchmark_nav.empty:
        aligned_b = benchmark_nav.reindex(result.dates).ffill().bfill()
        if not aligned_b.empty and float(aligned_b.iloc[0]) > 0:
            norm_bench = aligned_b / float(aligned_b.iloc[0])

    oos_dt = pd.Timestamp(oos_start) if oos_start else None
    is_end_dt = (oos_dt - pd.Timedelta(days=1)) if oos_dt is not None else None

    m_all = _compute_scope_metrics(
        norm_net, norm_gross, norm_bench, result.turnover_daily,
        result.trades, result.closed_trades,
    )
    m_is = (
        _compute_scope_metrics(
            norm_net, norm_gross, norm_bench, result.turnover_daily,
            result.trades, result.closed_trades, end_dt=is_end_dt,
        )
        if is_end_dt is not None
        else None
    )
    m_oos = (
        _compute_scope_metrics(
            norm_net, norm_gross, norm_bench, result.turnover_daily,
            result.trades, result.closed_trades, start_dt=oos_dt,
        )
        if oos_dt is not None
        else None
    )

    dd_net = _compute_drawdown_series(norm_net)
    dd_bench = _compute_drawdown_series(norm_bench) if norm_bench is not None else None

    equity_curve = []
    for dt in result.dates:
        equity_curve.append(
            {
                "time": dt.strftime("%Y-%m-%d"),
                "net": float(norm_net.at[dt]),
                "gross": float(norm_gross.at[dt]),
                "benchmark": float(norm_bench.at[dt]) if norm_bench is not None else None,
                "dd_net": float(dd_net.at[dt]),
                "dd_benchmark": float(dd_bench.at[dt]) if dd_bench is not None else None,
            }
        )

    holdings = {
        "dates": [dt.strftime("%Y-%m-%d") for dt in result.dates],
        "series": {
            sym: [float(v) for v in result.weights_history[sym].tolist()]
            for sym in symbols
        },
    }

    trades_payload = [
        {
            "date": t.date.strftime("%Y-%m-%d"),
            "symbol": t.symbol,
            "side": t.side,
            "price": float(t.price),
            "shares": float(t.shares),
            "value": float(t.value),
            "cost": float(t.cost),
            "prev_weight": float(t.prev_weight),
            "new_weight": float(t.new_weight),
            "reason": t.reason,
        }
        for t in result.trades
    ]

    closed_payload = [
        {
            "symbol": ct.symbol,
            "entry_date": ct.entry_date.strftime("%Y-%m-%d"),
            "exit_date": ct.exit_date.strftime("%Y-%m-%d"),
            "entry_price": float(ct.entry_price),
            "exit_price": float(ct.exit_price),
            "return_pct": float(ct.return_pct),
            "holding_days": int(ct.holding_days),
            "pnl": float(ct.pnl),
        }
        for ct in result.closed_trades
    ]

    norm_indicators = _normalize_indicators(indicators, symbols)
    charts_payload = _build_charts_payload(result, norm_indicators)
    yearly_returns = _compute_yearly_returns(norm_net, norm_gross, norm_bench)

    report = {
        "id": exp_id,
        "name": name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hypothesis": hypothesis,
        "params": params or {},
        "symbols": symbols,
        "benchmark_name": benchmark_name,
        "oos_start": oos_start,
        "config": {
            "execution": result.config.execution,
            "commission_bps": float(result.config.commission_bps),
            "slippage_bps": float(result.config.slippage_bps),
            "initial_capital": float(result.config.initial_capital),
            "rebalance_threshold": float(result.config.rebalance_threshold),
            "cash_rate_annual": float(result.config.cash_rate_annual),
            "max_gross_leverage": float(result.config.max_gross_leverage),
            "borrow_rate_annual": float(result.config.borrow_rate_annual),
            "maintenance_margin": float(result.config.maintenance_margin),
        },
        "margin_calls": int(result.margin_calls),
        "metrics": {
            "all": m_all,
            "is": m_is,
            "oos": m_oos,
        },
        "yearly_returns": yearly_returns,
        "equity_curve": equity_curve,
        "holdings": holdings,
        "trades": trades_payload,
        "closed_trades": closed_payload,
        "charts": charts_payload,
    }

    clean_report = _sanitize_json(report)
    report_path = exp_dir / "report.json"
    report_path.write_text(
        json.dumps(clean_report, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )

    save_json(exp_dir / "meta.json", summarize(clean_report, signature(report_path)))

    summary_path = exp_dir / "summary.md"
    summary_path.write_text(_build_summary_markdown(clean_report), encoding="utf-8")

    if starred is not None:
        set_star(base_dir, exp_id, bool(starred), sync_log=not update_log)

    if update_log:
        _update_experiment_log(
            base_dir / "LOG.md",
            clean_report,
            conclusion,
            starred=(exp_id in load_stars(base_dir)),
        )

    return report_path
