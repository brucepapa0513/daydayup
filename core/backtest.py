"""Daily timing & rotation vectorized/accounting backtester with strict anti-lookahead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    execution: Literal["next_open", "next_close"] = "next_open"
    commission_bps: float = 5.0
    slippage_bps: float = 5.0
    initial_capital: float = 100_000.0
    rebalance_threshold: float = 0.01
    cash_rate_annual: float = 0.0
    rebalance_on_signal_change_only: bool = False
    max_gross_leverage: float = 1.0
    borrow_rate_annual: float = 0.0
    maintenance_margin: float = 0.0


@dataclass
class TradeRecord:
    date: pd.Timestamp
    symbol: str
    side: Literal["BUY", "SELL"]
    price: float
    shares: float
    value: float
    cost: float
    prev_weight: float
    new_weight: float
    reason: str = ""


@dataclass
class ClosedTrade:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    return_pct: float
    holding_days: int
    pnl: float


@dataclass
class BacktestResult:
    config: BacktestConfig
    dates: pd.DatetimeIndex
    nav_net: pd.Series
    nav_gross: pd.Series
    returns_net: pd.Series
    returns_gross: pd.Series
    weights_history: pd.DataFrame
    turnover_daily: pd.Series
    trades: list[TradeRecord] = field(default_factory=list)
    closed_trades: list[ClosedTrade] = field(default_factory=list)
    margin_calls: int = 0
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)


def _normalize_inputs(
    bars: pd.DataFrame | dict[str, pd.DataFrame],
    target_weights: pd.Series | pd.DataFrame,
    reasons: pd.Series | pd.DataFrame | None = None,
    max_leverage: float = 1.0,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame | None]:
    if isinstance(bars, pd.DataFrame):
        if isinstance(target_weights, pd.DataFrame):
            if target_weights.shape[1] != 1:
                raise ValueError("Single DataFrame bars requires Series or 1-column DataFrame weights")
            sym = str(target_weights.columns[0])
            weights_df = target_weights.copy()
        else:
            sym = str(target_weights.name) if target_weights.name else "ASSET"
            weights_df = target_weights.to_frame(name=sym)
        bars_dict = {sym: bars.copy()}
    elif isinstance(bars, dict):
        bars_dict = {str(k): v.copy() for k, v in bars.items()}
        if isinstance(target_weights, pd.Series):
            if len(bars_dict) != 1:
                raise ValueError("Multi-asset bars dict requires a DataFrame of target_weights")
            sym = next(iter(bars_dict))
            weights_df = target_weights.to_frame(name=sym)
        else:
            weights_df = target_weights.copy()
    else:
        raise TypeError("bars must be a DataFrame or dict[str, DataFrame]")

    weights_df.index = pd.to_datetime(weights_df.index).normalize()
    weights_df = weights_df.sort_index()
    weights_df = weights_df.reindex(columns=list(bars_dict.keys()), fill_value=0.0)
    weights_df = (
        weights_df.fillna(0.0)
        .clip(lower=0.0, upper=float(max_leverage))
        .astype(np.float64)
    )

    row_sums = weights_df.sum(axis=1)
    over = row_sums > float(max_leverage) + 1e-6
    if over.any():
        weights_df.loc[over] = (
            weights_df.loc[over]
            .div(row_sums.loc[over], axis=0)
            .mul(float(max_leverage))
        )

    reasons_df: pd.DataFrame | None = None
    if reasons is not None:
        if isinstance(reasons, pd.Series):
            sym = next(iter(bars_dict))
            reasons_df = reasons.to_frame(name=sym)
        else:
            reasons_df = reasons.copy()
        reasons_df.index = pd.to_datetime(reasons_df.index).normalize()
        reasons_df = reasons_df.reindex(index=weights_df.index, columns=list(bars_dict.keys())).fillna("")

    return bars_dict, weights_df, reasons_df


def _simulate_portfolio(
    bars_dict: dict[str, pd.DataFrame],
    shifted_weights: pd.DataFrame,
    reasons_shifted: pd.DataFrame | None,
    config: BacktestConfig,
    fee_rate: float,
    record_trades: bool,
) -> tuple[pd.Series, pd.DataFrame, pd.Series, list[TradeRecord], list[ClosedTrade], int]:
    dates = shifted_weights.index
    symbols = list(bars_dict.keys())
    n_days = len(dates)

    # Pre-align open and close price arrays for fast daily accounting
    open_mat = pd.DataFrame({s: bars_dict[s]["open"].reindex(dates) for s in symbols}, index=dates)
    close_mat = pd.DataFrame({s: bars_dict[s]["close"].reindex(dates) for s in symbols}, index=dates)

    cash = float(config.initial_capital)
    shares: dict[str, float] = {s: 0.0 for s in symbols}
    last_close: dict[str, float] = {s: np.nan for s in symbols}

    # Cost-basis tracking for closed trade statistics
    avg_entry_price: dict[str, float] = {s: 0.0 for s in symbols}
    entry_date: dict[str, pd.Timestamp | None] = {s: None for s in symbols}
    last_exec_target: dict[str, float] = {s: 0.0 for s in symbols}

    nav_vals = np.zeros(n_days, dtype=np.float64)
    turnover_vals = np.zeros(n_days, dtype=np.float64)
    eod_weights_arr = np.zeros((n_days, len(symbols)), dtype=np.float64)

    trades: list[TradeRecord] = []
    closed_trades: list[ClosedTrade] = []
    margin_call_count = 0

    for i, dt in enumerate(dates):
        if i > 0:
            days_elapsed = max((dt - dates[i - 1]).days, 0)
            if cash > 0.0 and config.cash_rate_annual > 0.0:
                cash *= 1.0 + config.cash_rate_annual * (days_elapsed / 365.0)
            elif cash < 0.0 and config.borrow_rate_annual > 0.0:
                # Negative cash is margin debt; interest compounds against us.
                cash *= 1.0 + config.borrow_rate_annual * (days_elapsed / 365.0)

        today_open: dict[str, float] = {}
        today_close: dict[str, float] = {}
        tradable: dict[str, bool] = {}

        for s in symbols:
            o = open_mat.at[dt, s]
            c = close_mat.at[dt, s]
            is_valid = bool(pd.notna(o) and pd.notna(c) and o > 0 and c > 0)
            tradable[s] = is_valid
            if is_valid:
                today_open[s] = float(o)
                today_close[s] = float(c)
            else:
                today_open[s] = last_close[s]
                today_close[s] = last_close[s]

        # Execution price selection (strictly using t-1 signal)
        exec_px = today_open if config.execution == "next_open" else today_close
        port_val_exec = cash + sum(
            shares[s] * exec_px[s] for s in symbols if shares[s] > 0 and np.isfinite(exec_px[s])
        )

        desired_row = shifted_weights.iloc[i]
        cur_weights = {
            s: ((shares[s] * exec_px[s]) / port_val_exec if port_val_exec > 0 and np.isfinite(exec_px[s]) else 0.0)
            for s in symbols
        }

        # Check whether rebalance triggers on any tradable symbol
        if config.rebalance_on_signal_change_only:
            sym_changed = {
                s: bool(tradable[s] and abs(float(desired_row[s]) - last_exec_target[s]) > 1e-8)
                for s in symbols
            }
            should_rebalance = any(sym_changed.values())
        else:
            sym_changed = {s: True for s in symbols}
            should_rebalance = False
            for s in symbols:
                if not tradable[s]:
                    continue
                des_w = float(desired_row[s])
                cur_w = cur_weights[s]
                if abs(des_w - cur_w) >= config.rebalance_threshold:
                    should_rebalance = True
                    break
                if (des_w <= 1e-8 and cur_w > 1e-6) or (des_w > 1e-6 and cur_w <= 1e-8):
                    should_rebalance = True
                    break

        day_traded_notional = 0.0

        if should_rebalance and port_val_exec > 0:
            # 1. Execute SELLS first to free cash
            for s in symbols:
                if not tradable[s] or shares[s] <= 1e-12:
                    continue
                if config.rebalance_on_signal_change_only and (
                    not sym_changed[s] or float(desired_row[s]) >= last_exec_target[s]
                ):
                    continue
                px = exec_px[s]
                des_w = float(desired_row[s])
                cur_val = shares[s] * px
                target_val = 0.0 if des_w <= 1e-8 else port_val_exec * des_w
                if target_val < cur_val - 1e-8:
                    if des_w <= 1e-8:
                        sell_shares = shares[s]
                        sell_val = cur_val
                    else:
                        sell_val = cur_val - target_val
                        sell_shares = min(shares[s], sell_val / px)
                        sell_val = sell_shares * px

                    cost = sell_val * fee_rate
                    cash += sell_val - cost
                    prev_w = cur_weights[s]
                    shares[s] = max(0.0, shares[s] - sell_shares)
                    new_w = (shares[s] * px) / port_val_exec
                    day_traded_notional += sell_val

                    if record_trades and sell_val > 1e-6:
                        reason = str(reasons_shifted.at[dt, s]) if reasons_shifted is not None else ""
                        trades.append(
                            TradeRecord(
                                date=dt,
                                symbol=s,
                                side="SELL",
                                price=px,
                                shares=sell_shares,
                                value=sell_val,
                                cost=cost,
                                prev_weight=prev_w,
                                new_weight=new_w,
                                reason=reason,
                            )
                        )
                        if entry_date[s] is not None and avg_entry_price[s] > 0:
                            ret_pct = (px / avg_entry_price[s]) - 1.0
                            pnl = (px - avg_entry_price[s]) * sell_shares - cost
                            hold_days = max((dt - entry_date[s]).days, 0)
                            closed_trades.append(
                                ClosedTrade(
                                    symbol=s,
                                    entry_date=entry_date[s],
                                    exit_date=dt,
                                    entry_price=avg_entry_price[s],
                                    exit_price=px,
                                    return_pct=ret_pct,
                                    holding_days=hold_days,
                                    pnl=pnl,
                                )
                            )
                    if shares[s] <= 1e-10:
                        shares[s] = 0.0
                        avg_entry_price[s] = 0.0
                        entry_date[s] = None

            # 2. Execute BUYS scaled by available cash after fees
            buy_requests: dict[str, float] = {}
            for s in symbols:
                if not tradable[s]:
                    continue
                if config.rebalance_on_signal_change_only and (
                    not sym_changed[s] or float(desired_row[s]) <= last_exec_target[s]
                ):
                    continue
                px = exec_px[s]
                des_w = float(desired_row[s])
                cur_val = shares[s] * px
                target_val = port_val_exec * des_w
                if target_val > cur_val + 1e-8 and des_w > 1e-8:
                    buy_requests[s] = target_val - cur_val

            total_buy_req = sum(buy_requests.values())
            if total_buy_req > 0 and port_val_exec > 0:
                invested_val = sum(
                    shares[s] * exec_px[s]
                    for s in symbols
                    if shares[s] > 0 and np.isfinite(exec_px[s])
                )
                max_gross_val = port_val_exec * max(float(config.max_gross_leverage), 0.0)
                available = max(0.0, max_gross_val - invested_val)
                max_buy_notional = available / (1.0 + fee_rate)
                scale = min(1.0, max_buy_notional / total_buy_req)
                for s, req_val in buy_requests.items():
                    buy_val = req_val * scale
                    if buy_val <= 1e-6:
                        continue
                    px = exec_px[s]
                    buy_shares = buy_val / px
                    cost = buy_val * fee_rate
                    cash -= buy_val + cost
                    prev_shares = shares[s]
                    prev_w = (prev_shares * px) / port_val_exec
                    new_shares = prev_shares + buy_shares

                    if prev_shares <= 1e-10:
                        avg_entry_price[s] = px
                        entry_date[s] = dt
                    else:
                        avg_entry_price[s] = (
                            (prev_shares * avg_entry_price[s]) + (buy_shares * px)
                        ) / new_shares

                    shares[s] = new_shares
                    new_w = (new_shares * px) / port_val_exec
                    day_traded_notional += buy_val

                    if record_trades:
                        reason = str(reasons_shifted.at[dt, s]) if reasons_shifted is not None else ""
                        trades.append(
                            TradeRecord(
                                date=dt,
                                symbol=s,
                                side="BUY",
                                price=px,
                                shares=buy_shares,
                                value=buy_val,
                                cost=cost,
                                prev_weight=prev_w,
                                new_weight=new_w,
                                reason=reason,
                            )
                        )

        if config.rebalance_on_signal_change_only:
            for s in symbols:
                if sym_changed[s]:
                    last_exec_target[s] = float(desired_row[s])

        # Update last known closes & mark-to-market EOD NAV
        for s in symbols:
            if tradable[s]:
                last_close[s] = today_close[s]

        eod_val = cash + sum(
            shares[s] * today_close[s]
            for s in symbols
            if shares[s] > 0 and np.isfinite(today_close[s])
        )

        # Simplified margin call: if EOD equity / gross exposure falls below the
        # maintenance ratio, force-deleverage at that day's close.
        if (
            config.maintenance_margin > 0.0
            and eod_val > 0.0
            and config.max_gross_leverage > 0.0
        ):
            gross_val = sum(
                shares[s] * today_close[s]
                for s in symbols
                if shares[s] > 0 and np.isfinite(today_close[s])
            )
            if gross_val > 0.0 and (eod_val / gross_val) < config.maintenance_margin:
                target_gross = eod_val / config.maintenance_margin
                if target_gross < gross_val - 1e-8:
                    sell_fraction = 1.0 - (target_gross / gross_val)
                    for s in symbols:
                        if shares[s] <= 1e-12:
                            continue
                        px = today_close[s]
                        if not np.isfinite(px) or px <= 0.0:
                            continue
                        prev_shares = shares[s]
                        sell_shares = prev_shares * sell_fraction
                        sell_val = sell_shares * px
                        cost = sell_val * fee_rate
                        prev_w = (prev_shares * px) / eod_val if eod_val > 0 else 0.0
                        cash += sell_val - cost
                        shares[s] = max(0.0, prev_shares - sell_shares)
                        day_traded_notional += sell_val
                        if shares[s] <= 1e-10:
                            shares[s] = 0.0
                            avg_entry_price[s] = 0.0
                            entry_date[s] = None
                        if record_trades and sell_val > 1e-6:
                            trades.append(
                                TradeRecord(
                                    date=dt,
                                    symbol=s,
                                    side="SELL",
                                    price=px,
                                    shares=sell_shares,
                                    value=sell_val,
                                    cost=cost,
                                    prev_weight=prev_w,
                                    new_weight=(shares[s] * px) / eod_val if eod_val > 0 else 0.0,
                                    reason="margin call: 保证金不足，强制降杠杆",
                                )
                            )
                    margin_call_count += 1
                    eod_val = cash + sum(
                        shares[s] * today_close[s]
                        for s in symbols
                        if shares[s] > 0 and np.isfinite(today_close[s])
                    )

        nav_vals[i] = eod_val
        turnover_vals[i] = (0.5 * day_traded_notional / port_val_exec) if port_val_exec > 0 else 0.0

        if eod_val > 0:
            for j, s in enumerate(symbols):
                if shares[s] > 0 and np.isfinite(today_close[s]):
                    eod_weights_arr[i, j] = (shares[s] * today_close[s]) / eod_val

    nav_series = pd.Series(nav_vals, index=dates, name="nav")
    weights_hist = pd.DataFrame(eod_weights_arr, index=dates, columns=symbols)
    turnover_series = pd.Series(turnover_vals, index=dates, name="turnover")
    return nav_series, weights_hist, turnover_series, trades, closed_trades, margin_call_count


def run_backtest(
    bars: pd.DataFrame | dict[str, pd.DataFrame],
    target_weights: pd.Series | pd.DataFrame,
    config: BacktestConfig | None = None,
    reasons: pd.Series | pd.DataFrame | None = None,
) -> BacktestResult:
    """Run daily backtest with strict t -> t+1 signal shift (no lookahead)."""
    cfg = config or BacktestConfig()
    if cfg.execution not in {"next_open", "next_close"}:
        raise ValueError(f"Unsupported execution mode: {cfg.execution}")
    if cfg.max_gross_leverage <= 0.0:
        raise ValueError("max_gross_leverage must be positive")
    if not (0.0 <= cfg.maintenance_margin < 1.0):
        raise ValueError("maintenance_margin must be in [0, 1)")

    bars_dict, weights_df, reasons_df = _normalize_inputs(
        bars, target_weights, reasons, max_leverage=cfg.max_gross_leverage
    )
    if weights_df.empty:
        raise ValueError("target_weights is empty")

    # Strict anti-lookahead: signals computed at close of day t act on day t+1
    shifted_weights = weights_df.shift(1).fillna(0.0)
    reasons_shifted = reasons_df.shift(1).fillna("") if reasons_df is not None else None

    net_fee_rate = (cfg.commission_bps + cfg.slippage_bps) / 10_000.0
    nav_net, weights_hist, turnover_daily, trades, closed_trades, margin_calls = _simulate_portfolio(
        bars_dict=bars_dict,
        shifted_weights=shifted_weights,
        reasons_shifted=reasons_shifted,
        config=cfg,
        fee_rate=net_fee_rate,
        record_trades=True,
    )

    nav_gross, _, _, _, _, _ = _simulate_portfolio(
        bars_dict=bars_dict,
        shifted_weights=shifted_weights,
        reasons_shifted=None,
        config=cfg,
        fee_rate=0.0,
        record_trades=False,
    )

    returns_net = nav_net.pct_change().fillna(0.0)
    returns_gross = nav_gross.pct_change().fillna(0.0)

    return BacktestResult(
        config=cfg,
        dates=weights_df.index,
        nav_net=nav_net,
        nav_gross=nav_gross,
        returns_net=returns_net,
        returns_gross=returns_gross,
        weights_history=weights_hist,
        turnover_daily=turnover_daily,
        trades=trades,
        closed_trades=closed_trades,
        margin_calls=margin_calls,
        bars=bars_dict,
    )
