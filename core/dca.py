"""Dollar-cost-averaging (DCA) accounting with external cash contributions.

The timing/rotation engine in :mod:`core.backtest` assumes a single initial
capital and rebalances target weights.  DCA plans add new cash on a schedule,
so they need their own accounting.  This module keeps that accounting explicit
and strict:

* ``buy_mask`` is indexed by **execution dates**.  The caller is responsible
  for turning a close-of-day signal into ``signal.shift(1)`` (i.e. buy at the
  next open), exactly like ``core.backtest.run_backtest``.
* Every buy uses the execution date's open price.
* Fees are charged on the contributed notional, so ``gross`` and ``net``
  differ only by buy-side commission + slippage.
* ROI is measured on **actual contributed capital**:
  ``final_market_value / cumulative_contributions - 1``.
* ``irr`` is the money-weighted annualized return (XIRR) of the dated
  contributions and final market value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


def xirr(
    cashflows: Sequence[float],
    dates: Sequence[pd.Timestamp],
    low: float = -0.9999,
    high: float = 100.0,
) -> float | None:
    """Annualized money-weighted return for dated cash flows.

    Negative cash flows are contributions, positive cash flows are terminal
    value.  Returns ``None`` when there is no sign change / no finite root.
    """
    if len(cashflows) != len(dates) or len(cashflows) == 0:
        return None
    flows = pd.DataFrame(
        {"cf": [float(x) for x in cashflows]},
        index=pd.to_datetime(list(dates)),
    )
    if not np.isfinite(flows["cf"].to_numpy()).all():
        return None
    flows = flows.groupby(level=0)["cf"].sum().sort_index()
    if (flows > 0).all() or (flows < 0).all():
        return None
    d0 = flows.index[0]
    years = (flows.index - d0).days.to_numpy(dtype=float) / 365.25
    values = flows.to_numpy(dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(values / np.power(1.0 + rate, years)))

    flo = npv(low)
    if not np.isfinite(flo):
        return None
    hi = float(high)
    fhi = npv(hi)
    # Very short holding periods can have annualized IRRs far above 100%.
    for _ in range(12):
        if np.isfinite(fhi) and flo * fhi <= 0:
            break
        hi *= 100.0
        fhi = npv(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        return None
    lo = low
    for _ in range(240):
        mid = 0.5 * (lo + hi)
        fm = npv(mid)
        if abs(fm) < 1e-10:
            return mid
        if flo * fm <= 0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return 0.5 * (lo + hi)


def max_drawdown(nav: pd.Series) -> float | None:
    """Maximum peak-to-trough drawdown of a positive market-value index."""
    clean = pd.Series(nav, dtype=float).dropna()
    if len(clean) < 2 or (clean <= 0).any():
        return None
    dd = clean / clean.cummax() - 1.0
    return float(dd.min())


@dataclass
class DcaConfig:
    contribution: float = 100.0
    commission_bps: float = 5.0
    slippage_bps: float = 5.0

    @property
    def fee_rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10_000.0


@dataclass
class DcaResult:
    symbol: str
    config: DcaConfig
    bars: pd.DataFrame
    dates: pd.DatetimeIndex
    buy_mask: pd.Series
    buy_dates: pd.DatetimeIndex
    value_net: pd.Series
    value_gross: pd.Series
    contributions: pd.Series
    shares_net: pd.Series
    shares_gross: pd.Series
    roi_net: pd.Series
    roi_gross: pd.Series
    total_contributions: float
    final_value_net: float
    final_value_gross: float
    total_return_net: float | None
    total_return_gross: float | None
    irr_net: float | None
    irr_gross: float | None
    avg_cost_net: float | None
    avg_cost_gross: float | None
    avg_holding_years: float | None

    @property
    def buy_count(self) -> int:
        return int(len(self.buy_dates))


def simulate_dca(
    bars: pd.DataFrame,
    buy_mask: pd.Series,
    config: DcaConfig | None = None,
    symbol: str = "US:QQQ",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> DcaResult:
    """Simulate a DCA account.

    ``buy_mask`` must be indexed by **execution dates** (buy at that day's
    open).  For a close-of-day signal, pass ``signal.shift(1)``.
    """
    if not isinstance(bars, pd.DataFrame) or bars.empty:
        raise ValueError("bars must be a non-empty DataFrame")
    cfg = config or DcaConfig()
    df = bars.sort_index()
    if start is not None:
        df = df.loc[pd.Timestamp(start):]
    if end is not None:
        df = df.loc[:pd.Timestamp(end)]
    if df.empty:
        raise ValueError("bars slice is empty")
    df = df[~df.index.duplicated(keep="last")]

    mask = pd.Series(buy_mask, copy=False).reindex(df.index).fillna(False).astype(bool)
    open_px = pd.to_numeric(df["open"], errors="coerce")
    close_px = pd.to_numeric(df["close"], errors="coerce")
    valid = open_px.notna() & close_px.notna() & (open_px > 0) & (close_px > 0)
    buy = mask & valid
    fee = float(cfg.fee_rate)

    gross_bought = (cfg.contribution / open_px).where(buy, 0.0)
    net_bought = (cfg.contribution / (1.0 + fee) / open_px).where(buy, 0.0)
    shares_gross = gross_bought.cumsum()
    shares_net = net_bought.cumsum()
    contributions = (buy.astype(float) * cfg.contribution).cumsum()

    close_clean = close_px.where(valid, np.nan).ffill().fillna(0.0)
    value_gross = shares_gross * close_clean
    value_net = shares_net * close_clean
    roi_gross = (value_gross / contributions.replace(0.0, np.nan)) - 1.0
    roi_net = (value_net / contributions.replace(0.0, np.nan)) - 1.0

    buy_dates = df.index[buy.to_numpy()]
    total_contrib = float(contributions.iloc[-1]) if len(contributions) else 0.0
    final_gross = float(value_gross.iloc[-1]) if len(value_gross) else 0.0
    final_net = float(value_net.iloc[-1]) if len(value_net) else 0.0
    terminal_dt = df.index[-1]

    irr_gross = irr_net = None
    if len(buy_dates) > 0:
        neg = [-float(cfg.contribution)] * len(buy_dates)
        irr_gross = xirr(neg + [final_gross], list(buy_dates) + [terminal_dt])
        irr_net = xirr(neg + [final_net], list(buy_dates) + [terminal_dt])

    total_return_gross = (final_gross / total_contrib - 1.0) if total_contrib > 0 else None
    total_return_net = (final_net / total_contrib - 1.0) if total_contrib > 0 else None
    avg_cost_gross = (total_contrib / float(shares_gross.iloc[-1])) if float(shares_gross.iloc[-1]) > 0 else None
    avg_cost_net = (total_contrib / float(shares_net.iloc[-1])) if float(shares_net.iloc[-1]) > 0 else None
    avg_hold = (
        float(np.mean([(terminal_dt - d).days / 365.25 for d in buy_dates]))
        if len(buy_dates) > 0
        else None
    )

    return DcaResult(
        symbol=symbol,
        config=cfg,
        bars=df,
        dates=pd.DatetimeIndex(df.index),
        buy_mask=buy.astype(bool),
        buy_dates=pd.DatetimeIndex(buy_dates),
        value_net=value_net.astype(float),
        value_gross=value_gross.astype(float),
        contributions=contributions.astype(float),
        shares_net=shares_net.astype(float),
        shares_gross=shares_gross.astype(float),
        roi_net=roi_net.astype(float),
        roi_gross=roi_gross.astype(float),
        total_contributions=total_contrib,
        final_value_net=final_net,
        final_value_gross=final_gross,
        total_return_net=total_return_net,
        total_return_gross=total_return_gross,
        irr_net=irr_net,
        irr_gross=irr_gross,
        avg_cost_net=avg_cost_net,
        avg_cost_gross=avg_cost_gross,
        avg_holding_years=avg_hold,
    )


def dca_metrics(result: DcaResult) -> dict[str, float | int | None]:
    """Compact metrics dictionary for reports and comparisons."""
    return {
        "buy_count": result.buy_count,
        "total_contributions": result.total_contributions,
        "final_value_net": result.final_value_net,
        "final_value_gross": result.final_value_gross,
        "total_return_net": result.total_return_net,
        "total_return_gross": result.total_return_gross,
        "irr_net": result.irr_net,
        "irr_gross": result.irr_gross,
        "avg_cost_net": result.avg_cost_net,
        "avg_cost_gross": result.avg_cost_gross,
        "avg_holding_years": result.avg_holding_years,
    }


def roi_multiple_curve(result: DcaResult, mode: str = "net") -> pd.Series:
    """Cumulative market value / cumulative contributions, anchored at 1.0.

    The first valid observation is set to 1.0 so the final point equals
    ``1 + total_return``.  Observations before the first buy are also 1.0,
    which lets two DCA plans with different first-buy dates share one axis.
    """
    if mode == "net":
        value, contributions = result.value_net, result.contributions
    elif mode == "gross":
        value, contributions = result.value_gross, result.contributions
    else:
        raise ValueError("mode must be 'net' or 'gross'")
    ratio = value / contributions.replace(0.0, np.nan)
    out = ratio.copy()
    first = out.first_valid_index()
    if first is not None:
        out.loc[:first] = 1.0
    else:
        out[:] = 1.0
    return out.astype(float)


def yearly_dca_returns(result: DcaResult) -> list[dict[str, float | int | None]]:
    """Calendar-year money-weighted returns for a DCA account.

    Each year is solved from beginning-of-year market value, intra-year
    contributions and end-of-year market value via XIRR.  This is the annual
    return on capital, not the percentage change of the ROI multiple.
    """
    r = result
    close = r.bars["close"].astype(float)
    ratio = roi_multiple_curve(r, "net")
    rows: list[dict[str, float | int | None]] = []

    for yr in sorted(set(r.dates.year)):
        yr_dates = r.dates[r.dates.year == yr]
        if len(yr_dates) == 0:
            continue
        start_dt, end_dt = yr_dates[0], yr_dates[-1]
        prev_dates = r.dates[r.dates < start_dt]
        prev_dt = prev_dates[-1] if len(prev_dates) else None

        v0_net = float(r.value_net.loc[prev_dt]) if prev_dt is not None else 0.0
        v0_gross = float(r.value_gross.loc[prev_dt]) if prev_dt is not None else 0.0
        v_end_net = float(r.value_net.loc[end_dt])
        v_end_gross = float(r.value_gross.loc[end_dt])
        c_prev = float(r.contributions.loc[prev_dt]) if prev_dt is not None else 0.0
        c_end = float(r.contributions.loc[end_dt])
        year_contrib = c_end - c_prev
        buy_dates = r.buy_dates[(r.buy_dates >= start_dt) & (r.buy_dates <= end_dt)]

        def annual(v0: float, v_end: float, use_prev: pd.Timestamp | None) -> float | None:
            cfs: list[float] = []
            ds: list[pd.Timestamp] = []
            if v0 > 1e-9 and use_prev is not None:
                cfs.append(-v0)
                ds.append(use_prev)
            for d in buy_dates:
                cfs.append(-float(r.config.contribution))
                ds.append(pd.Timestamp(d))
            cfs.append(v_end)
            ds.append(end_dt)
            if not ds:
                return None
            return xirr(cfs, ds)

        ret_net = annual(v0_net, v_end_net, prev_dt)
        ret_gross = annual(v0_gross, v_end_gross, prev_dt)

        base_close = float(close.loc[prev_dt]) if prev_dt is not None else float(close.loc[start_dt])
        bench = float(close.loc[end_dt] / base_close - 1.0) if base_close > 0 else None

        yr_ratio = ratio.loc[start_dt:end_dt].dropna()
        yr_dd = max_drawdown(yr_ratio)

        rows.append(
            {
                "year": int(yr),
                "net": ret_net,
                "gross": ret_gross,
                "benchmark": bench,
                "excess": (ret_net - bench) if (ret_net is not None and bench is not None) else None,
                "max_dd": yr_dd,
                "buy_count": int(len(buy_dates)),
                "contributions": float(year_contrib),
                "end_value_net": v_end_net,
                "end_value_gross": v_end_gross,
            }
        )
    return rows
