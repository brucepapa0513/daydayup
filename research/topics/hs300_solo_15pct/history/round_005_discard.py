"""Candidate: default-long slow regime + right-side tactical rebound entries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "默认多头 + MA160破位早离场 + 空仓期MA20右侧反弹试探"
STRATEGY_HYPOTHESIS = (
    "慢速年线离场保留了熊市保护，但会错过2019/2020/2024式底部V型修复；"
    "在空仓期允许以MA20右侧确认做战术性回场，并用MA20紧止损控制假反弹，"
    "待重新站上MA160后升级为默认多头。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "ma_window": 160,
    "slope_window": 60,
    "exit_confirm": 8,
    "reentry_confirm": 5,
    "fast_reentry_confirm": 3,
    "momentum_window": 250,
    "exit_buffer": 0.02,
    "reentry_buffer": 0.01,
    "tactical_ma_window": 20,
    "tactical_confirm": 2,
    "tactical_stop_confirm": 2,
    "tactical_entry_buffer": 0.005,
    "tactical_stop_buffer": 0.02,
}


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    symbol = next(iter(bars))
    close = bars[symbol]["close"].astype(float)
    ma_w = max(5, int(round(cfg["ma_window"])))
    slope_w = max(5, int(round(cfg["slope_window"])))
    exit_confirm = max(1, int(round(cfg["exit_confirm"])))
    reentry_confirm = max(1, int(round(cfg["reentry_confirm"])))
    fast_reentry_confirm = max(1, int(round(cfg["fast_reentry_confirm"])))
    momentum_window = max(5, int(round(cfg["momentum_window"])))
    exit_buffer = float(cfg["exit_buffer"])
    reentry_buffer = float(cfg["reentry_buffer"])
    tact_w = max(5, int(round(cfg["tactical_ma_window"])))
    tact_confirm = max(1, int(round(cfg["tactical_confirm"])))
    tact_stop_confirm = max(1, int(round(cfg["tactical_stop_confirm"])))
    tact_entry_buf = float(cfg["tactical_entry_buffer"])
    tact_stop_buf = float(cfg["tactical_stop_buffer"])

    ma = close.rolling(ma_w).mean()
    slope_ok = ma > ma.shift(slope_w)
    momentum = close.pct_change(momentum_window)
    tact_ma = close.rolling(tact_w).mean()
    tact_ma_up = tact_ma > tact_ma.shift(5)

    n = len(close)
    weights_arr = np.zeros(n, dtype=float)
    reasons = [""] * n
    mode = "LONG"  # LONG = slow default regime; TACTICAL = MA20 rebound; FLAT
    exit_run = 0
    entry_run = 0
    tact_entry_run = 0
    tact_exit_run = 0

    for i in range(n):
        c = float(close.iat[i])
        m = float(ma.iat[i]) if np.isfinite(ma.iat[i]) else np.nan
        tm = float(tact_ma.iat[i]) if np.isfinite(tact_ma.iat[i]) else np.nan
        s_ok = bool(slope_ok.iat[i]) if np.isfinite(slope_ok.iat[i]) else False
        if not np.isfinite(m) or not np.isfinite(tm) or not np.isfinite(slope_ok.iat[i]):
            weights_arr[i] = 1.0 if mode == "LONG" else 0.0
            continue

        risk_off = (c < m * (1.0 - exit_buffer)) and s_ok
        risk_on = c > m * (1.0 + reentry_buffer)
        exit_run = exit_run + 1 if risk_off else 0
        entry_run = entry_run + 1 if risk_on else 0
        deep_bear = bool(np.isfinite(momentum.iat[i]) and momentum.iat[i] < 0.0)
        tact_entry = c > tm * (1.0 + tact_entry_buf)
        tact_exit = c < tm * (1.0 - tact_stop_buf)
        tact_entry_run = tact_entry_run + 1 if tact_entry else 0
        tact_exit_run = tact_exit_run + 1 if tact_exit else 0
        ma20_up = bool(np.isfinite(tact_ma_up.iat[i]) and tact_ma_up.iat[i])

        if mode == "LONG":
            if exit_run >= exit_confirm:
                mode = "FLAT"
                entry_run = 0
                tact_entry_run = 0
                reasons[i] = (
                    f"连续{exit_confirm}日低于MA{ma_w}*(1-{exit_buffer:.2f})"
                    f"且MA{ma_w}仍上行，清仓"
                )
        elif mode == "TACTICAL":
            if risk_on and entry_run >= 1:
                mode = "LONG"
                exit_run = 0
                tact_entry_run = 0
                tact_exit_run = 0
                reasons[i] = f"重新站上MA{ma_w}*(1+{reentry_buffer:.2f})，升级为默认多头"
            elif tact_exit_run >= tact_stop_confirm:
                mode = "FLAT"
                tact_entry_run = 0
                tact_exit_run = 0
                reasons[i] = f"战术仓连续{tact_stop_confirm}日跌破MA{tact_w}*(1-{tact_stop_buf:.2f})，止损"
        else:  # FLAT
            if entry_run >= (fast_reentry_confirm if deep_bear else reentry_confirm):
                mode = "LONG"
                exit_run = 0
                tact_entry_run = 0
                reasons[i] = (
                    f"连续{fast_reentry_confirm if deep_bear else reentry_confirm}日"
                    f"站回MA{ma_w}*(1+{reentry_buffer:.2f})，重新满仓"
                )
            elif tact_entry_run >= tact_confirm and ma20_up:
                mode = "TACTICAL"
                tact_exit_run = 0
                reasons[i] = (
                    f"空仓期连续{tact_confirm}日站上MA{tact_w}*(1+{tact_entry_buf:.2f})"
                    f"且MA{tact_w}上行，右侧反弹试探仓"
                )

        weights_arr[i] = 1.0 if mode in ("LONG", "TACTICAL") else 0.0
        if i == 0:
            reasons[i] = "预热起点默认满仓"

    weights = pd.DataFrame({symbol: weights_arr}, index=close.index)
    reasons_df = pd.DataFrame({symbol: reasons}, index=close.index)
    indicators = {
        symbol: {
            f"MA{ma_w}": ma,
            f"MA{ma_w}_下轨": ma * (1.0 - exit_buffer),
            f"MA{ma_w}_上轨": ma * (1.0 + reentry_buffer),
            f"MA{tact_w}": tact_ma,
            f"MOM{momentum_window}": momentum * 100.0,
        }
    }
    return {
        "weights": weights,
        "reasons": reasons_df,
        "indicators": indicators,
        "params": {
            "ma_window": ma_w,
            "slope_window": slope_w,
            "exit_confirm": exit_confirm,
            "reentry_confirm": reentry_confirm,
            "fast_reentry_confirm": fast_reentry_confirm,
            "momentum_window": momentum_window,
            "tactical_ma_window": tact_w,
        },
    }
