"""Candidate: default-long MA160 regime with post-bear fast re-entry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "默认多头 + MA160破位早离场 + 深熊后快回场 + 极端波动不杀跌"
STRATEGY_HYPOTHESIS = (
    "2020年3月式流动性冲击中，波动率极高时按年线止损会把仓位卖在底部；"
    "在20日年化波动率超过35%时暂停破位清仓，等波动回落或价格修复后再判断。"
    "只有在250日动量为负（经历深度熊市）时才允许3日快回场以捕捉2019/2024式底部V型修复；"
    "牛市高位（250日动量为正）仍用5日慢确认，避免2021年末假突破后套牢。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "ma_window": 160,
    "slope_window": 60,
    "exit_confirm": 8,
    "reentry_confirm": 5,
    "fast_reentry_confirm": 3,
    "momentum_window": 250,
    "panic_vol_window": 20,
    "panic_vol_limit": 0.35,
    "exit_buffer": 0.02,
    "reentry_buffer": 0.01,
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
    panic_vol_window = max(5, int(round(cfg["panic_vol_window"])))
    panic_vol_limit = float(cfg["panic_vol_limit"])

    ma = close.rolling(ma_w).mean()
    slope_ok = ma > ma.shift(slope_w)
    momentum = close.pct_change(momentum_window)
    realized_vol = close.pct_change().rolling(panic_vol_window).std() * np.sqrt(252.0)

    n = len(close)
    weights_arr = np.zeros(n, dtype=float)
    reasons = [""] * n
    state = 1
    exit_run = 0
    entry_run = 0

    for i in range(n):
        c = float(close.iat[i])
        m = float(ma.iat[i]) if np.isfinite(ma.iat[i]) else np.nan
        s_ok = bool(slope_ok.iat[i]) if np.isfinite(slope_ok.iat[i]) else False
        if not np.isfinite(m) or not np.isfinite(slope_ok.iat[i]):
            weights_arr[i] = float(state)
            if i == 0:
                reasons[i] = "数据预热期，维持初始满仓"
            continue

        vol_ok = bool(
            np.isfinite(realized_vol.iat[i])
            and realized_vol.iat[i] < panic_vol_limit
        )
        risk_off = (c < m * (1.0 - exit_buffer)) and s_ok and vol_ok
        risk_on = c > m * (1.0 + reentry_buffer)
        exit_run = exit_run + 1 if risk_off else 0
        entry_run = entry_run + 1 if risk_on else 0
        deep_bear = bool(
            np.isfinite(momentum.iat[i]) and momentum.iat[i] < 0.0
        )

        if state == 1 and exit_run >= exit_confirm:
            state = 0
            entry_run = 0
            reasons[i] = (
                f"连续{exit_confirm}日低于MA{ma_w}*(1-{exit_buffer:.2f})"
                f"且MA{ma_w}仍上行，清仓"
            )
        elif state == 0 and entry_run >= (
            fast_reentry_confirm if deep_bear else reentry_confirm
        ):
            need = fast_reentry_confirm if deep_bear else reentry_confirm
            state = 1
            exit_run = 0
            reasons[i] = (
                f"{momentum_window}日动量{'为负(深熊)' if deep_bear else '为正'}，"
                f"连续{need}日站回MA{ma_w}*(1+{reentry_buffer:.2f})，重新满仓"
            )
        weights_arr[i] = float(state)
        if i == 0:
            reasons[i] = "默认满仓（预热起点）"

    weights = pd.DataFrame({symbol: weights_arr}, index=close.index)
    reasons_df = pd.DataFrame({symbol: reasons}, index=close.index)
    indicators = {
        symbol: {
            f"MA{ma_w}": ma,
            f"MA{ma_w}_下轨": ma * (1.0 - exit_buffer),
            f"MA{ma_w}_上轨": ma * (1.0 + reentry_buffer),
            f"MOM{momentum_window}": momentum * 100.0,
            f"VOL{panic_vol_window}": realized_vol * 100.0,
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
            "panic_vol_window": panic_vol_window,
            "panic_vol_limit": panic_vol_limit,
        },
    }
