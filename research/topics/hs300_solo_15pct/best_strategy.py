"""Candidate: default-long MA160 regime + panic-vol veto + long-flat fast re-entry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "默认多头 + MA160破位早离场 + 恐慌否决 + 长期空仓后1日快回场"
STRATEGY_HYPOTHESIS = (
    "深度熊市后（连续空仓>=150交易日）第一次收复MA160即回场，可减少2019/2024式底部"
    "V型修复的等待成本；而普通回调（空仓时间短，如2021年末）仍用5日慢确认以避免假突破。"
    "同时20日波动率>35%时暂停破位清仓，避免2020年3月式恐慌底被卖飞。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "ma_window": 160,
    "slope_window": 60,
    "exit_confirm": 8,
    "reentry_confirm": 5,
    "fast_reentry_confirm": 1,
    "min_flat_days": 150,
    "exit_buffer": 0.02,
    "reentry_buffer": 0.01,
    "panic_vol_window": 20,
    "panic_vol_limit": 0.35,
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
    min_flat_days = max(1, int(round(cfg["min_flat_days"])))
    exit_buffer = float(cfg["exit_buffer"])
    reentry_buffer = float(cfg["reentry_buffer"])
    panic_vol_window = max(5, int(round(cfg["panic_vol_window"])))
    panic_vol_limit = float(cfg["panic_vol_limit"])

    ma = close.rolling(ma_w).mean()
    slope_ok = ma > ma.shift(slope_w)
    realized_vol = close.pct_change().rolling(panic_vol_window).std() * np.sqrt(252.0)

    n = len(close)
    weights_arr = np.zeros(n, dtype=float)
    reasons = [""] * n
    state = 1
    exit_run = 0
    entry_run = 0
    flat_days = 0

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

        if state == 1 and exit_run >= exit_confirm:
            state = 0
            entry_run = 0
            flat_days = 0
            reasons[i] = (
                f"连续{exit_confirm}日低于MA{ma_w}*(1-{exit_buffer:.2f})"
                f"且MA{ma_w}仍上行、波动未达恐慌阈值，清仓"
            )
        elif state == 0:
            need = (
                fast_reentry_confirm
                if flat_days >= min_flat_days
                else reentry_confirm
            )
            if entry_run >= need:
                state = 1
                exit_run = 0
                reasons[i] = (
                    f"已空仓{flat_days}日，连续{need}日站回"
                    f"MA{ma_w}*(1+{reentry_buffer:.2f})，重新满仓"
                )
        weights_arr[i] = float(state)
        if state == 0:
            flat_days += 1
        if i == 0:
            reasons[i] = "默认满仓（预热起点）"

    weights = pd.DataFrame({symbol: weights_arr}, index=close.index)
    reasons_df = pd.DataFrame({symbol: reasons}, index=close.index)
    indicators = {
        symbol: {
            f"MA{ma_w}": ma,
            f"MA{ma_w}_下轨": ma * (1.0 - exit_buffer),
            f"MA{ma_w}_上轨": ma * (1.0 + reentry_buffer),
            f"VOL{panic_vol_window}": realized_vol * 100.0,
            f"VOL{panic_vol_window}_阈值": pd.Series(
                panic_vol_limit * 100.0, index=close.index
            ),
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
            "min_flat_days": min_flat_days,
            "panic_vol_window": panic_vol_window,
            "panic_vol_limit": panic_vol_limit,
        },
    }
