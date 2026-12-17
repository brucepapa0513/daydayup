"""Prior-best pure CSI300 regime baseline (single asset, 1x, long-only).

This is the strongest pure-510300 timing structure found in the earlier
experiments: default long, leave after a confirmed break below MA160 while
MA160 is still rising, re-enter after a confirmed reclaim. It uses only the
traded instrument and past close prices, and is causal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "默认多头 + MA160破位早离场 + 趋势上行时3日快回场"
STRATEGY_HYPOTHESIS = (
    "纯沪深300长期上行漂移，默认持有并在年线级别趋势破坏时提前离场，"
    "可避开2018/2022主跌段且不过早止盈。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "ma_window": 160,
    "slope_window": 60,
    "exit_confirm": 8,
    "reentry_confirm": 5,
    "fast_reentry_confirm": 3,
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
    exit_buffer = float(cfg["exit_buffer"])
    reentry_buffer = float(cfg["reentry_buffer"])

    ma = close.rolling(ma_w).mean()
    slope_ok = ma > ma.shift(slope_w)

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

        risk_off = (c < m * (1.0 - exit_buffer)) and s_ok
        risk_on = c > m * (1.0 + reentry_buffer)
        exit_run = exit_run + 1 if risk_off else 0
        entry_run = entry_run + 1 if risk_on else 0

        if state == 1 and exit_run >= exit_confirm:
            state = 0
            entry_run = 0
            reasons[i] = (
                f"连续{exit_confirm}日低于MA{ma_w}*(1-{exit_buffer:.2f})"
                f"且MA{ma_w}仍上行，清仓"
            )
        elif state == 0 and entry_run >= (
            fast_reentry_confirm if s_ok else reentry_confirm
        ):
            state = 1
            exit_run = 0
            reasons[i] = (
                f"MA{ma_w}{'上行' if s_ok else '未上行'}，"
                f"连续{fast_reentry_confirm if s_ok else reentry_confirm}日"
                f"站回MA{ma_w}*(1+{reentry_buffer:.2f})，重新满仓"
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
        },
    }
