"""Round 7: Paradigm Shift — Smooth EMA-Cross + Vol-Gated 3-Tier State Machine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "平滑EMA交叉 + 波动率门控三档状态机 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "以慢均线划分牛熊、快慢EMA交叉搭配波动率门控构建三档离散状态机（BIL防守/QQQ核心/TQQQ+QQQ进攻），"
    "降档即时触发而升档受冷却期约束，同时消除连续调仓换手与均线震荡回撤。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "slow_ma": 180,
    "ema_mid": 40,
    "tqqq_vol_cap": 0.24,
    "tqqq_weight": 0.85,
    "panic_vol": 0.30,
    "min_hold": 5,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    slow_w = max(40, int(round(cfg["slow_ma"])))
    ema_mid_w = max(10, int(round(cfg["ema_mid"])))
    ema_fast_w = max(5, int(round(ema_mid_w * 0.30)))
    tqqq_vol_cap = float(np.clip(cfg["tqqq_vol_cap"], 0.10, 0.60))
    tqqq_w = float(np.clip(cfg["tqqq_weight"], 0.0, 1.0))
    panic_vol = float(np.clip(cfg["panic_vol"], tqqq_vol_cap, 0.80))
    min_hold = max(1, int(round(cfg["min_hold"])))

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)

    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ema_mid = qqq_close.ewm(span=ema_mid_w, adjust=False).mean()
    ema_fast = qqq_close.ewm(span=ema_fast_w, adjust=False).mean()

    vol_20 = qqq_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    vol_10 = qqq_ret.rolling(10, min_periods=10).std() * np.sqrt(252.0)
    vol_qqq = np.maximum(vol_20, vol_10)

    valid = (ma_slow.notna() & vol_qqq.notna()).to_numpy()
    q_arr = qqq_close.to_numpy()
    ms_arr = ma_slow.to_numpy()
    em_arr = ema_mid.to_numpy()
    ef_arr = ema_fast.to_numpy()
    vol_arr = vol_qqq.to_numpy()

    n = len(idx)
    state_arr = np.zeros(n, dtype=np.int32)
    held_state = 0
    last_change_idx = -999

    for i in range(n):
        if not valid[i]:
            held_state = 0
            state_arr[i] = 0
            continue

        if q_arr[i] < ms_arr[i] or (vol_arr[i] > panic_vol and ef_arr[i] < em_arr[i]):
            desired = 0
        elif ef_arr[i] > em_arr[i] and vol_arr[i] <= tqqq_vol_cap:
            desired = 2
        else:
            desired = 1

        if desired < held_state:
            held_state = desired
            last_change_idx = i
        elif desired > held_state and (i - last_change_idx) >= min_hold:
            held_state = desired
            last_change_idx = i

        state_arr[i] = held_state

    state_s = pd.Series(state_arr, index=idx)
    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    m0 = state_s == 0
    m1 = state_s == 1
    m2 = state_s == 2

    weights.loc[m0, "US:BIL"] = 1.0
    reasons.loc[m0, "US:BIL"] = "STATE0_BEAR_BIL"

    weights.loc[m1, "US:QQQ"] = 1.0
    reasons.loc[m1, "US:QQQ"] = "STATE1_CORE_QQQ"

    weights.loc[m2, "US:TQQQ"] = tqqq_w
    weights.loc[m2, "US:QQQ"] = 1.0 - tqqq_w
    reasons.loc[m2, "US:TQQQ"] = "STATE2_OFFENSE_TQQQ"
    reasons.loc[m2, "US:QQQ"] = "STATE2_OFFENSE_QQQ"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            f"EMA{ema_fast_w}": ema_fast,
            f"EMA{ema_mid_w}": ema_mid,
            f"MA{slow_w}": ma_slow,
            "Vol_QQQ": vol_qqq,
            "Regime_State": state_s.astype(float),
        }
    }

    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {
            "slow_ma": slow_w,
            "ema_mid": ema_mid_w,
            "tqqq_vol_cap": tqqq_vol_cap,
            "tqqq_weight": tqqq_w,
            "panic_vol": panic_vol,
            "min_hold": min_hold,
        },
    }
