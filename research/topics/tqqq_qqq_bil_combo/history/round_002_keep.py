"""Round 2: Deadband-Filtered Vol-Targeted Beta Mapped to TQQQ/QQQ/BIL 1x Simplex."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "带滞回死区的波动率目标定仓 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "在波动率目标定仓基础上引入非对称 Beta 滞回死区（快速降仓、耐心加仓、跌破慢线即时清仓），"
    "大幅消除日频微调与均线震荡磨损，将年换手率压降至 600% 硬约束以内。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.36,
    "slow_ma": 150,
    "fast_ma": 50,
    "max_beta": 2.6,
    "up_band": 0.40,
    "down_band": 0.25,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    target_vol = float(np.clip(cfg["target_vol"], 0.05, 1.0))
    slow_w = max(20, int(round(cfg["slow_ma"])))
    fast_w = max(5, min(slow_w - 1, int(round(cfg["fast_ma"]))))
    max_beta = float(np.clip(cfg["max_beta"], 0.5, 3.0))
    up_band = float(np.clip(cfg["up_band"], 0.05, 1.5))
    down_band = float(np.clip(cfg["down_band"], 0.05, 1.5))

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)

    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ma_fast = qqq_close.rolling(fast_w, min_periods=fast_w).mean()

    vol_20 = qqq_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    vol_10 = qqq_ret.rolling(10, min_periods=10).std() * np.sqrt(252.0)
    vol_qqq = np.maximum(vol_20, vol_10).clip(lower=0.08)

    raw_beta = (target_vol / vol_qqq).clip(lower=0.0, upper=max_beta)

    valid = (ma_slow.notna() & ma_fast.notna() & vol_qqq.notna()).to_numpy()
    q_arr = qqq_close.to_numpy()
    ms_arr = ma_slow.to_numpy()
    mf_arr = ma_fast.to_numpy()
    rb_arr = raw_beta.to_numpy()

    n = len(idx)
    held_beta_arr = np.zeros(n, dtype=np.float64)
    held_beta = 0.0

    for i in range(n):
        if not valid[i]:
            held_beta = 0.0
            held_beta_arr[i] = 0.0
            continue

        if q_arr[i] > ms_arr[i] and q_arr[i] > mf_arr[i]:
            desired = float(rb_arr[i])
        elif q_arr[i] > ms_arr[i]:
            desired = float(min(rb_arr[i] * 0.4, 0.8))
        else:
            desired = 0.0

        if desired <= 1e-9:
            held_beta = 0.0
        elif held_beta <= 1e-9:
            held_beta = desired
        elif desired < held_beta - down_band:
            held_beta = desired
        elif desired > held_beta + up_band:
            held_beta = desired

        held_beta_arr[i] = held_beta

    beta = pd.Series(held_beta_arr, index=idx, dtype=np.float64)

    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    hi_mask = beta >= 1.0
    lo_mask = beta < 1.0

    w_tqqq_hi = ((beta.loc[hi_mask] - 1.0) / 2.0).clip(0.0, 1.0)
    weights.loc[hi_mask, "US:TQQQ"] = w_tqqq_hi
    weights.loc[hi_mask, "US:QQQ"] = 1.0 - w_tqqq_hi
    weights.loc[hi_mask, "US:BIL"] = 0.0
    reasons.loc[hi_mask, "US:TQQQ"] = "BAND_VOL_BULL_TQQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "BAND_VOL_BULL_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "BAND_VOL_PULLBACK_QQQ"
    reasons.loc[lo_mask, "US:BIL"] = "BAND_VOL_DEFENSE_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            f"MA{fast_w}": ma_fast,
            f"MA{slow_w}": ma_slow,
            "Vol_QQQ": vol_qqq,
            "Held_Beta": beta,
        }
    }

    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {
            "target_vol": target_vol,
            "slow_ma": slow_w,
            "fast_ma": fast_w,
            "max_beta": max_beta,
            "up_band": up_band,
            "down_band": down_band,
        },
    }
