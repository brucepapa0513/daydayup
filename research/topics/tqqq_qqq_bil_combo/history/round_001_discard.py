"""Round 1: Vol-Targeted Continuous Beta Mapped to TQQQ/QQQ/BIL 1x Simplex."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "波动率目标定仓 + 1x单纯形映射 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "用QQQ多周期已实现波动率目标定仓并映射到TQQQ/QQQ/BIL 1x单纯形，"
    "可在低波牛市提升有效Beta同时在波动放大早期自动降档控回撤。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.36,
    "slow_ma": 150,
    "fast_ma": 50,
    "max_beta": 2.6,
    "vol_window": 20,
    "pullback_cap": 0.80,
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
    vol_w = max(5, int(round(cfg["vol_window"])))
    fast_vol_w = max(5, int(round(vol_w * 0.5)))
    pullback_cap = float(np.clip(cfg["pullback_cap"], 0.0, 2.0))

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)

    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ma_fast = qqq_close.rolling(fast_w, min_periods=fast_w).mean()

    vol_med = qqq_ret.rolling(vol_w, min_periods=vol_w).std() * np.sqrt(252.0)
    vol_fast = qqq_ret.rolling(fast_vol_w, min_periods=fast_vol_w).std() * np.sqrt(252.0)
    vol_qqq = np.maximum(vol_med, vol_fast).clip(lower=0.08)

    raw_beta = (target_vol / vol_qqq).clip(lower=0.0, upper=max_beta)

    valid = ma_slow.notna() & ma_fast.notna() & vol_qqq.notna()
    bull_mask = valid & (qqq_close > ma_slow) & (qqq_close > ma_fast)
    pullback_mask = valid & (qqq_close > ma_slow) & (qqq_close <= ma_fast)

    beta = pd.Series(0.0, index=idx, dtype=np.float64)
    beta.loc[bull_mask] = raw_beta.loc[bull_mask]
    beta.loc[pullback_mask] = np.minimum(raw_beta.loc[pullback_mask] * 0.4, pullback_cap)

    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    hi_mask = beta >= 1.0
    lo_mask = beta < 1.0

    w_tqqq_hi = ((beta.loc[hi_mask] - 1.0) / 2.0).clip(0.0, 1.0)
    weights.loc[hi_mask, "US:TQQQ"] = w_tqqq_hi
    weights.loc[hi_mask, "US:QQQ"] = 1.0 - w_tqqq_hi
    weights.loc[hi_mask, "US:BIL"] = 0.0
    reasons.loc[hi_mask, "US:TQQQ"] = "VOL_BULL_TQQQ_QQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "VOL_BULL_TQQQ_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "VOL_PULLBACK_QQQ_BIL"
    reasons.loc[lo_mask, "US:BIL"] = "VOL_DEFENSE_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            f"MA{fast_w}": ma_fast,
            f"MA{slow_w}": ma_slow,
            "Vol_QQQ": vol_qqq,
            "Target_Beta": beta,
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
            "vol_window": vol_w,
            "pullback_cap": pullback_cap,
        },
    }
