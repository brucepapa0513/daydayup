"""Round 5: Quantized 0.5-Step Beta Tiers + 5-Day Rebalance Cadence (Instant Bear Exit)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "离散风险预算档位 + 周期调仓节律 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "将连续目标Beta离散化为0.5步长风险档位（0/0.5/1.0/1.5/2.0/2.5）并采用5日周期调仓节律"
    "（跌破慢均线仍当日即时清仓至BIL），可彻底消除连续波动率微调造成的无效换手，将年换手率压降至600%以内。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.36,
    "slow_ma": 150,
    "fast_ma": 50,
    "max_beta": 2.5,
    "rebal_days": 5,
    "pullback_cap": 1.0,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def _quantize_beta(val: float, max_beta: float) -> float:
    if val <= 0.25:
        return 0.0
    q = round(val * 2.0) / 2.0
    return float(min(max(q, 0.5), max_beta))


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
    rebal_days = max(1, int(round(cfg["rebal_days"])))
    pullback_cap = float(np.clip(cfg["pullback_cap"], 0.0, 1.5))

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
    last_rebal_idx = -999

    for i in range(n):
        if not valid[i]:
            held_beta = 0.0
            held_beta_arr[i] = 0.0
            continue

        if q_arr[i] > ms_arr[i] and q_arr[i] > mf_arr[i]:
            desired = _quantize_beta(float(rb_arr[i]), max_beta)
        elif q_arr[i] > ms_arr[i]:
            desired = _quantize_beta(float(min(rb_arr[i] * 0.5, pullback_cap)), max_beta)
        else:
            desired = 0.0

        # Instant exit when breaking slow MA; otherwise update on cadence
        if desired <= 1e-9:
            if held_beta > 1e-9:
                held_beta = 0.0
                last_rebal_idx = i
        elif (i - last_rebal_idx) >= rebal_days or held_beta <= 1e-9:
            if abs(desired - held_beta) >= 0.49:
                held_beta = desired
                last_rebal_idx = i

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
    reasons.loc[hi_mask, "US:TQQQ"] = "TIER_BULL_TQQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "TIER_BULL_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "TIER_PULLBACK_QQQ"
    reasons.loc[lo_mask, "US:BIL"] = "TIER_DEFENSE_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            f"MA{fast_w}": ma_fast,
            f"MA{slow_w}": ma_slow,
            "Vol_QQQ": vol_qqq,
            "Tier_Beta": beta,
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
            "rebal_days": rebal_days,
            "pullback_cap": pullback_cap,
        },
    }
