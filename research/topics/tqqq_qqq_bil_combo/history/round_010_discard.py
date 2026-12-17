"""Round 10: High-Sharpe Low-Turnover Vol-Targeted Trend + Tail Guard + Cooldown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "低换手波动率目标趋势 + 尾部刹车状态机 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "结合平滑EMA15/50趋势确认、高波动(>24%)禁开TQQQ护栏、20日峰值回撤尾部刹车（crash_dd=5%）"
    "以及空仓再入场/加仓统一10日冷却期，在压低年换手至600%以内的同时将IS与Val最大回撤控在20%以内。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.38,
    "slow_ma": 160,
    "ema_mid": 50,
    "crash_dd": 0.05,
    "min_hold": 10,
    "max_beta": 2.5,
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
    slow_w = max(40, int(round(cfg["slow_ma"])))
    ema_mid_w = max(12, int(round(cfg["ema_mid"])))
    ema_fast_w = max(5, int(round(ema_mid_w * 0.30)))
    crash_dd = float(np.clip(cfg["crash_dd"], 0.02, 0.15))
    min_hold = max(2, int(round(cfg["min_hold"])))
    max_beta = float(np.clip(cfg["max_beta"], 0.5, 3.0))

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
    qqq_dd20 = qqq_close / qqq_close.rolling(20, min_periods=10).max() - 1.0

    vol_20 = qqq_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    vol_10 = qqq_ret.rolling(10, min_periods=10).std() * np.sqrt(252.0)
    vol_qqq = np.maximum(vol_20, vol_10).clip(lower=0.08)

    raw_beta = (target_vol / vol_qqq).clip(lower=0.0, upper=max_beta)

    valid = (ma_slow.notna() & vol_qqq.notna() & qqq_dd20.notna()).to_numpy()
    q_arr = qqq_close.to_numpy()
    ms_arr = ma_slow.to_numpy()
    em_arr = ema_mid.to_numpy()
    ef_arr = ema_fast.to_numpy()
    vol_arr = vol_qqq.to_numpy()
    rb_arr = raw_beta.to_numpy()
    dd20_arr = qqq_dd20.to_numpy()

    n = len(idx)
    held_beta_arr = np.zeros(n, dtype=np.float64)
    held_beta = 0.0
    in_bull = False
    last_rebal_idx = -999

    for i in range(n):
        if not valid[i]:
            held_beta = 0.0
            in_bull = False
            held_beta_arr[i] = 0.0
            continue

        # Hysteresis on slow MA to avoid single-tick flips
        if not in_bull:
            if q_arr[i] > ms_arr[i] * 1.008:
                in_bull = True
        else:
            if q_arr[i] < ms_arr[i] * 0.992:
                in_bull = False

        if not in_bull:
            desired = 0.0
        elif ef_arr[i] > em_arr[i]:
            if vol_arr[i] > 0.24:
                desired = min(_quantize_beta(float(rb_arr[i]), max_beta), 1.0)
            else:
                desired = _quantize_beta(float(rb_arr[i]), max_beta)
        else:
            desired = 0.5

        # Fast tail guard
        tail_hit = False
        if dd20_arr[i] < -1.5 * crash_dd:
            desired = 0.0
            tail_hit = True
        elif dd20_arr[i] < -crash_dd:
            desired = min(desired, 0.5)
            tail_hit = True

        days_since = i - last_rebal_idx

        if desired <= 1e-9:
            if held_beta > 1e-9:
                held_beta = 0.0
                last_rebal_idx = i
        elif tail_hit and desired < held_beta - 0.49:
            held_beta = desired
            last_rebal_idx = i
        elif held_beta <= 1e-9:
            if days_since >= min_hold:
                held_beta = desired
                last_rebal_idx = i
        elif desired < held_beta - 0.49 and days_since >= max(3, min_hold // 2):
            held_beta = desired
            last_rebal_idx = i
        elif desired > held_beta + 0.49 and days_since >= min_hold:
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
    reasons.loc[hi_mask, "US:TQQQ"] = "TAIL_EMA_TQQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "TAIL_EMA_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "TAIL_EMA_CORE_QQQ"
    reasons.loc[lo_mask, "US:BIL"] = "TAIL_EMA_DEFENSE_BIL"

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
            "QQQ_DD20": qqq_dd20,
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
            "ema_mid": ema_mid_w,
            "crash_dd": crash_dd,
            "min_hold": min_hold,
            "max_beta": max_beta,
        },
    }
