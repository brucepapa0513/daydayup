"""Round 9: Structural Shift — Slope-Gated Vol-Targeted Trend Machine + Cooldown Re-entry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "慢均线斜率门控 + EMA趋势离散风险预算 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "仅在慢均线(MA180)斜率为正且EMA10>EMA35时允许启用TQQQ，斜率走平/负斜率反弹期最高仅持1x QQQ，"
    "并对所有加仓与空仓再入场统一施加10日冷却期与1%入场缓冲，一举解决2015-2016/2022震荡回撤与超高换手瓶颈。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.38,
    "slow_ma": 180,
    "ema_mid": 35,
    "max_beta": 2.5,
    "rebal_days": 10,
    "entry_buf": 0.01,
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
    ema_mid_w = max(10, int(round(cfg["ema_mid"])))
    ema_fast_w = max(5, int(round(ema_mid_w * 0.30)))
    max_beta = float(np.clip(cfg["max_beta"], 0.5, 3.0))
    rebal_days = max(2, int(round(cfg["rebal_days"])))
    derisk_days = max(1, min(3, rebal_days // 3))
    entry_buf = float(np.clip(cfg["entry_buf"], 0.0, 0.05))

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)

    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ma_slope = ma_slow - ma_slow.shift(20)
    ema_mid = qqq_close.ewm(span=ema_mid_w, adjust=False).mean()
    ema_fast = qqq_close.ewm(span=ema_fast_w, adjust=False).mean()

    vol_20 = qqq_ret.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    vol_10 = qqq_ret.rolling(10, min_periods=10).std() * np.sqrt(252.0)
    vol_qqq = np.maximum(vol_20, vol_10).clip(lower=0.08)

    raw_beta = (target_vol / vol_qqq).clip(lower=0.0, upper=max_beta)

    valid = (ma_slow.notna() & ma_slope.notna() & vol_qqq.notna()).to_numpy()
    q_arr = qqq_close.to_numpy()
    ms_arr = ma_slow.to_numpy()
    slope_arr = ma_slope.to_numpy()
    em_arr = ema_mid.to_numpy()
    ef_arr = ema_fast.to_numpy()
    rb_arr = raw_beta.to_numpy()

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

        # Asymmetric slow-MA regime gate
        if not in_bull:
            if q_arr[i] > ms_arr[i] * (1.0 + entry_buf):
                in_bull = True
        else:
            if q_arr[i] < ms_arr[i]:
                in_bull = False

        if not in_bull:
            desired = 0.0
        elif slope_arr[i] > 0.0 and ef_arr[i] > em_arr[i]:
            # Confirmed rising structural trend + fast EMA > mid EMA: unlock TQQQ+QQQ vol-targeted tiers
            desired = _quantize_beta(float(rb_arr[i]), max_beta)
        elif ef_arr[i] > em_arr[i]:
            # Flat/negative slow-MA slope recovery: cap at 1.0x QQQ (block choppy TQQQ whipsaws)
            desired = _quantize_beta(float(min(rb_arr[i], 1.0)), max_beta)
        else:
            # Pullback above slow MA
            desired = _quantize_beta(float(min(rb_arr[i] * 0.5, 0.5)), max_beta)

        days_since = i - last_rebal_idx

        if desired <= 1e-9:
            if held_beta > 1e-9:
                held_beta = 0.0
                last_rebal_idx = i
        elif held_beta <= 1e-9:
            if days_since >= rebal_days:
                held_beta = desired
                last_rebal_idx = i
        elif desired < held_beta - 0.49 and days_since >= derisk_days:
            held_beta = desired
            last_rebal_idx = i
        elif desired > held_beta + 0.49 and days_since >= rebal_days:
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
    reasons.loc[hi_mask, "US:TQQQ"] = "SLOPE_BULL_TQQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "SLOPE_BULL_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "SLOPE_CORE_QQQ"
    reasons.loc[lo_mask, "US:BIL"] = "SLOPE_DEFENSE_BIL"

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
            "max_beta": max_beta,
            "rebal_days": rebal_days,
            "entry_buf": entry_buf,
        },
    }
