"""Round 4: Add Causal Rolling-126d Internal Portfolio Drawdown Brake."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "波动率目标定仓 + 因果组合回撤刹车 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "在Round 2波动率目标定仓基础上增加严格因果的组合126日滚动回撤刹车（dd_stop），"
    "在连续震荡或急跌早期主动压低Beta上限，避免小回撤演变为超过20%的深度回撤。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "target_vol": 0.36,
    "slow_ma": 150,
    "fast_ma": 50,
    "dd_stop": 0.14,
    "max_beta": 2.6,
    "up_band": 0.40,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def _beta_to_weights(b: float) -> tuple[float, float, float]:
    if b >= 1.0:
        wt = float(np.clip((b - 1.0) / 2.0, 0.0, 1.0))
        return wt, 1.0 - wt, 0.0
    wq = float(np.clip(b, 0.0, 1.0))
    return 0.0, wq, 1.0 - wq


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
    dd_stop = float(np.clip(cfg["dd_stop"], 0.05, 0.35))
    dd_start = dd_stop * 0.45
    max_beta = float(np.clip(cfg["max_beta"], 0.5, 3.0))
    up_band = float(np.clip(cfg["up_band"], 0.05, 1.5))
    down_band = up_band * 0.625

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)
    tqqq_ret = close_df["US:TQQQ"].pct_change().fillna(0.0).to_numpy()
    qqq_ret_arr = qqq_ret.to_numpy()
    bil_ret = close_df["US:BIL"].pct_change().fillna(0.0).to_numpy()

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
    nav_arr = np.ones(n, dtype=np.float64)
    dd_arr = np.zeros(n, dtype=np.float64)

    held_beta = 0.0
    prev_w = (0.0, 0.0, 1.0)
    nav = 1.0

    for i in range(n):
        if i > 0:
            day_ret = prev_w[0] * tqqq_ret[i] + prev_w[1] * qqq_ret_arr[i] + prev_w[2] * bil_ret[i]
            nav *= max(1.0 + day_ret, 0.01)
        nav_arr[i] = nav

        lookback_start = max(0, i - 125)
        peak_126 = float(np.max(nav_arr[lookback_start : i + 1]))
        dd_126 = nav / peak_126 - 1.0
        dd_arr[i] = dd_126

        if not valid[i]:
            held_beta = 0.0
            held_beta_arr[i] = 0.0
            prev_w = (0.0, 0.0, 1.0)
            continue

        if q_arr[i] > ms_arr[i] and q_arr[i] > mf_arr[i]:
            desired = float(rb_arr[i])
        elif q_arr[i] > ms_arr[i]:
            desired = float(min(rb_arr[i] * 0.4, 0.8))
        else:
            desired = 0.0

        # Causal internal drawdown brake
        if dd_126 < -dd_start:
            dd_scale = float(np.clip((dd_stop + dd_126) / max(dd_stop - dd_start, 1e-6), 0.0, 1.0))
            # Allow minimal QQQ recovery exposure if trend is bullish
            if q_arr[i] > ms_arr[i] and q_arr[i] > mf_arr[i]:
                dd_scale = max(dd_scale, 0.20)
            desired = min(desired, max_beta * dd_scale)

        if desired <= 1e-9:
            held_beta = 0.0
        elif held_beta <= 1e-9:
            held_beta = desired
        elif desired < held_beta - down_band:
            held_beta = desired
        elif desired > held_beta + up_band:
            held_beta = desired

        held_beta_arr[i] = held_beta
        prev_w = _beta_to_weights(held_beta)

    beta = pd.Series(held_beta_arr, index=idx, dtype=np.float64)

    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    hi_mask = beta >= 1.0
    lo_mask = beta < 1.0

    w_tqqq_hi = ((beta.loc[hi_mask] - 1.0) / 2.0).clip(0.0, 1.0)
    weights.loc[hi_mask, "US:TQQQ"] = w_tqqq_hi
    weights.loc[hi_mask, "US:QQQ"] = 1.0 - w_tqqq_hi
    weights.loc[hi_mask, "US:BIL"] = 0.0
    reasons.loc[hi_mask, "US:TQQQ"] = "DDBRAKE_BULL_TQQQ"
    reasons.loc[hi_mask, "US:QQQ"] = "DDBRAKE_BULL_QQQ"

    w_qqq_lo = beta.loc[lo_mask].clip(0.0, 1.0)
    weights.loc[lo_mask, "US:TQQQ"] = 0.0
    weights.loc[lo_mask, "US:QQQ"] = w_qqq_lo
    weights.loc[lo_mask, "US:BIL"] = 1.0 - w_qqq_lo
    reasons.loc[lo_mask & (w_qqq_lo > 0.0), "US:QQQ"] = "DDBRAKE_PULLBACK_QQQ"
    reasons.loc[lo_mask, "US:BIL"] = "DDBRAKE_DEFENSE_BIL"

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
            "Internal_DD126": pd.Series(dd_arr, index=idx),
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
            "dd_stop": dd_stop,
            "max_beta": max_beta,
            "up_band": up_band,
        },
    }
