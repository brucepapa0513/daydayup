"""Round 11: Paradigm Shift — QQQ 20-Day Realized Volatility Hysteresis Regime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "QQQ 20日波动率滞回状态机 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "范式切换为QQQ 20日已实现波动率滞回状态机：低波稳态配置35%TQQQ+15%QQQ+50%BIL，"
    "高波期全仓BIL避险，消除慢均线滞后与高频横跳，同时满足IS/Val最大回撤≤20%与年换手≤600%。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "vol_window": 20,
    "vol_out": 0.225,
    "tqqq_weight": 0.35,
    "qqq_weight": 0.15,
    "vol_band": 0.02,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    vol_w = max(5, int(round(cfg["vol_window"])))
    vol_out = float(np.clip(cfg["vol_out"], 0.10, 0.50))
    vol_band = float(np.clip(cfg["vol_band"], 0.005, 0.10))
    vol_in = max(0.05, vol_out - vol_band)

    w_tqqq = float(np.clip(cfg["tqqq_weight"], 0.0, 1.0))
    w_qqq = float(np.clip(cfg["qqq_weight"], 0.0, 1.0 - w_tqqq))
    w_bil = max(0.0, 1.0 - w_tqqq - w_qqq)

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)
    vol_qqq = qqq_ret.rolling(vol_w, min_periods=vol_w).std() * np.sqrt(252.0)

    vol_arr = vol_qqq.to_numpy()
    n = len(idx)
    calm_arr = np.zeros(n, dtype=bool)
    calm = False

    for i in range(n):
        v = vol_arr[i]
        if not np.isfinite(v):
            calm = False
        elif not calm and v < vol_in:
            calm = True
        elif calm and v > vol_out:
            calm = False
        calm_arr[i] = calm

    calm_s = pd.Series(calm_arr, index=idx)
    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    weights.loc[calm_s, "US:TQQQ"] = w_tqqq
    weights.loc[calm_s, "US:QQQ"] = w_qqq
    weights.loc[calm_s, "US:BIL"] = w_bil
    reasons.loc[calm_s & (w_tqqq > 0.0), "US:TQQQ"] = "VOL_CALM_TQQQ"
    reasons.loc[calm_s & (w_qqq > 0.0), "US:QQQ"] = "VOL_CALM_QQQ"
    reasons.loc[calm_s & (w_bil > 0.0), "US:BIL"] = "VOL_CALM_BIL"

    weights.loc[~calm_s, "US:TQQQ"] = 0.0
    weights.loc[~calm_s, "US:QQQ"] = 0.0
    weights.loc[~calm_s, "US:BIL"] = 1.0
    reasons.loc[~calm_s, "US:BIL"] = "VOL_HIGH_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            "Vol_QQQ": vol_qqq,
            "Calm_Regime": calm_s.astype(float),
        }
    }

    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {
            "vol_window": vol_w,
            "vol_out": vol_out,
            "tqqq_weight": w_tqqq,
            "qqq_weight": w_qqq,
            "vol_band": vol_band,
        },
    }
