"""Round 12: Add High-Vol Bull Recovery Sleeve & Expand Calm Risk Budget."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "QQQ 20日波动率滞回 + 高波多头修复状态机 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = (
    "在高波区间增加多头修复档（QQQ>MA150且EMA10>EMA30且Vol<35%时配置25%TQQQ+75%BIL），"
    "在压缩IS回撤的同时释放低波稳态仓位至42%TQQQ+8%QQQ以抬升IS/Val年化收益。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "vol_window": 20,
    "vol_out": 0.23,
    "tqqq_weight": 0.42,
    "qqq_weight": 0.08,
    "slow_ma": 150,
    "recovery_tqqq": 0.25,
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
    vol_band = 0.02
    vol_in = max(0.05, vol_out - vol_band)

    w_tqqq = float(np.clip(cfg["tqqq_weight"], 0.0, 1.0))
    w_qqq = float(np.clip(cfg["qqq_weight"], 0.0, 1.0 - w_tqqq))
    w_bil = max(0.0, 1.0 - w_tqqq - w_qqq)

    slow_w = max(20, int(round(cfg["slow_ma"])))
    rec_tqqq = float(np.clip(cfg["recovery_tqqq"], 0.0, 1.0))
    rec_bil = 1.0 - rec_tqqq

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    qqq_ret = qqq_close.pct_change().fillna(0.0)
    vol_qqq = qqq_ret.rolling(vol_w, min_periods=vol_w).std() * np.sqrt(252.0)

    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ema10 = qqq_close.ewm(span=10, adjust=False).mean()
    ema30 = qqq_close.ewm(span=30, adjust=False).mean()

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
    hv_bull = (
        (~calm_s)
        & ma_slow.notna()
        & vol_qqq.notna()
        & (qqq_close > ma_slow)
        & (ema10 > ema30)
        & (vol_qqq < 0.35)
    )
    def_s = ~(calm_s | hv_bull)

    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    weights.loc[calm_s, "US:TQQQ"] = w_tqqq
    weights.loc[calm_s, "US:QQQ"] = w_qqq
    weights.loc[calm_s, "US:BIL"] = w_bil
    reasons.loc[calm_s & (w_tqqq > 0.0), "US:TQQQ"] = "VOL_CALM_TQQQ"
    reasons.loc[calm_s & (w_qqq > 0.0), "US:QQQ"] = "VOL_CALM_QQQ"
    reasons.loc[calm_s & (w_bil > 0.0), "US:BIL"] = "VOL_CALM_BIL"

    weights.loc[hv_bull, "US:TQQQ"] = rec_tqqq
    weights.loc[hv_bull, "US:QQQ"] = 0.0
    weights.loc[hv_bull, "US:BIL"] = rec_bil
    reasons.loc[hv_bull & (rec_tqqq > 0.0), "US:TQQQ"] = "HV_BULL_RECOV_TQQQ"
    reasons.loc[hv_bull, "US:BIL"] = "HV_BULL_RECOV_BIL"

    weights.loc[def_s, "US:TQQQ"] = 0.0
    weights.loc[def_s, "US:QQQ"] = 0.0
    weights.loc[def_s, "US:BIL"] = 1.0
    reasons.loc[def_s, "US:BIL"] = "VOL_HIGH_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            "Vol_QQQ": vol_qqq,
            f"MA{slow_w}": ma_slow,
            "EMA10": ema10,
            "EMA30": ema30,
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
            "slow_ma": slow_w,
            "recovery_tqqq": rec_tqqq,
        },
    }
