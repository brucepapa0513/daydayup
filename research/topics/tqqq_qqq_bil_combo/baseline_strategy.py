"""Round 0 Baseline: QQQ Dual-MA Trend + BIL Defensive Baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "QQQ 双均线三档择时基线 (TQQQ/QQQ/BIL)"
STRATEGY_HYPOTHESIS = "以 QQQ 收盘价与快慢双均线划分强牛/回踩/熊市三档，强牛超配 TQQQ+QQQ、回踩持有 QQQ+BIL、熊市全仓 BIL 避险。"

DEFAULT_PARAMS: dict[str, int | float] = {
    "slow_ma": 150,
    "fast_ma": 50,
    "bull_tqqq_weight": 0.70,
    "neutral_qqq_weight": 0.60,
}

SYMBOLS = ["US:TQQQ", "US:QQQ", "US:BIL"]


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    slow_w = max(20, int(round(cfg["slow_ma"])))
    fast_w = max(5, min(slow_w - 1, int(round(cfg["fast_ma"]))))
    bull_tqqq = float(np.clip(cfg["bull_tqqq_weight"], 0.0, 1.0))
    neutral_qqq = float(np.clip(cfg["neutral_qqq_weight"], 0.0, 1.0))

    close_df = pd.concat(
        {s: bars[s]["close"].astype(float) for s in SYMBOLS},
        axis=1,
    ).sort_index().ffill()
    idx = close_df.index

    qqq_close = close_df["US:QQQ"]
    ma_slow = qqq_close.rolling(slow_w, min_periods=slow_w).mean()
    ma_fast = qqq_close.rolling(fast_w, min_periods=fast_w).mean()

    weights = pd.DataFrame(0.0, index=idx, columns=SYMBOLS, dtype=np.float64)
    reasons = pd.DataFrame("", index=idx, columns=SYMBOLS, dtype=object)

    valid = ma_slow.notna() & ma_fast.notna()
    bull_mask = valid & (qqq_close > ma_slow) & (qqq_close > ma_fast)
    pullback_mask = valid & (qqq_close > ma_slow) & (qqq_close <= ma_fast)
    bear_mask = ~(bull_mask | pullback_mask)

    weights.loc[bull_mask, "US:TQQQ"] = bull_tqqq
    weights.loc[bull_mask, "US:QQQ"] = 1.0 - bull_tqqq
    weights.loc[bull_mask, "US:BIL"] = 0.0
    reasons.loc[bull_mask, "US:TQQQ"] = "BULL_TQQQ_QQQ"
    reasons.loc[bull_mask, "US:QQQ"] = "BULL_TQQQ_QQQ"

    weights.loc[pullback_mask, "US:TQQQ"] = 0.0
    weights.loc[pullback_mask, "US:QQQ"] = neutral_qqq
    weights.loc[pullback_mask, "US:BIL"] = 1.0 - neutral_qqq
    reasons.loc[pullback_mask, "US:QQQ"] = "PULLBACK_QQQ_BIL"
    reasons.loc[pullback_mask, "US:BIL"] = "PULLBACK_QQQ_BIL"

    weights.loc[bear_mask, "US:TQQQ"] = 0.0
    weights.loc[bear_mask, "US:QQQ"] = 0.0
    weights.loc[bear_mask, "US:BIL"] = 1.0
    reasons.loc[bear_mask, "US:BIL"] = "BEAR_BIL"

    row_sum = weights.sum(axis=1)
    over = row_sum > 1.0
    if over.any():
        weights.loc[over] = weights.loc[over].div(row_sum.loc[over], axis=0)

    indicators = {
        "US:QQQ": {
            f"MA{fast_w}": ma_fast,
            f"MA{slow_w}": ma_slow,
        }
    }

    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {
            "slow_ma": slow_w,
            "fast_ma": fast_w,
            "bull_tqqq_weight": bull_tqqq,
            "neutral_qqq_weight": neutral_qqq,
        },
    }
