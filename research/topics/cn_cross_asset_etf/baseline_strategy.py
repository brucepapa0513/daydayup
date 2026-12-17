"""Baseline strategy: Monthly Dual-Momentum Top-1 Cross-Asset ETF Rotation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "月频基础双动量轮动基线 (Top-1 + MA60 + 国债防守)"
STRATEGY_HYPOTHESIS = (
    "每月首交易日选择近60日动量最强且站上MA60的风险资产满仓持有，否则切入国债ETF防守，作为AutoResearch第0轮基线。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "mom_window": 60,
    "ma_window": 60,
    "top_k": 1,
}

RISK_SYMBOLS = [
    "CN_ETF:510300",
    "CN_ETF:159915",
    "CN_ETF:513100",
    "CN_ETF:518880",
]
DEF_SYMBOL = "CN_ETF:511010"


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    mom_w = max(5, int(round(cfg["mom_window"])))
    ma_w = max(10, int(round(cfg["ma_window"])))
    top_k = max(1, min(len(RISK_SYMBOLS), int(round(cfg["top_k"]))))

    all_symbols = list(bars.keys())
    close = pd.concat({s: bars[s]["close"].astype(float) for s in all_symbols}, axis=1).sort_index()
    close = close.ffill().dropna()

    risk_cols = [s for s in RISK_SYMBOLS if s in close.columns]
    px = close[risk_cols]
    mom = px.pct_change(mom_w)
    ma = px.rolling(ma_w).mean()

    dates = close.index
    weights = pd.DataFrame(0.0, index=dates, columns=all_symbols)
    reasons = pd.DataFrame("", index=dates, columns=all_symbols)

    prev_w = pd.Series(0.0, index=all_symbols)
    if DEF_SYMBOL in all_symbols:
        prev_w[DEF_SYMBOL] = 1.0

    last_ym: tuple[int, int] | None = None
    warmup = max(mom_w, ma_w) + 2

    for i in range(warmup, len(dates)):
        dt = dates[i]
        ym = (dt.year, dt.month)
        if ym == last_ym:
            weights.iloc[i] = prev_w.values
            continue
        last_ym = ym

        scores = mom.iloc[i].dropna()
        valid = [
            s for s in scores.index
            if scores[s] > 0.0 and np.isfinite(ma.at[dt, s]) and px.at[dt, s] > ma.at[dt, s]
        ]

        new_w = pd.Series(0.0, index=all_symbols)
        if not valid:
            if DEF_SYMBOL in all_symbols:
                new_w[DEF_SYMBOL] = 1.0
                reasons.at[dt, DEF_SYMBOL] = f"无风险资产动量>0且站上MA{ma_w}，国债防守100%"
        else:
            chosen = list(scores[valid].sort_values(ascending=False).index[:top_k])
            slot = round(1.0 / len(chosen), 4)
            for s in chosen:
                new_w[s] = slot
                reasons.at[dt, s] = f"月频选优：{mom_w}日动量{scores[s]*100:+.1f}%，站上MA{ma_w}"

        weights.iloc[i] = new_w.values
        prev_w = new_w

    indicators = {
        s: {f"MA{ma_w}": ma[s]} for s in risk_cols
    }
    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {"mom_window": mom_w, "ma_window": ma_w, "top_k": top_k},
    }
