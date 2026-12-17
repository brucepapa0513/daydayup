"""Baseline: transplant the v3 dual-speed offensive engine to single-asset 510300.

Strictly single instrument, long-only, 1x, cash for the remainder. The two
trend states are the same structure as the ChiNext v3 experiment:
- slow leg: close > MA250 and close > MA40, 2-day confirmation; exit on 2
  closes below MA40; anti-spike 50% staging.
- fast leg: close > MA60 and close > MA50, 2-day confirmation; exit on 2
  closes below MA50; same staging; 20d annualized vol > 50% blocks new fast
  entries and cuts the fast position.
- offense weight = max(w_slow, w_fast); remainder is cash.

No other asset, no leverage, no shorting. All signals use current/past closes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "510300 单标的：创业板v3双周期趋势直迁"
STRATEGY_HYPOTHESIS = (
    "创业板 v3 的双周期趋势、防追高分批与波动熔断机制，可能同样改善 510300 "
    "对快速修复的参与度并控制回撤；防守端只用现金。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "slow_long_ma": 250,
    "slow_short_ma": 40,
    "fast_long_ma": 60,
    "fast_short_ma": 50,
    "confirm_in": 2,
    "confirm_out": 2,
    "ret_window": 10,
    "bias_enter_cap": 0.12,
    "ret_enter_cap": 0.15,
    "bias_cool_cap": 0.10,
    "ret_cool_cap": 0.12,
    "staged_weight": 0.50,
    "fast_vol_window": 20,
    "fast_vol_cap": 0.50,
}


def _trend_state(
    close: pd.Series,
    long_ma: int,
    short_ma: int,
    cfg: dict[str, Any],
    vol_cap: float | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ma_long = close.rolling(long_ma).mean()
    ma_short = close.rolling(short_ma).mean()
    bias_short = close / ma_short - 1.0
    ret_n = close.pct_change(int(round(cfg["ret_window"])))
    vol = (
        close.pct_change()
        .rolling(int(round(cfg["fast_vol_window"])))
        .std()
        * np.sqrt(252.0)
    )

    c = close.to_numpy(dtype=float)
    lm = ma_long.to_numpy(dtype=float)
    sm = ma_short.to_numpy(dtype=float)
    b = bias_short.to_numpy(dtype=float)
    r = ret_n.to_numpy(dtype=float)
    v = vol.to_numpy(dtype=float)
    n = len(c)
    out = np.zeros(n, dtype=float)
    cur = 0.0
    cin = 0
    cout = 0
    confirm_in = int(round(cfg["confirm_in"]))
    confirm_out = int(round(cfg["confirm_out"]))
    bias_enter = float(cfg["bias_enter_cap"])
    ret_enter = float(cfg["ret_enter_cap"])
    bias_cool = float(cfg["bias_cool_cap"])
    ret_cool = float(cfg["ret_cool_cap"])
    staged = float(cfg["staged_weight"])

    for i in range(n):
        if not (
            np.isfinite(c[i])
            and np.isfinite(lm[i])
            and np.isfinite(sm[i])
            and np.isfinite(b[i])
            and np.isfinite(r[i])
        ):
            out[i] = 0.0
            continue

        trend = bool(c[i] > lm[i] and c[i] > sm[i])
        cin = cin + 1 if trend else 0
        cout = cout + 1 if c[i] < sm[i] else 0
        stretched = bool(b[i] > bias_enter or r[i] > ret_enter)
        cooled = bool(b[i] <= bias_cool and r[i] <= ret_cool)
        blocked = bool(
            vol_cap is not None and np.isfinite(v[i]) and v[i] > float(vol_cap)
        )

        if cur == 0.0:
            if cin >= confirm_in and not blocked:
                cur = staged if stretched else 1.0
        elif cur < 1.0 - 1e-9:
            if cout >= confirm_out or blocked:
                cur = 0.0
            elif trend and cooled:
                cur = 1.0
        else:
            if cout >= confirm_out or blocked:
                cur = 0.0
        out[i] = cur

    return pd.Series(out, index=close.index), ma_long, ma_short


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    symbol = next(iter(bars))
    close = bars[symbol]["close"].astype(float)
    slow_w, slow_long, slow_short = _trend_state(
        close,
        max(5, int(round(cfg["slow_long_ma"]))),
        max(5, int(round(cfg["slow_short_ma"]))),
        cfg,
        vol_cap=None,
    )
    fast_w, fast_long, fast_short = _trend_state(
        close,
        max(5, int(round(cfg["fast_long_ma"]))),
        max(5, int(round(cfg["fast_short_ma"]))),
        cfg,
        vol_cap=float(cfg["fast_vol_cap"]),
    )
    w = pd.concat([slow_w, fast_w], axis=1).max(axis=1)
    weights = pd.DataFrame({symbol: w}, index=close.index)

    # Compact causal reasons: only record days on which the combined state changes.
    reasons = pd.DataFrame("", index=close.index, columns=[symbol])
    prev = 0.0
    for i in range(len(close)):
        cur = float(w.iat[i])
        if abs(cur - prev) > 1e-9:
            if cur <= 1e-9:
                reasons.iat[i, 0] = "双周期趋势退出，现金防守"
            elif cur < 1.0 - 1e-9:
                reasons.iat[i, 0] = f"趋势确认但短线偏热，先半仓{cur * 100:.0f}%"
            else:
                leg = []
                if float(slow_w.iat[i]) > 0:
                    leg.append("慢腿MA250/40")
                if float(fast_w.iat[i]) > 0:
                    leg.append("快腿MA60/50")
                reasons.iat[i, 0] = "双周期趋势入场：" + "+".join(leg)
            prev = cur

    indicators = {
        symbol: {
            "SLOW_MA250": slow_long,
            "SLOW_MA40": slow_short,
            "FAST_MA60": fast_long,
            "FAST_MA50": fast_short,
            "SLOW_STATE": slow_w,
            "FAST_STATE": fast_w,
        }
    }
    return {
        "weights": weights,
        "reasons": reasons,
        "indicators": indicators,
        "params": {
            "slow_long_ma": int(round(cfg["slow_long_ma"])),
            "slow_short_ma": int(round(cfg["slow_short_ma"])),
            "fast_long_ma": int(round(cfg["fast_long_ma"])),
            "fast_short_ma": int(round(cfg["fast_short_ma"])),
            "confirm_in": int(round(cfg["confirm_in"])),
            "confirm_out": int(round(cfg["confirm_out"])),
            "fast_vol_cap": float(cfg["fast_vol_cap"]),
        },
    }
