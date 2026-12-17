"""Hybrid: prior best single-asset 510300 core + v3 fast trend leg.

The raw v3 dual-speed transplant failed on 510300 because its flat-by-default
slow leg with a 2-day MA40 exit whipsawed a low-volatility broad index.  This
candidate keeps the proven 510300 default-long core (MA160 early exit, panic
vol veto, long-flat fast re-entry) and overlays only the v3 fast leg
(MA60/MA50, 2-day confirmation, anti-spike staging, volatility circuit),
taking max(core, fast).  Still one symbol, long-only, 1x, cash remainder.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "510300 慢速核心 + 深熊修复期v3快腿(MA60/50)"
STRATEGY_HYPOTHESIS = (
    "v3 快腿对510300的增量主要来自深熊后的V型修复（2019/2024），"
    "而在高位震荡（2021）容易假突破；仅在250日收益<-10%的深熊修复期启用快腿，"
    "应保留修复收益同时减少高位磨损。"
)

DEFAULT_PARAMS: dict[str, int | float] = {
    "ma_window": 160,
    "slope_window": 60,
    "exit_confirm": 8,
    "reentry_confirm": 5,
    "fast_reentry_confirm": 1,
    "min_flat_days": 150,
    "exit_buffer": 0.02,
    "reentry_buffer": 0.01,
    "panic_vol_window": 20,
    "panic_vol_limit": 0.35,
    "fast_long_ma": 60,
    "fast_short_ma": 50,
    "fast_confirm_in": 2,
    "fast_confirm_out": 2,
    "fast_ret_window": 10,
    "fast_bias_enter_cap": 0.12,
    "fast_ret_enter_cap": 0.15,
    "fast_bias_cool_cap": 0.10,
    "fast_ret_cool_cap": 0.12,
    "fast_staged_weight": 0.50,
    "fast_vol_window": 20,
    "fast_vol_cap": 0.50,
    "fast_gate_window": 250,
    "fast_gate_mom_threshold": -0.10,
}


def _fast_leg(
    close: pd.Series, cfg: dict[str, Any]
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    long_w = max(5, int(round(cfg["fast_long_ma"])))
    short_w = max(5, int(round(cfg["fast_short_ma"])))
    ma_long = close.rolling(long_w).mean()
    ma_short = close.rolling(short_w).mean()
    bias = close / ma_short - 1.0
    ret_n = close.pct_change(max(2, int(round(cfg["fast_ret_window"]))))
    vol = (
        close.pct_change()
        .rolling(max(5, int(round(cfg["fast_vol_window"]))))
        .std()
        * np.sqrt(252.0)
    )
    gate_mom = close.pct_change(max(5, int(round(cfg["fast_gate_window"]))))
    gate_thr = float(cfg["fast_gate_mom_threshold"])
    c = close.to_numpy(dtype=float)
    lm = ma_long.to_numpy(dtype=float)
    sm = ma_short.to_numpy(dtype=float)
    b = bias.to_numpy(dtype=float)
    r = ret_n.to_numpy(dtype=float)
    v = vol.to_numpy(dtype=float)
    gm = gate_mom.to_numpy(dtype=float)
    n = len(c)
    out = np.zeros(n, dtype=float)
    cur = 0.0
    cin = 0
    cout = 0
    confirm_in = max(1, int(round(cfg["fast_confirm_in"])))
    confirm_out = max(1, int(round(cfg["fast_confirm_out"])))
    bias_enter = float(cfg["fast_bias_enter_cap"])
    ret_enter = float(cfg["fast_ret_enter_cap"])
    bias_cool = float(cfg["fast_bias_cool_cap"])
    ret_cool = float(cfg["fast_ret_cool_cap"])
    staged = float(cfg["fast_staged_weight"])
    vol_cap = float(cfg["fast_vol_cap"])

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
        gate_ok = bool(np.isfinite(gm[i]) and gm[i] < gate_thr)
        blocked = bool((np.isfinite(v[i]) and v[i] > vol_cap) or not gate_ok)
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
    return pd.Series(out, index=close.index), ma_long, ma_short, vol


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    symbol = next(iter(bars))
    close = bars[symbol]["close"].astype(float)
    ma_w = max(5, int(round(cfg["ma_window"])))
    slope_w = max(5, int(round(cfg["slope_window"])))
    exit_confirm = max(1, int(round(cfg["exit_confirm"])))
    reentry_confirm = max(1, int(round(cfg["reentry_confirm"])))
    fast_reentry_confirm = max(1, int(round(cfg["fast_reentry_confirm"])))
    min_flat_days = max(1, int(round(cfg["min_flat_days"])))
    exit_buffer = float(cfg["exit_buffer"])
    reentry_buffer = float(cfg["reentry_buffer"])
    panic_vol_window = max(5, int(round(cfg["panic_vol_window"])))
    panic_vol_limit = float(cfg["panic_vol_limit"])

    ma = close.rolling(ma_w).mean()
    slope_ok = ma > ma.shift(slope_w)
    realized_vol = close.pct_change().rolling(panic_vol_window).std() * np.sqrt(252.0)

    n = len(close)
    core_arr = np.zeros(n, dtype=float)
    core_reasons = [""] * n
    state = 1
    exit_run = 0
    entry_run = 0
    flat_days = 0

    for i in range(n):
        c = float(close.iat[i])
        m = float(ma.iat[i]) if np.isfinite(ma.iat[i]) else np.nan
        s_ok = bool(slope_ok.iat[i]) if np.isfinite(slope_ok.iat[i]) else False
        if not np.isfinite(m) or not np.isfinite(slope_ok.iat[i]):
            core_arr[i] = float(state)
            if i == 0:
                core_reasons[i] = "数据预热期，维持初始满仓"
            continue

        vol_ok = bool(
            np.isfinite(realized_vol.iat[i])
            and realized_vol.iat[i] < panic_vol_limit
        )
        risk_off = (c < m * (1.0 - exit_buffer)) and s_ok and vol_ok
        risk_on = c > m * (1.0 + reentry_buffer)
        exit_run = exit_run + 1 if risk_off else 0
        entry_run = entry_run + 1 if risk_on else 0

        if state == 1 and exit_run >= exit_confirm:
            state = 0
            entry_run = 0
            flat_days = 0
            core_reasons[i] = (
                f"连续{exit_confirm}日低于MA{ma_w}*(1-{exit_buffer:.2f})"
                f"且MA{ma_w}仍上行、波动未达恐慌阈值，核心清仓"
            )
        elif state == 0:
            need = fast_reentry_confirm if flat_days >= min_flat_days else reentry_confirm
            if entry_run >= need:
                state = 1
                exit_run = 0
                core_reasons[i] = (
                    f"已空仓{flat_days}日，连续{need}日站回"
                    f"MA{ma_w}*(1+{reentry_buffer:.2f})，核心重新满仓"
                )
        core_arr[i] = float(state)
        if state == 0:
            flat_days += 1
        if i == 0:
            core_reasons[i] = "默认满仓（预热起点）"

    fast_w, fast_ma_long, fast_ma_short, fast_vol = _fast_leg(close, cfg)
    fast_arr = fast_w.to_numpy(dtype=float)
    total = np.maximum(core_arr, fast_arr)

    reasons = [""] * n
    prev = 0.0
    for i in range(n):
        cur = float(total[i])
        if abs(cur - prev) > 1e-9 or (i == 0 and core_reasons[i]):
            if core_reasons[i]:
                reasons[i] = core_reasons[i]
            elif cur <= 1e-9:
                reasons[i] = "快腿退出，且核心空仓，转现金"
            elif cur < 1.0 - 1e-9:
                reasons[i] = f"v3快腿确认但短线偏热，先半仓{cur * 100:.0f}%"
            else:
                reasons[i] = "v3快腿(MA60/50, 2日确认)入场，叠加核心"
        prev = cur

    weights = pd.DataFrame({symbol: total}, index=close.index)
    reasons_df = pd.DataFrame({symbol: reasons}, index=close.index)
    indicators = {
        symbol: {
            f"MA{ma_w}": ma,
            f"MA{ma_w}_下轨": ma * (1.0 - exit_buffer),
            f"MA{ma_w}_上轨": ma * (1.0 + reentry_buffer),
            "CORE_STATE": pd.Series(core_arr, index=close.index),
            "FAST_MA60": fast_ma_long,
            "FAST_MA50": fast_ma_short,
            "FAST_STATE": fast_w,
            "FAST_VOL20": fast_vol * 100.0,
            f"VOL{panic_vol_window}": realized_vol * 100.0,
        }
    }
    out_params = {k: (int(round(v)) if isinstance(v, int) else float(v)) for k, v in cfg.items()}
    return {
        "weights": weights,
        "reasons": reasons_df,
        "indicators": indicators,
        "params": out_params,
    }
