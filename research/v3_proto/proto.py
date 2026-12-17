"""Prototype harness: ChiNext-core barbell v3 with cross-asset defensive/offensive sleeves."""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import BacktestConfig, load_bars, run_backtest
from core.report import compute_nav_metrics

CHX, DIV, GOLD, BOND, NDX, HS300, IDX = (
    "CN_ETF:159915", "CN_ETF:510880", "CN_ETF:518880",
    "CN_ETF:511010", "CN_ETF:513100", "CN_ETF:510300", "CN_IDX:399006",
)

def load_all(end="2026-12-11"):
    kw = dict(start="2011-01-01", end=end)
    bars = {
        "chx": load_bars(CHX, **kw), "div": load_bars(DIV, **kw),
        "gold": load_bars(GOLD, start="2013-01-01", end=end),
        "bond": load_bars(BOND, start="2013-01-01", end=end),
        "ndx": load_bars(NDX, start="2013-01-01", end=end),
        "hs300": load_bars(HS300, **kw),
        "idx": load_bars(IDX, start="2010-01-01", end=end),
    }
    return bars

@dataclass(frozen=True)
class Cfg:
    long_ma: int = 450
    short_ma: int = 50
    confirm_in: int = 2
    confirm_out: int = 2
    bias_cap: float = 0.12
    ret_cap: float = 0.15
    ret_window: int = 10
    use_guard: bool = True
    staged: float = 0.50
    # defensive sleeve
    def_mode: str = "mom3"      # "div50" | "mom3"
    def_mom_win: int = 120
    def_ma: int = 200           # defensive candidate must be above its own MA200
    def_freq: str = "M"         # "M" month-end | "W" weekly
    # offensive satellite
    use_ndx: bool = False
    ndx_long: int = 200
    ndx_short: int = 60
    ndx_weight: float = 1.0
    ensemble: bool = False
    # risk controls
    trail_pct: float = 0.0      # 0 = off, e.g. 0.15 = exit 15% below trailing high
    trail_window: int = 20
    vol_cap: float = 0.0        # 0 = off, e.g. 0.55 = force flat above 55% annualized vol
    vol_window: int = 20
    cooldown: int = 0           # days to wait after a risk-control exit
    vol_target: float = 0.0     # 0 = off; scale offensive weight by vol_target / realized vol

def _state(idx_close: pd.Series, cfg: Cfg, long_ma=None, short_ma=None):
    lm = idx_close.rolling(long_ma or cfg.long_ma).mean()
    sm = idx_close.rolling(short_ma or cfg.short_ma).mean()
    bias = idx_close / sm - 1.0
    retn = idx_close.pct_change(cfg.ret_window)
    hi = idx_close.rolling(cfg.trail_window).max()
    vol = idx_close.pct_change().rolling(cfg.vol_window).std() * np.sqrt(252.0)
    n = len(idx_close)
    out = np.zeros(n)
    cur, cin, cout = 0.0, 0, 0
    cool = 0
    c = idx_close.to_numpy(float); l = lm.to_numpy(float); s = sm.to_numpy(float)
    b = bias.to_numpy(float); r = retn.to_numpy(float)
    h = hi.to_numpy(float); v = vol.to_numpy(float)
    for i in range(n):
        if not (np.isfinite(c[i]) and np.isfinite(l[i]) and np.isfinite(s[i]) and np.isfinite(b[i]) and np.isfinite(r[i])):
            out[i] = 0.0; continue
        trend = c[i] > l[i] and c[i] > s[i]
        cin = cin + 1 if trend else 0
        cout = cout + 1 if c[i] < s[i] else 0
        stretched = b[i] > cfg.bias_cap or r[i] > cfg.ret_cap
        cooled = b[i] <= cfg.bias_cap - 0.02 and r[i] <= cfg.ret_cap - 0.03
        stop = cfg.trail_pct > 0 and np.isfinite(h[i]) and c[i] < h[i] * (1.0 - cfg.trail_pct)
        vcb = cfg.vol_cap > 0 and np.isfinite(v[i]) and v[i] > cfg.vol_cap
        if cool > 0:
            cool -= 1
        if cur == 0.0:
            if cin >= cfg.confirm_in and cool == 0 and not vcb:
                cur = cfg.staged if (cfg.use_guard and stretched) else 1.0
        elif cur < 1.0 - 1e-9:
            if cout >= cfg.confirm_out or stop or vcb:
                cur = 0.0
                cool = cfg.cooldown
            elif trend and cooled: cur = 1.0
        else:
            if cout >= cfg.confirm_out or stop or vcb:
                cur = 0.0
                cool = cfg.cooldown
        out[i] = cur
    return pd.Series(out, index=idx_close.index)

def _onoff(close: pd.Series, long_ma: int, short_ma: int, cin=2, cout=3):
    lm = close.rolling(long_ma).mean(); sm = close.rolling(short_ma).mean()
    n = len(close); out = np.zeros(n); cur = 0; ci = co = 0
    c = close.to_numpy(float); l = lm.to_numpy(float); s = sm.to_numpy(float)
    for i in range(n):
        if not (np.isfinite(c[i]) and np.isfinite(l[i]) and np.isfinite(s[i])):
            out[i] = 0; continue
        t = c[i] > l[i] and c[i] > s[i]
        ci = ci + 1 if t else 0
        co = co + 1 if c[i] < s[i] else 0
        if cur == 0:
            if ci >= cin: cur = 1
        else:
            if co >= cout: cur = 0
        out[i] = cur
    return pd.Series(out, index=close.index)

def _month_end_mask(index: pd.DatetimeIndex, freq: str = "M") -> pd.Series:
    per = index.to_period(freq)
    me = pd.Series(per, index=index).shift(-1) != pd.Series(per, index=index)
    return me.fillna(True)

def build_weights(bars, cfg: Cfg) -> pd.DataFrame:
    dates = bars["chx"].index
    idx_c = bars["idx"]["close"].reindex(dates).ffill()
    px = {k: bars[k]["close"].reindex(dates).ffill() for k in ("chx", "div", "gold", "bond", "ndx", "hs300")}

    if cfg.ensemble:
        params = [(300, 50), (400, 50), (450, 50)]
        w_chx = sum(_state(idx_c, cfg, lm, sm) for lm, sm in params) / len(params)
    else:
        w_chx = _state(idx_c, cfg)
    if cfg.vol_target > 0:
        vol20 = idx_c.pct_change().rolling(cfg.vol_window).std() * np.sqrt(252.0)
        scale = (cfg.vol_target / vol20).clip(upper=1.0).round(1).fillna(1.0)
        w_chx = (w_chx * scale).clip(0.0, 1.0)

    w_ndx = _onoff(px["ndx"], cfg.ndx_long, cfg.ndx_short) if cfg.use_ndx else pd.Series(0.0, index=dates)

    # defensive basket: monthly momentum rank (computed on close t, applied next day by backtest shift)
    me = _month_end_mask(dates, cfg.def_freq)
    mom = {k: px[k].pct_change(cfg.def_mom_win) for k in ("div", "gold")}
    ma_def = {k: px[k].rolling(cfg.def_ma).mean() for k in ("div", "gold")}
    pick = pd.Series("bond", index=dates)
    cur_pick = "bond"
    for dt in dates:
        if me.loc[dt]:
            vals = {}
            for k in ("div", "gold"):
                if not (np.isfinite(mom[k].loc[dt]) and np.isfinite(ma_def[k].loc[dt])):
                    continue
                if mom[k].loc[dt] > 0 and px[k].loc[dt] > ma_def[k].loc[dt]:
                    vals[k] = float(mom[k].loc[dt])
            cur_pick = max(vals, key=vals.get) if vals else "bond"
        pick.loc[dt] = cur_pick

    # combine
    rows = []
    wdf = pd.DataFrame(0.0, index=dates, columns=[CHX, DIV, GOLD, BOND, NDX])
    off = w_chx.copy()
    if cfg.use_ndx:
        # use Nasdaq only in the unused part of the offensive sleeve
        add = w_ndx * (1.0 - w_chx) * cfg.ndx_weight
    else:
        add = pd.Series(0.0, index=dates)
    rest = (1.0 - w_chx - add).clip(lower=0.0)
    wdf[CHX] = w_chx
    wdf[NDX] = add
    sel_map = {"div": DIV, "gold": GOLD, "bond": BOND}
    if cfg.def_mode == "div50":
        wdf[DIV] = rest * 0.5
        wdf[BOND] = rest * 0.5
    else:
        for dt in dates:
            wdf.at[dt, sel_map[pick.loc[dt]]] = rest.loc[dt]
    return wdf

def evaluate(wdf, bars, cfg_bt, periods):
    syms = [c for c in wdf.columns]
    sub = {s: bars[k] for s, k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}
    sub = {s: v.reindex(wdf.index).ffill() for s, v in sub.items()}
    res = run_backtest(sub, wdf, config=cfg_bt)
    out = {}
    for name, (s, e) in periods.items():
        m = compute_nav_metrics(res.nav_net.loc[s:e], res.turnover_daily.loc[s:e])
        out[name] = m
    return res, out

if __name__ == "__main__":
    bars = load_all()
    dates = bars["chx"].index
    start = "2014-01-01"
    bars_eval = {k: v.loc[start:].copy() for k, v in bars.items()}
    periods = {
        "full": (start, "2026-12-11"),
        "is": (start, "2021-12-31"),
        "oos": ("2022-01-01", "2026-12-11"),
        "1826": ("2018-01-01", "2026-12-11"),
    }
    cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5,
                            rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
    variants = {
        "A_single450_50_div50": Cfg(def_mode="div50"),
        "B_single450_50_mom3": Cfg(def_mode="mom3"),
        "C_ens_mom3": Cfg(def_mode="mom3", ensemble=True),
        "D_ens_mom3_ndx": Cfg(def_mode="mom3", ensemble=True, use_ndx=True),
        "E_single450_50_ndx": Cfg(def_mode="mom3", use_ndx=True),
        "F_single300_50_mom3": Cfg(long_ma=300, short_ma=50, def_mode="mom3"),
    }
    rows = []
    for name, cfg in variants.items():
        wdf = build_weights(bars, cfg)
        wdf_eval = wdf.loc[start:]
        res, out = evaluate(wdf_eval, bars_eval, cfg_bt, periods)
        row = {"variant": name}
        for p, m in out.items():
            row[f"{p}_cagr"] = m["cagr"]; row[f"{p}_sharpe"] = m["sharpe"]; row[f"{p}_dd"] = m["max_drawdown"]
        row["turnover"] = out["full"]["annual_turnover"]
        rows.append(row)
        print(f"{name:28s} full {out['full']['cagr']*100:+6.2f}% Sh{out['full']['sharpe']:.2f} DD{out['full']['max_drawdown']*100:6.1f}% | "
              f"IS {out['is']['cagr']*100:+6.2f}% Sh{out['is']['sharpe']:.2f} | OOS {out['oos']['cagr']*100:+6.2f}% Sh{out['oos']['sharpe']:.2f} DD{out['oos']['max_drawdown']*100:6.1f}% | "
              f"18-26 {out['1826']['cagr']*100:+6.2f}% Sh{out['1826']['sharpe']:.2f}")
    pd.DataFrame(rows).to_csv(ROOT/"research/v3_proto/proto_results.csv", index=False)
