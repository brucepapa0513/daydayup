import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"research/v3_proto"))
from proto import load_all, build_weights, Cfg, CHX, DIV, GOLD, BOND, NDX
from core import BacktestConfig, run_backtest
from core.report import compute_nav_metrics

bars = load_all(); start = "2014-01-01"
bars_eval = {k: v.loc[start:].copy() for k, v in bars.items()}
cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5,
                        rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
sub = {s: bars_eval[k].reindex(bars_eval["chx"].index).ffill() for s, k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}

for name, cfg in {"B": Cfg(def_mode="mom3"), "C": Cfg(def_mode="mom3", ensemble=True)}.items():
    wdf = build_weights(bars, cfg).loc[start:]
    res = run_backtest(sub, wdf, config=cfg_bt)
    nav = res.nav_net; dd = nav/nav.cummax()-1
    print(f"\n=== {name} === maxDD {dd.min()*100:.2f}% on {dd.idxmin().date()}")
    # peak date
    peak = nav.loc[:dd.idxmin()].idxmax(); print("peak:", peak.date())
    yr = nav.resample("YE").last().pct_change()
    print("yearly:", {int(k.year): round(v*100,2) for k,v in yr.items()})
    # exposure by year: chi-next weight
    w = wdf[CHX]
    print("w_chx mean by year:", {int(k): round(v,2) for k,v in w.groupby(w.index.year).mean().items()})
    print("gold weight mean by year:", {int(k): round(v,2) for k,v in wdf[GOLD].groupby(wdf.index.year).mean().items()})
