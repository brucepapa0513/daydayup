import sys
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"research/v3_proto"))
from proto import load_all, build_weights, Cfg, CHX, DIV, GOLD, BOND, NDX
from core import BacktestConfig, run_backtest
from core.report import compute_nav_metrics
bars = load_all(); START="2014-01-01"
be = {k: v.loc[START:].copy() for k,v in bars.items()}
sub = {s: be[k].reindex(be["chx"].index).ffill() for s,k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}
cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5, rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
periods = {"full": (START,"2026-12-11"), "is": (START,"2021-12-31"), "oos": ("2022-01-01","2026-12-11"), "1826": ("2018-01-01","2026-12-11")}
variants = {
 "D1_monthly":       Cfg(def_ma=200, def_freq="M"),
 "D1_weekly":        Cfg(def_ma=200, def_freq="W"),
 "D1_weekly_t15":    Cfg(def_ma=200, def_freq="W", trail_pct=0.15),
 "D1_weekly_v45":    Cfg(def_ma=200, def_freq="W", vol_cap=0.45),
 "D1_weekly_v45_t15":Cfg(def_ma=200, def_freq="W", vol_cap=0.45, trail_pct=0.15),
 "D2_monthly_v45":   Cfg(def_ma=120, def_freq="M", vol_cap=0.45),
 "D3_nofilter_w":    Cfg(def_ma=0, def_freq="W"),
}
rows=[]
for name,cfg in variants.items():
    wdf = build_weights(bars, cfg).loc[START:]
    res = run_backtest(sub, wdf, config=cfg_bt); nav=res.nav_net
    rec={"variant":name}
    for p,(s,e) in periods.items():
        m=compute_nav_metrics(nav.loc[s:e], res.turnover_daily.loc[s:e])
        rec[f"{p}_cagr"]=m["cagr"]; rec[f"{p}_sh"]=m["sharpe"]; rec[f"{p}_dd"]=m["max_drawdown"]
    yr=nav.resample("YE").last().pct_change()
    rec["y2015"]=float(yr.loc["2015-12-31"]); rec["y2025"]=float(yr.loc["2025-12-31"])
    dd=nav/nav.cummax()-1; rec["dd_date"]=str(dd.idxmin().date())
    rec["to"]=compute_nav_metrics(nav,res.turnover_daily)["annual_turnover"]
    rows.append(rec)
    print(f"{name:20s} full {rec['full_cagr']*100:+6.2f}% Sh{rec['full_sh']:.2f} DD{rec['full_dd']*100:6.1f}%@{rec['dd_date']} | IS {rec['is_cagr']*100:+6.2f}% Sh{rec['is_sh']:.2f} DD{rec['is_dd']*100:6.1f}% | OOS {rec['oos_cagr']*100:+6.2f}% Sh{rec['oos_sh']:.2f} DD{rec['oos_dd']*100:6.1f}% | 18-26 {rec['1826_cagr']*100:+6.2f}% Sh{rec['1826_sh']:.2f} | 15:{rec['y2015']*100:+.0f}% 25:{rec['y2025']*100:+.0f}% TO{rec['to']*100:.0f}%")
pd.DataFrame(rows).to_csv(ROOT/"research/v3_proto/def_results.csv", index=False)
