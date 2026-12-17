import sys
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"research/v3_proto"))
from proto import load_all, build_weights, Cfg, CHX, DIV, GOLD, BOND, NDX
from core import BacktestConfig, run_backtest
from core.report import compute_nav_metrics

bars = load_all(); START = "2014-01-01"
bars_eval = {k: v.loc[START:].copy() for k, v in bars.items()}
sub = {s: bars_eval[k].reindex(bars_eval["chx"].index).ffill() for s, k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}
cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5,
                        rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
periods = {"full": (START, "2026-12-11"), "is": (START, "2021-12-31"),
           "oos": ("2022-01-01", "2026-12-11"), "1826": ("2018-01-01", "2026-12-11")}
variants = {
 "base":            Cfg(),
 "trail10":         Cfg(trail_pct=0.10),
 "trail15":         Cfg(trail_pct=0.15),
 "trail15_cd5":     Cfg(trail_pct=0.15, cooldown=5),
 "trail20":         Cfg(trail_pct=0.20),
 "volcap55":        Cfg(vol_cap=0.55),
 "volcap45":        Cfg(vol_cap=0.45),
 "trail15_vcap50":  Cfg(trail_pct=0.15, vol_cap=0.50),
 "trail20_vcap55":  Cfg(trail_pct=0.20, vol_cap=0.55),
 "short30":         Cfg(short_ma=30),
 "short30_trail15": Cfg(short_ma=30, trail_pct=0.15),
 "short40":         Cfg(short_ma=40),
}
rows=[]
for name, cfg in variants.items():
    wdf = build_weights(bars, cfg).loc[START:]
    res = run_backtest(sub, wdf, config=cfg_bt)
    nav = res.nav_net
    rec = {"variant": name}
    for p,(s,e) in periods.items():
        m = compute_nav_metrics(nav.loc[s:e], res.turnover_daily.loc[s:e])
        rec[f"{p}_cagr"]=m["cagr"]; rec[f"{p}_sh"]=m["sharpe"]; rec[f"{p}_dd"]=m["max_drawdown"]
    yr = nav.resample("YE").last().pct_change()
    rec["y2015"] = float(yr.loc["2015-12-31"]) if pd.Timestamp("2015-12-31") in yr.index else np.nan
    rec["y2025"] = float(yr.loc["2025-12-31"]) if pd.Timestamp("2025-12-31") in yr.index else np.nan
    dd = nav/nav.cummax()-1
    rec["dd_date"] = str(dd.idxmin().date())
    rec["turnover"] = compute_nav_metrics(nav, res.turnover_daily)["annual_turnover"]
    rows.append(rec)
    print(f"{name:18s} full {rec['full_cagr']*100:+6.2f}% Sh{rec['full_sh']:.2f} DD{rec['full_dd']*100:6.1f}% | "
          f"IS {rec['is_cagr']*100:+6.2f}% Sh{rec['is_sh']:.2f} DD{rec['is_dd']*100:6.1f}% | "
          f"OOS {rec['oos_cagr']*100:+6.2f}% Sh{rec['oos_sh']:.2f} DD{rec['oos_dd']*100:6.1f}% | "
          f"18-26 {rec['1826_cagr']*100:+6.2f}% Sh{rec['1826_sh']:.2f} | 15:{rec['y2015']*100:+.0f}% 25:{rec['y2025']*100:+.0f}% | DD@{rec['dd_date']}")
df = pd.DataFrame(rows); df.to_csv(ROOT/"research/v3_proto/risk_results.csv", index=False)
