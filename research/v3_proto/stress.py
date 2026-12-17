import sys
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"research/v3_proto"))
from proto import load_all, build_weights, Cfg, CHX, DIV, GOLD, BOND, NDX
from core import BacktestConfig, run_backtest
from core.report import compute_nav_metrics
bars = load_all(); START="2014-01-01"
be = {k: v.loc[START:].copy() for k,v in bars.items()}; dates=be["chx"].index
sub = {s: be[k].reindex(dates).ffill() for s,k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}
hs = be["hs300"]["close"].reindex(dates).ffill()
cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5, rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
FINAL = Cfg(ensemble=True, long_ma=450, short_ma=50, def_ma=60, def_freq="M", vol_cap=0.45)
wdf = build_weights(bars, FINAL).loc[START:]
g=(hs>hs.rolling(250).mean()).astype(float); wdf[CHX]=wdf[CHX]*g
rest=(1.0-wdf[CHX]).clip(lower=0); dcols=[DIV,GOLD,BOND]; cur=wdf[dcols].sum(axis=1)
for c in dcols: wdf[c]=(wdf[c]/cur.replace(0,np.nan)).fillna(0)*rest
res = run_backtest(sub, wdf, config=cfg_bt); nav=res.nav_net
def cagr(nav, a, b):
    s = nav.loc[a:b]; yrs=(s.index[-1]-s.index[0]).days/365.25
    return (s.iloc[-1]/s.iloc[0])**(1/yrs)-1
def st(a,b):
    m=compute_nav_metrics(nav.loc[a:b], res.turnover_daily.loc[a:b]); return f"{m['cagr']*100:+.2f}%/Sh{m['sharpe']:.2f}/DD{m['max_drawdown']*100:.1f}%"
print("full  ", st(START,"2026-12-11"))
print("ex2025", st(START,"2024-12-31"), " <- 2014-2024")
print("ex2015&25: 2016-2024", st("2016-01-01","2024-12-31"))
print("ex2025 OOS 2022-2024", st("2022-01-01","2024-12-31"))
print("2022-2026", st("2022-01-01","2026-12-11"))
# skip best trades: remove returns on the top-N best days
r = nav.pct_change().fillna(0)
for n in [5,10,20]:
    rr = r.copy(); top = rr.nlargest(n).index; rr.loc[top]=0
    n2=(1+rr).cumprod(); m=compute_nav_metrics(n2); print(f"skip top{n} days: cagr {m['cagr']*100:+.2f}% Sh {m['sharpe']:.2f}")
# skip the 2 biggest winning trades by zeroing their windows
ct = sorted(res.closed_trades, key=lambda c: c.pnl, reverse=True)[:3]
for c in ct:
    print("  big trade", c.symbol, c.entry_date.date(), "->", c.exit_date.date(), f"{c.return_pct*100:+.1f}% pnl {c.pnl:.0f}")
# monthly stats
mo = nav.resample("ME").last().pct_change().dropna()
print("months", len(mo), "win rate", f"{(mo>0).mean()*100:.1f}%", "best", f"{mo.max()*100:+.1f}%", "worst", f"{mo.min()*100:+.1f}%")
print("SE(Sharpe) approx", round(np.sqrt((1+0.5*1.10**2)/((nav.index[-1]-nav.index[0]).days/365.25)),2))
