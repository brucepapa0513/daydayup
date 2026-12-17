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
def with_gate(wdf, ma):
    g=(hs>hs.rolling(ma).mean()).astype(float); w=wdf.copy(); w[CHX]=w[CHX]*g
    rest=(1.0-w[CHX]).clip(lower=0); dcols=[DIV,GOLD,BOND]; cur=w[dcols].sum(axis=1)
    for c in dcols: w[c]=(w[c]/cur.replace(0,np.nan)).fillna(0)*rest
    return w
FINAL = Cfg(ensemble=True, long_ma=450, short_ma=50, def_ma=60, def_freq="M", vol_cap=0.45)
GMA=250
P={"full":(START,"2026-12-11"),"is":(START,"2021-12-31"),"oos":("2022-01-01","2026-12-11"),"1826":("2018-01-01","2026-12-11")}
wdf = with_gate(build_weights(bars,FINAL).loc[START:], GMA)
res = run_backtest(sub,wdf,config=cfg_bt); nav=res.nav_net; navg=res.nav_gross
print("== FINAL ensemble+gate250+def60+vc45 ==")
for p,(s,e) in P.items():
    m=compute_nav_metrics(nav.loc[s:e],res.turnover_daily.loc[s:e]); g=compute_nav_metrics(navg.loc[s:e],res.turnover_daily.loc[s:e])
    print(f"  {p:5s} net cagr {m['cagr']*100:+6.2f}% Sh {m['sharpe']:.2f} DD {m['max_drawdown']*100:6.1f}% | gross {g['cagr']*100:+6.2f}% Sh {g['sharpe']:.2f} | TO {m['annual_turnover']*100:.0f}%")
yr = nav.resample("YE").last().pct_change()
print("  yearly:", {int(k.year): round(v*100,2) for k,v in yr.items()})
dd = nav/nav.cummax()-1
print("  maxDD", f"{dd.min()*100:.2f}%", "peak", nav.loc[:dd.idxmin()].idxmax().date(), "trough", dd.idxmin().date())
print("  avg w:", {c: round(float(wdf[c].mean()),3) for c in [CHX,DIV,GOLD,BOND]})
print("  exposure by yr:", {int(k): round(v,2) for k,v in wdf[CHX].groupby(wdf.index.year).mean().items()})
print("  defensive days: div", int((wdf[DIV]>0.01).sum()), "gold", int((wdf[GOLD]>0.01).sum()), "bond", int((wdf[BOND]>0.01).sum()))
print("  trades:", len(res.trades), "closed:", len(res.closed_trades))
# MA neighborhood with final settings
print("\n== MA neighborhood (final settings) ==")
rows=[]
for lm in [300,330,400,450,500]:
    for sm in [40,50,60]:
        c=Cfg(ensemble=False,long_ma=lm,short_ma=sm,def_ma=60,def_freq="M",vol_cap=0.45)
        w=with_gate(build_weights(bars,c).loc[START:],GMA); r=run_backtest(sub,w,config=cfg_bt)
        m={p:compute_nav_metrics(r.nav_net.loc[s:e],r.turnover_daily.loc[s:e]) for p,(s,e) in P.items()}
        rows.append(dict(lm=lm,sm=sm,full=m["full"]["cagr"],is_=m["is"]["cagr"],oos=m["oos"]["cagr"],dd=m["full"]["max_drawdown"],sh=m["full"]["sharpe"]))
        print(f"  MA{lm}/{sm}: full {m['full']['cagr']*100:+6.2f}% Sh{m['full']['sharpe']:.2f} DD{m['full']['max_drawdown']*100:6.1f}% | IS {m['is']['cagr']*100:+6.2f}% | OOS {m['oos']['cagr']*100:+6.2f}% Sh{m['oos']['sharpe']:.2f}")
df=pd.DataFrame(rows); print("  median full", f"{df.full.median()*100:+.2f}%", "min", f"{df.full.min()*100:+.2f}%", "| median OOS", f"{df.oos.median()*100:+.2f}%", "min", f"{df.oos.min()*100:+.2f}%")
# attribution: defense variants
print("\n== defense attribution ==")
for name, kw in [("bond_only", dict(def_mode="div50")),]:
    pass
# cash-only defense: set def_ma huge so never eligible -> bond only
for name, c in [("bond_only", Cfg(ensemble=True,def_ma=100000,def_freq="M",vol_cap=0.45)),
                ("div_only", Cfg(ensemble=True,def_ma=60,def_freq="M",vol_cap=0.45))]:
    w=with_gate(build_weights(bars,c).loc[START:],GMA)
    if name=="div_only":
        w2=w.copy(); w2[GOLD]=0; w2[BOND]=w2[BOND]+w[GOLD]; w=w2
    r=run_backtest(sub,w,config=cfg_bt); m=compute_nav_metrics(r.nav_net,r.turnover_daily)
    print(f"  {name}: full {m['cagr']*100:+.2f}% Sh {m['sharpe']:.2f} DD {m['max_drawdown']*100:.1f}%")
# cost sensitivity
print("\n== cost ==")
for bps in [10,20,30,50]:
    c2=BacktestConfig(execution="next_open",commission_bps=bps/2,slippage_bps=bps/2,rebalance_threshold=0.01,rebalance_on_signal_change_only=True,cash_rate_annual=0.02)
    r2=run_backtest(sub,wdf,config=c2); m2=compute_nav_metrics(r2.nav_net,r2.turnover_daily)
    print(f"  {bps}bps: full {m2['cagr']*100:+.2f}% Sh {m2['sharpe']:.2f} DD {m2['max_drawdown']*100:.1f}%")
# benchmarks
print("\n== benchmarks ==")
for name, series in [("159915 B&H", be["chx"]["close"]), ("510880 B&H", be["div"]["close"]), ("518880 B&H", be["gold"]["close"]), ("510300 B&H", be["hs300"]["close"])]:
    s=series.loc[START:]; n=s/s.iloc[0]
    m=compute_nav_metrics(n)
    for p,(a,b) in P.items():
        pass
    print(f"  {name}: full {m['cagr']*100:+.2f}% Sh {m['sharpe']:.2f} DD {m['max_drawdown']*100:.1f}%")
# causality truncation
print("\n== causality ==")
import importlib.util
spec=importlib.util.spec_from_file_location("v2m", ROOT/"experiments/20261215_chinext_dividend_barbell_v2_14y/run.py")
v2=importlib.util.module_from_spec(spec); sys.modules["v2m"]=v2; spec.loader.exec_module(v2)
idx_c = be["idx"]["close"].reindex(dates).ffill()
tr = idx_c.loc[:"2021-12-31"]
p = v2.BarbellV2Params(chx_long_ma=450, chx_short_ma=50)
w_full = v2._compute_chx_weights(idx_c, p, True)[0]
w_tr = v2._compute_chx_weights(tr, p, True)[0]
d=(w_full.reindex(tr.index)-w_tr).abs()
print("  max diff", float(d.max()), "days differing", int((d>1e-9).sum()), "of", len(d))
