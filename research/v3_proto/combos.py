import sys, itertools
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
    g = (hs > hs.rolling(ma).mean()).astype(float)
    w = wdf.copy(); w[CHX] = w[CHX]*g
    rest = (1.0-w[CHX]).clip(lower=0); dcols=[DIV,GOLD,BOND]; cur=w[dcols].sum(axis=1)
    for c in dcols: w[c] = (w[c]/cur.replace(0,np.nan)).fillna(0)*rest
    return w
P={"full":(START,"2026-12-11"),"is":(START,"2021-12-31"),"oos":("2022-01-01","2026-12-11"),"1826":("2018-01-01","2026-12-11")}
rows=[]
for ens in [True, False]:
    for gma in [200, 250]:
        for dma in [60, 120]:
            for vc in [0.45, 0.55]:
                cfg = Cfg(ensemble=ens, long_ma=450, short_ma=50, def_ma=dma, def_freq="M", vol_cap=vc)
                wdf = with_gate(build_weights(bars,cfg).loc[START:], gma)
                res = run_backtest(sub,wdf,config=cfg_bt); nav=res.nav_net
                m={p:compute_nav_metrics(nav.loc[s:e],res.turnover_daily.loc[s:e]) for p,(s,e) in P.items()}
                rows.append(dict(ens=ens,gate=gma,def_ma=dma,vc=vc,
                    full=m["full"]["cagr"],is_=m["is"]["cagr"],oos=m["oos"]["cagr"],
                    full_sh=m["full"]["sharpe"],is_sh=m["is"]["sharpe"],oos_sh=m["oos"]["sharpe"],
                    dd=m["full"]["max_drawdown"],is_dd=m["is"]["max_drawdown"],oos_dd=m["oos"]["max_drawdown"]))
df=pd.DataFrame(rows).sort_values("is_sh",ascending=False)
print(df.round(4).to_string(index=False))
df.to_csv(ROOT/"research/v3_proto/combos.csv",index=False)
print("\n--- sorted by OOS sharpe (diagnostic only) ---")
print(df.sort_values("oos_sh",ascending=False).head(6).round(4).to_string(index=False))
