import sys
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"research/v3_proto"))
from proto import load_all, build_weights, Cfg, CHX, DIV, GOLD, BOND, NDX
from core import BacktestConfig, run_backtest
from core.report import compute_nav_metrics
bars = load_all(); START="2014-01-01"
be = {k: v.loc[START:].copy() for k,v in bars.items()}
dates = be["chx"].index
sub = {s: be[k].reindex(dates).ffill() for s,k in [(CHX,"chx"),(DIV,"div"),(GOLD,"gold"),(BOND,"bond"),(NDX,"ndx")]}
hs = be["hs300"]["close"].reindex(dates).ffill()
cfg_bt = BacktestConfig(execution="next_open", commission_bps=5, slippage_bps=5, rebalance_threshold=0.01, rebalance_on_signal_change_only=True, cash_rate_annual=0.02)

def with_gate(wdf, ma=200, on=True):
    if not on: return wdf
    g = (hs > hs.rolling(ma).mean()).astype(float)
    w = wdf.copy(); w[CHX] = w[CHX] * g
    rest = (1.0 - w[CHX]).clip(lower=0)
    dcols=[DIV,GOLD,BOND]; cur = w[dcols].sum(axis=1)
    for c in dcols:
        w[c] = (w[c]/cur.replace(0,np.nan)).fillna(0)*rest
    return w

def ev(wdf, periods, cfg=cfg_bt):
    res = run_backtest(sub, wdf, config=cfg); nav=res.nav_net; out={}
    for p,(s,e) in periods.items():
        out[p]=compute_nav_metrics(nav.loc[s:e], res.turnover_daily.loc[s:e])
    return res, out

P = {"full": (START,"2026-12-11"), "is": (START,"2021-12-31"), "oos": ("2022-01-01","2026-12-11"), "1826": ("2018-01-01","2026-12-11")}
BASE = dict(long_ma=450, short_ma=50, def_ma=120, def_freq="M", vol_cap=0.45)

print("=== A. core MA neighborhood (gate200, volcap45, def_ma120/M) ===")
rows=[]
for lm in [300, 330, 400, 450, 500]:
    for sm in [40, 50, 60]:
        wdf = with_gate(build_weights(bars, Cfg(long_ma=lm, short_ma=sm, def_ma=120, def_freq="M", vol_cap=0.45)).loc[START:])
        res, out = ev(wdf, P)
        rows.append(dict(lm=lm, sm=sm, full=out["full"]["cagr"], is_=out["is"]["cagr"], oos=out["oos"]["cagr"],
                         full_sh=out["full"]["sharpe"], oos_sh=out["oos"]["sharpe"], dd=out["full"]["max_drawdown"]))
        print(f"  MA{lm}/{sm}: full {out['full']['cagr']*100:+6.2f}% Sh{out['full']['sharpe']:.2f} DD{out['full']['max_drawdown']*100:6.1f}% | IS {out['is']['cagr']*100:+6.2f}% | OOS {out['oos']['cagr']*100:+6.2f}% Sh{out['oos']['sharpe']:.2f}")
df=pd.DataFrame(rows); df.to_csv(ROOT/"research/v3_proto/val_ma_grid.csv", index=False)
print(f"  neighborhood: full median {df.full.median()*100:+.2f}% min {df.full.min()*100:+.2f}%; OOS median {df.oos.median()*100:+.2f}% min {df.oos.min()*100:+.2f}%")

print("\n=== B. defensive settings / volcap / gate MA ===")
for name, kw, gma in [
    ("def_ma60",  dict(def_ma=60), 200), ("def_ma200", dict(def_ma=200), 200),
    ("def_weekly", dict(def_freq="W"), 200),
    ("volcap_off", dict(vol_cap=0.0), 200), ("volcap55", dict(vol_cap=0.55), 200),
    ("gate_off", dict(), 0), ("gate250", dict(), 250), ("gate150", dict(), 150),
    ("no_guard", dict(use_guard=False), 200),
]:
    cfg = Cfg(**{**BASE, **kw})
    wdf = with_gate(build_weights(bars, cfg).loc[START:], ma=gma, on=(gma>0))
    res, out = ev(wdf, P)
    yr = res.nav_net.resample("YE").last().pct_change()
    print(f"  {name:12s}: full {out['full']['cagr']*100:+6.2f}% Sh{out['full']['sharpe']:.2f} DD{out['full']['max_drawdown']*100:6.1f}% | IS {out['is']['cagr']*100:+6.2f}% | OOS {out['oos']['cagr']*100:+6.2f}% Sh{out['oos']['sharpe']:.2f} DD{out['oos']['max_drawdown']*100:6.1f}% | TO {out['full']['annual_turnover']*100:.0f}%")

print("\n=== C. ensemble core (300/50+400/50+450/50) with gate ===")
cfg = Cfg(**{**BASE, "ensemble": True})
wdf = with_gate(build_weights(bars, cfg).loc[START:])
res, out = ev(wdf, P); yr = res.nav_net.resample("YE").last().pct_change()
print(f"  ens: full {out['full']['cagr']*100:+6.2f}% Sh{out['full']['sharpe']:.2f} DD{out['full']['max_drawdown']*100:6.1f}% | IS {out['is']['cagr']*100:+6.2f}% | OOS {out['oos']['cagr']*100:+6.2f}% Sh{out['oos']['sharpe']:.2f}")
print("  yearly:", {int(k.year): round(v*100,1) for k,v in yr.items()})

print("\n=== D. chosen design detail ===")
wdf = with_gate(build_weights(bars, Cfg(**BASE)).loc[START:])
res, out = ev(wdf, P); nav=res.nav_net
yr = nav.resample("YE").last().pct_change()
print("  yearly net:", {int(k.year): round(v*100,2) for k,v in yr.items()})
print("  avg weights:", {c: round(float(wdf[c].mean()),3) for c in [CHX,DIV,GOLD,BOND]})
print("  exposure by year:", {int(k): round(v,2) for k,v in (wdf[CHX]+wdf[NDX]).groupby(wdf.index.year).mean().items()})
print("  held defensive asset counts:", {"div": int((wdf[DIV]>0.01).sum()), "gold": int((wdf[GOLD]>0.01).sum()), "bond": int((wdf[BOND]>0.01).sum())})
for bps in [10,20,30,50]:
    c2 = BacktestConfig(execution="next_open", commission_bps=bps/2, slippage_bps=bps/2, rebalance_threshold=0.01,
                        rebalance_on_signal_change_only=True, cash_rate_annual=0.02)
    r2 = run_backtest(sub, wdf, config=c2)
    m2 = compute_nav_metrics(r2.nav_net, r2.turnover_daily)
    print(f"  cost {bps}bps: full {m2['cagr']*100:+.2f}% Sh {m2['sharpe']:.2f} DD {m2['max_drawdown']*100:.1f}%")
print("  trades:", len(res.trades), "closed:", len(res.closed_trades))
ct=pd.DataFrame([{"sym":c.symbol,"exit":c.exit_date,"ret":c.return_pct,"pnl":c.pnl} for c in res.closed_trades]).sort_values("pnl",ascending=False)
print("  top5 trades:\n", ct.head(5).to_string(index=False))
