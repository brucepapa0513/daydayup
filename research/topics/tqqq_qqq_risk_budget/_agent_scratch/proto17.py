"""v17: two-gear model — TQQQ momentum sleeve with QQQ fallback sleeve."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build5(bars, tq_w=0.6, qq_w=0.5, stop=0.22, tw=20, ew=10, regime_ma=200,
           qqq_ma=100, qqq_stop=0.0, qw_trail=0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(tw).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(ew).max().shift(1).to_numpy()
    qma = close[QQQ].rolling(qqq_ma).mean().to_numpy()
    ma200 = close[QQQ].rolling(regime_ma).mean().to_numpy()
    n=len(idx); w=np.zeros((n,3)); warm=max(tw,ew,regime_ma,qqq_ma)+3
    tq_on=False; cur=np.array([0.,0.,1.]); ev=[]
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg200 = qqq[i] > ma200[i]
        if tq_on:
            if tq[i] < roll_hi[i]*(1-stop) or not reg200:
                tq_on=False; ev.append((idx[i],"tq_off"))
        elif reg200 and tq[i] > entry_hi[i]:
            tq_on=True; ev.append((idx[i],"tq_on"))
        if tq_on:
            cur=np.array([tq_w,0.,1.-tq_w])
        elif reg200 and qqq[i] > qma[i]:
            cur=np.array([0.,qq_w,1.-qq_w])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for tw_,qw_ in ((0.6,0),(0.6,0.3),(0.6,0.45),(0.6,0.6),(0.7,0.4),(0.5,0.5),(0.5,0.35)):
        for qma in (50,100,200):
            w,ev=build5(bars,tq_w=tw_,qq_w=qw_,qqq_ma=qma)
            s=stat(w,bars,bench); s.update(tw=tw_,qw=qw_,qma=qma,nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows)
    cols=["tw","qw","qma","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df.sort_values("dd",ascending=False)[cols].to_string(index=False))
main()
