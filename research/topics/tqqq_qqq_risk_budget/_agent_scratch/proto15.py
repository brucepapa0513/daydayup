"""v15: dynamic exposure via vol targeting / trend strength on the trailing-stop core."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat
from proto14 import build2

def build3(bars, stop=0.22, tw=20, ew=10, regime_ma=200, vol_target=0.30, vol_win=20,
           vol_floor=0.3, vol_cap=1.0, trend_scale=0.0, base=1.0):
    TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(tw).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(ew).max().shift(1).to_numpy()
    ma = close[QQQ].rolling(regime_ma).mean().to_numpy()
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy()*np.sqrt(252)
    n=len(idx); w=np.zeros((n,3)); warm=max(tw,ew,vol_win,regime_ma)+3
    long=False; cur=np.array([0.,0.,1.]); ev=[]
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg = qqq[i] > ma[i]
        if long:
            if tq[i] < roll_hi[i]*(1-stop) or not reg:
                long=False; ev.append((idx[i],"exit"))
        elif reg and tq[i] > entry_hi[i]:
            long=True; ev.append((idx[i],"entry"))
        if long:
            e=base
            if vol_target and np.isfinite(vol[i]) and vol[i]>1e-6:
                e=min(e,float(np.clip(vol_target/vol[i],vol_floor,vol_cap)))
            if trend_scale and np.isfinite(ma[i]):
                ts = 1.0 + (qqq[i]/ma[i]-1.0)/trend_scale
                e *= float(np.clip(ts,0.4,1.0))
            cur=np.array([e,0.,1.-e])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for vt in (0.25,0.30,0.35,0.45,None):
        for vw in (20,60):
            for ts in (0.0,0.06,0.12):
                w,ev=build3(bars,vol_target=vt,vol_win=vw,trend_scale=ts)
                s=stat(w,bars,bench); s.update(vt=vt,vw=vw,ts=ts,nev=len(ev)); rows.append(s)
    for base in (0.6,0.75,0.9):
        w,ev=build3(bars,vol_target=None,trend_scale=0.0,base=base)
        s=stat(w,bars,bench); s.update(vt=None,vw=0,ts=0.0,base=base,nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows); df["base"]=df.get("base",1.0)
    cols=["base","vt","vw","ts","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df.sort_values("cagr",ascending=False)[cols].to_string(index=False))
main()
