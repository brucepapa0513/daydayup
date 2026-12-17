"""v19: trend-strength scaled exposure on trailing-stop core."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build7(bars, base=1.0, stop=0.22, tw=20, ew=10, ma=200,
           slope_scale=0.0, mom_scale=0.0, mom_win=126, min_scale=0.3, cap=1.0,
           vol_scale=None, vol_win=20, vol_floor=0.3):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(tw).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(ew).max().shift(1).to_numpy()
    maR = close[QQQ].rolling(ma).mean().to_numpy()
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy()*np.sqrt(252)
    n=len(idx); w=np.zeros((n,3)); warm=max(tw,ew,ma,mom_win)+3
    long=False; cur=np.array([0.,0.,1.])
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg = qqq[i] > maR[i]
        if long:
            if tq[i] < roll_hi[i]*(1-stop) or not reg: long=False
        elif reg and tq[i] > entry_hi[i]:
            long=True
        if long:
            s = 1.0
            if slope_scale and np.isfinite(maR[i]):
                s *= float(np.clip((qqq[i]/maR[i]-1.0)/slope_scale, min_scale, 1.0))
            if mom_scale:
                m = qqq[i]/qqq[i-mom_win]-1.0
                s *= float(np.clip(m/mom_scale, min_scale, 1.0))
            if vol_scale and np.isfinite(vol[i]) and vol[i]>1e-6:
                s *= float(np.clip(vol_scale/vol[i], vol_floor, 1.0))
            e = min(cap, base*s)
            cur=np.array([e,0.,1.-e])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), []

def main():
    bars, bench = load_dev()
    cases={}
    for sl in (0.0, 0.05, 0.10, 0.20):
        cases[f"slope{sl}"]=dict(slope_scale=sl)
    for ms in (0.10, 0.20, 0.35):
        cases[f"mom{ms}"]=dict(mom_scale=ms)
    for vs in (0.45, 0.6):
        cases[f"vol{vs}"]=dict(vol_scale=vs)
    cases["slope.1+mom.2"]=dict(slope_scale=0.1, mom_scale=0.2)
    rows=[]
    for lbl,kw in cases.items():
        w,_=build7(bars,**kw); s=stat(w,bars,bench); s["lbl"]=lbl; rows.append(s)
    df=pd.DataFrame(rows)
    cols=["lbl","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df.sort_values("cagr",ascending=False)[cols].to_string(index=False))
main()
