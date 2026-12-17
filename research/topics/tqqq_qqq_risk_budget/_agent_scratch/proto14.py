"""v14: refine TQQQ trailing-stop momentum family + vol scaling."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build2(bars, base=0.55, stop=0.22, trail_win=20, entry_win=10, regime_ma=200,
           vol_target=None, vol_win=20, vol_floor=0.3, cooldown=0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(trail_win).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(entry_win).max().shift(1).to_numpy()
    ma = close[QQQ].rolling(regime_ma).mean().to_numpy()
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy()*np.sqrt(252)
    n=len(idx); w=np.zeros((n,3)); warm=max(trail_win,entry_win,vol_win,regime_ma)+3
    long=False; cur=np.array([0.,0.,1.]); until=-1; ev=[]
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg = qqq[i] > ma[i]
        if long:
            if tq[i] < roll_hi[i]*(1-stop) or not reg:
                long=False; until=i+cooldown; ev.append((idx[i],"exit"))
        elif i>=until and reg and tq[i] > entry_hi[i]:
            long=True; ev.append((idx[i],"entry"))
        if long:
            e=base
            if vol_target and np.isfinite(vol[i]) and vol[i]>1e-6:
                e=min(e,float(np.clip(vol_target/vol[i],vol_floor,1.0)))
            cur=np.array([e,0.,1.-e])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for base in (0.4,0.45,0.5,0.55,0.6):
        for stop in (0.18,0.20,0.22,0.25,0.28):
            for tw,ew in ((20,10),(30,10),(20,5)):
                w,ev=build2(bars,base=base,stop=stop,trail_win=tw,entry_win=ew)
                s=stat(w,bars,bench); s.update(base=base,stop=stop,tw=tw,ew=ew,vt=None,nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows)
    cols=["base","stop","tw","ew","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print("=== DD > -22% ===")
        print(df[(df.dd>-0.22)].sort_values("cagr",ascending=False)[cols].to_string(index=False))
        print("\n=== DD > -26% ===")
        print(df[(df.dd>-0.26)].sort_values("cagr",ascending=False)[cols].head(15).to_string(index=False))
main()
