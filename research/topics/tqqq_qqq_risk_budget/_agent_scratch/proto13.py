"""v13: rolling-high trailing stop on TQQQ (Donchian) + breakout re-entry."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build(bars, base=0.7, stop=0.15, trail_win=60, entry_win=20, regime_ma=0,
          vol_target=None, vol_win=20):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(trail_win).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(entry_win).max().shift(1).to_numpy()
    ma = close[QQQ].rolling(regime_ma).mean().to_numpy() if regime_ma else None
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy()*np.sqrt(252)
    n=len(idx); w=np.zeros((n,3)); warm=max(trail_win,entry_win,vol_win,regime_ma)+3
    long=False; cur=np.array([0.,0.,1.]); ev=[]
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg = (qqq[i] > ma[i]) if ma is not None else True
        if long:
            if tq[i] < roll_hi[i]*(1-stop) or not reg:
                long=False; ev.append((idx[i],"exit"))
        else:
            if reg and tq[i] > entry_hi[i]:
                long=True; ev.append((idx[i],"entry"))
        if long:
            e=base
            if vol_target and np.isfinite(vol[i]) and vol[i]>1e-6:
                e=min(e,float(np.clip(vol_target/vol[i],0.25,1.0)))
            cur=np.array([e,0.,1.-e])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for base in (0.5,0.65,0.8,1.0):
        for stop in (0.12,0.15,0.18,0.22):
            for tw,ew in ((60,20),(120,20),(120,50),(20,10)):
                for rm in (0,200):
                    w,ev=build(bars,base=base,stop=stop,trail_win=tw,entry_win=ew,regime_ma=rm)
                    s=stat(w,bars,bench); s.update(base=base,stop=stop,tw=tw,ew=ew,rm=rm,nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows)
    cols=["base","stop","tw","ew","rm","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print("=== DD > -25% ===")
        print(df[(df.dd>-0.25)].sort_values("cagr",ascending=False)[cols].head(15).to_string(index=False))
        print("\n=== best CAGR ===")
        print(df.sort_values("cagr",ascending=False)[cols].head(12).to_string(index=False))
main()
