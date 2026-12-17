"""v16: trailing-stop core + momentum regime filters."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build4(bars, base=0.5, stop=0.22, tw=20, ew=10, regime_ma=200, mom_long=0, mom_buf=0.0,
           entry_mom=0, entry_mom_buf=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    roll_hi = pd.Series(tq).rolling(tw).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(ew).max().shift(1).to_numpy()
    ma = close[QQQ].rolling(regime_ma).mean().to_numpy()
    n=len(idx); w=np.zeros((n,3)); warm=max(tw,ew,regime_ma,mom_long,entry_mom)+3
    long=False; cur=np.array([0.,0.,1.]); ev=[]
    for i in range(n):
        if i<warm: w[i]=cur; continue
        reg = qqq[i] > ma[i]
        mom_ok = (qqq[i]/qqq[i-mom_long]-1.0) > mom_buf if mom_long else True
        if long:
            if tq[i] < roll_hi[i]*(1-stop) or not reg or not mom_ok:
                long=False; ev.append((idx[i],"exit"))
        elif reg and mom_ok and tq[i] > entry_hi[i]:
            if entry_mom:
                em = qqq[i]/qqq[i-entry_mom]-1.0
                if em <= entry_mom_buf:
                    w[i]=cur; continue
            long=True; ev.append((idx[i],"entry"))
        cur = np.array([base,0.,1.-base]) if long else np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for base in (0.5,0.6,0.7):
        for ml,mb in ((0,0),(252,0.0),(252,0.03),(126,0.0),(189,0.02)):
            w,ev=build4(bars,base=base,mom_long=ml,mom_buf=mb)
            s=stat(w,bars,bench); s.update(base=base,ml=ml,mb=mb,em=0,nev=len(ev)); rows.append(s)
    for base in (0.6,0.7):
        for em,eb in ((20,0.02),(63,0.03),(63,0.06),(126,0.05)):
            w,ev=build4(bars,base=base,entry_mom=em,entry_mom_buf=eb)
            s=stat(w,bars,bench); s.update(base=base,ml=0,mb=0,em=f"{em}/{eb}",nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows)
    cols=["base","ml","mb","em","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df[(df.dd>-0.26)].sort_values("cagr",ascending=False)[cols].head(18).to_string(index=False))
        print("\ntop cagr:")
        print(df.sort_values("cagr",ascending=False)[cols].head(8).to_string(index=False))
main()
