"""v12: + 12m momentum regime filter. Quick check."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build(bars, base=0.7, mom_long=252, mom_buf=0.0, entry_buf=0.01, exit_buf=0.01,
          crash_ret=-0.05, crash_win=3, re_high=20, cooldown=5, vol_target=None,
          vol_win=20, vol_floor=0.25):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    ma = close[QQQ].rolling(200).mean().to_numpy()
    hi = pd.Series(qqq).rolling(re_high).max().shift(1).to_numpy()
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)
    n = len(idx); w = np.zeros((n,3)); warm = max(200, re_high, crash_win, vol_win, mom_long)+3
    long=False; until=-1; cur=np.array([0.,0.,1.]); ev=[]
    for i in range(n):
        if i < warm:
            w[i]=cur; continue
        px = qqq[i]
        mom_ok = (px / qqq[i-mom_long] - 1.0) > mom_buf if mom_long else True
        if long:
            trig=None
            r = px/qqq[i-crash_win]-1.0
            if r < crash_ret: trig="crash"
            elif px < ma[i]*(1-exit_buf): trig="ma"
            elif not mom_ok: trig="mom"
            if trig:
                long=False; until=i+cooldown; ev.append((idx[i],trig))
        elif i>=until and px>hi[i] and px>ma[i]*(1+entry_buf) and mom_ok:
            long=True; ev.append((idx[i],"entry"))
        if long:
            expo=base
            if vol_target and np.isfinite(vol[i]) and vol[i]>1e-6:
                expo=min(expo,float(np.clip(vol_target/vol[i],vol_floor,1.0)))
            cur=np.array([expo,0.,1.-expo])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), ev

def main():
    bars, bench = load_dev()
    rows=[]
    for base in (0.5,0.65,0.8,1.0):
        for ml,mb in ((0,0.0),(252,0.0),(252,0.02),(252,-0.02),(189,0.0)):
            for vt in (None,0.4):
                w,ev = build(bars,base=base,vol_target=vt,mom_long=ml,mom_buf=mb)
                s=stat(w,bars,bench); s.update(base=base,ml=ml,mb=mb,vt=vt,nev=len(ev)); rows.append(s)
    df=pd.DataFrame(rows)
    cols=["base","ml","mb","vt","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df[(df.dd>-0.30)].sort_values("cagr",ascending=False)[cols].head(20).to_string(index=False))
        print("\nbest by DD<=22%:")
        print(df[(df.dd>-0.225)].sort_values("cagr",ascending=False)[cols].head(10).to_string(index=False))
main()
