"""v18: mechanism tests on the trailing-stop core (base 0.6)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run
from proto11 import stat

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def build6(bars, base=0.6, stop=0.22, tw=20, ew=10, ma=200,
           vol_gate=0.0, entry_ma50=False, ramp=0, hold_min=0,
           dd_tighten=0.0, dd_tight_stop=0.14, dd_tight_scale=0.5):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy(); qqq = close[QQQ].to_numpy()
    rets = close.pct_change().fillna(0.0).to_numpy()
    roll_hi = pd.Series(tq).rolling(tw).max().to_numpy()
    entry_hi = pd.Series(tq).rolling(ew).max().shift(1).to_numpy()
    maR = close[QQQ].rolling(ma).mean().to_numpy()
    ma50 = close[QQQ].rolling(50).mean().to_numpy()
    vol = close[TQQQ].pct_change().rolling(20).std().to_numpy()*np.sqrt(252)
    n=len(idx); w=np.zeros((n,3)); warm=max(tw,ew,ma,50)+3
    long=False; entry_i=-1; cur=np.array([0.,0.,1.]); nav=1.0; peak=1.0
    for i in range(n):
        if i>0: nav *= 1.0 + float(np.dot(cur, rets[i]))
        if i<warm: w[i]=cur; continue
        peak=max(peak,nav); ddown = nav/peak-1.0
        eff_stop = stop
        scale = 1.0
        if dd_tighten and ddown <= -dd_tighten:
            eff_stop = dd_tight_stop
            scale = dd_tight_scale
        reg = qqq[i] > maR[i]
        if long:
            if tq[i] < roll_hi[i]*(1-eff_stop) or not reg:
                long=False
        elif reg and tq[i] > entry_hi[i]:
            ok = True
            if vol_gate and np.isfinite(vol[i]) and vol[i] > vol_gate: ok = False
            if entry_ma50 and not (qqq[i] > ma50[i]): ok = False
            if ok:
                long=True; entry_i=i
        if long and hold_min and (i-entry_i) < hold_min:
            pass
        if long:
            e = base*scale
            if ramp and (i-entry_i) < ramp:
                e *= 0.5 + 0.5*(i-entry_i)/ramp
            cur=np.array([e,0.,1.-e])
        else:
            cur=np.array([0.,0.,1.])
        w[i]=cur
    return pd.DataFrame(w,index=idx,columns=[TQQQ,QQQ,BIL]), []

def main():
    bars, bench = load_dev()
    cases = {
      "core b.6": dict(),
      "vol_gate .7": dict(vol_gate=0.70),
      "vol_gate .6": dict(vol_gate=0.60),
      "entry ma50": dict(entry_ma50=True),
      "ramp 20": dict(ramp=20),
      "ramp 40": dict(ramp=40),
      "ddtight .10/.14/.5": dict(dd_tighten=0.10),
      "ddtight .08/.12/.4": dict(dd_tighten=0.08, dd_tight_stop=0.12, dd_tight_scale=0.4),
      "core b.7": dict(base=0.7),
      "b.7 volgate.7": dict(base=0.7, vol_gate=0.7),
      "b.7 ramp40": dict(base=0.7, ramp=40),
      "b.7 ddtight": dict(base=0.7, dd_tighten=0.10, dd_tight_stop=0.14, dd_tight_scale=0.5),
    }
    rows=[]
    for lbl, kw in cases.items():
        w,_ = build6(bars, **kw); s=stat(w,bars,bench); s["lbl"]=lbl; rows.append(s)
    df=pd.DataFrame(rows)
    cols=["lbl","cagr","dd","sh","is_cagr","is_dd","val_cagr","val_sh","val_dd","to","sw","top2"]
    with pd.option_context("display.width",260,"display.float_format",lambda x:f"{x:.3f}"):
        print(df[cols].to_string(index=False))
main()
