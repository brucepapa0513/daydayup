"""Full-position TQQQ with selectable defensive gear + portfolio drawdown throttle."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "base_weight": 1.00, "regime_ma": 200, "entry_buf": 0.04, "exit_buf": -0.01,
    "crash_drop": 0.08, "crash_window": 4, "crash_cooldown": 5,
    "confirm_days": 1, "mom_window": 252,
    "defense_qqq": 0.0, "defense_buf": 0.0,
    "dd_trigger": 0.30, "dd_recover": 0.15, "defense_ma": 0,
}
TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"

def generate_signals(bars, params=None):
    cfg = dict(DEFAULT_PARAMS)
    if params: cfg.update(params)
    base_w=float(np.clip(float(cfg["base_weight"]),0,1))
    rma=max(20,int(cfg["regime_ma"])); eb=float(cfg["entry_buf"]); xb=float(cfg["exit_buf"])
    cd=float(cfg["crash_drop"]); cw=max(2,int(cfg["crash_window"])); cool=max(0,int(cfg["crash_cooldown"]))
    nd=max(1,int(cfg["confirm_days"])); mw=max(0,int(cfg["mom_window"]))
    dq=float(np.clip(float(cfg["defense_qqq"]),0,1)); dbuf=float(cfg["defense_buf"])
    ddt=float(cfg["dd_trigger"]); ddr=float(cfg["dd_recover"]); dma=max(0,int(cfg["defense_ma"]))
    symbols=list(bars.keys())
    close=pd.DataFrame({s: bars[s]["close"].astype(float) for s in symbols}).sort_index().ffill()
    qq=close[QQQ].to_numpy(float); tq=close[TQQQ].to_numpy(float)
    sma=pd.Series(qq,index=close.index).rolling(rma).mean().to_numpy()
    dsma = pd.Series(qq,index=close.index).rolling(dma).mean().to_numpy() if dma else None
    rets=close.pct_change().fillna(0.0).to_numpy()
    n=len(close); col={s:k for k,s in enumerate(symbols)}
    w=np.zeros((n,len(symbols))); r=np.full((n,len(symbols)),"",dtype=object)
    warm=rma+cw+mw+nd+5
    long_state=False; frozen_until=-1; above_count=0
    nav=1.0; peak=1.0; started=False; throttled=False; cur=np.array([0.,0.,1.])
    for i in range(n):
        if i>0:
            nav *= 1.0 + float(np.dot(cur, rets[i]))
        if i>=warm and not started:
            started=True; peak=nav
        if started and nav>peak: peak=nav
        dd = nav/peak-1.0 if started else 0.0
        if i>=warm:
            crash = i>=cw and (qq[i]/qq[i-cw]-1.0) < -cd
            if crash: frozen_until=i+cool
            above = qq[i] > sma[i]*(1.0+eb)
            below = qq[i] < sma[i]*(1.0-xb)
            mom_ok = (qq[i] > qq[i-mw]) if mw else True
            above_count = above_count+1 if above else 0
            if long_state:
                if below or crash or not mom_ok:
                    long_state=False
                    r[i,col[BIL]]="熔断/破位，降档防守"
            else:
                if above and above_count>=nd and i>frozen_until and mom_ok:
                    long_state=True
                    r[i,col[TQQQ]]=f"QQQ 上穿 MA{rma}×{1+eb:.2f}，满仓 TQQQ"
            # portfolio drawdown throttle (de-risk 3x -> 1x, not to cash)
            if ddt and dd <= -ddt: throttled=True
            if throttled and dd >= -ddr: throttled=False
        target=np.array([0.,0.,1.])
        if long_state:
            if throttled:
                target=np.array([0.0, base_w, 1.0-base_w])
                r[i,col[QQQ]]=r[i,col[QQQ]] or f"组合回撤 {dd*100:.1f}% 触发降档，3倍仓换成1倍仓"
            else:
                target=np.array([base_w,0.,1.0-base_w])
        elif i>=warm and dq>0 and qq[i] > sma[i]*(1.0-dbuf) and i>frozen_until and mom_ok and (dsma is None or qq[i] > dsma[i]):
            target=np.array([0.,dq,1.0-dq])
            r[i,col[QQQ]]=f"防守周期持有 {dq*100:.0f}% QQQ"
        cur=target; w[i]=target
    return {"weights": pd.DataFrame(w,index=close.index,columns=symbols),
            "reasons": pd.DataFrame(r,index=close.index,columns=symbols),
            "indicators": {QQQ:{f"MA{rma}":pd.Series(sma,index=close.index)}},
            "params": {"base_weight":base_w,"regime_ma":rma,"entry_buf":eb,"exit_buf":xb,
                       "crash_drop":cd,"crash_window":cw,"mom_window":mw,
                       "defense_qqq":dq,"dd_trigger":ddt,"dd_recover":ddr,"defense_ma":dma}}
