"""v10: fast trend exit (MA/20d-low/crash) + strict slow re-entry; scan."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, base=0.7, exit_ma=50, exit_ma_buf=0.00, crash_ret=-0.05,
          crash_win=3, re_high=50, re_ma=200, re_golden=True, cooldown=5,
          vol_target=None, vol_win=20, vol_floor=0.35, low_exit=0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    maE = close[QQQ].rolling(exit_ma).mean().to_numpy()
    ma200 = close[QQQ].rolling(re_ma).mean().to_numpy()
    ma50 = close[QQQ].rolling(50).mean().to_numpy()
    hi = pd.Series(qqq).rolling(re_high).max().shift(1).to_numpy()
    low = pd.Series(qqq).rolling(low_exit).min().shift(1).to_numpy() if low_exit else None
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    warm = max(exit_ma, re_ma, re_high, crash_win, vol_win, low_exit) + 3
    long = False
    until = -1
    ev = []
    cur = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        if i < warm:
            w[i] = cur
            continue
        px = qqq[i]
        if long:
            r3 = px / qqq[i - crash_win] - 1.0
            trig = None
            if r3 < crash_ret:
                trig = f"crash{r3:.1%}"
            elif px < maE[i] * (1.0 - exit_ma_buf):
                trig = "ma"
            elif low_exit and px < low[i]:
                trig = "low"
            if trig:
                long = False
                until = i + cooldown
                ev.append((idx[i], trig))
        else:
            if i >= until:
                ok = px > hi[i] and px > ma200[i]
                if re_golden:
                    ok = ok and ma50[i] > ma200[i] and px > ma50[i]
                if ok:
                    long = True
                    ev.append((idx[i], "entry"))
        if long:
            expo = base
            if vol_target and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6:
                expo = min(expo, float(np.clip(vol_target / tqvol[i], vol_floor, 1.0)))
            cur = np.array([expo, 0.0, 1.0 - expo])
        else:
            cur = np.array([0.0, 0.0, 1.0])
        w[i] = cur
    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), ev


def report(label, w, ev, bars, bench, quiet=True):
    r = run(w, bars, bench, "__q__" if quiet else label)
    net = r["net"]
    dd = net / net.cummax() - 1.0
    tr = dd.idxmin()
    pk = net.loc[:tr].idxmax()
    d = (w - w.shift(1)).abs().sum(axis=1)
    sw = int((d > 0.05).sum())
    print(f"{label:34s} CAGR {r['all']['net']['cagr']*100:5.1f}% DD {dd.min()*100:6.1f}% ({pk.date()}) IS {r['is']['net']['cagr']*100:5.1f}%/{r['is']['net']['max_drawdown']*100:6.1f}% VAL {r['val']['net']['cagr']*100:5.1f}%/{r['val']['net']['max_drawdown']*100:6.1f}% SH {r['val']['net']['sharpe']:4.2f} TO {r['all']['net']['annual_turnover']*100:4.0f}% sw {sw:3d} top2 {r['top2']*100:2.0f}%")
    return r


def main():
    bars, bench = load_dev()
    for exit_ma in (20, 50, 100):
        for re_high in (20, 50, 100):
            w, ev = build(bars, exit_ma=exit_ma, re_high=re_high)
            report(f"ma{exit_ma} reH{re_high} b.7", w, ev, bars, bench)
    print()
    for base in (0.5, 0.7, 0.85, 1.0):
        w, ev = build(bars, base=base, exit_ma=50, re_high=50)
        report(f"ma50 reH50 base{base}", w, ev, bars, bench)
    print()
    for cr in (-0.04, -0.05, -0.065, -0.08):
        w, ev = build(bars, crash_ret=cr, exit_ma=100, re_high=50)
        report(f"ma100 reH50 crash{cr}", w, ev, bars, bench)


if __name__ == "__main__":
    main()
