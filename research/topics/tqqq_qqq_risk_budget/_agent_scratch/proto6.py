"""v6: continuous drawdown-linked risk throttle (no resets) + regime + vol budget."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def throttle(dd, levels):
    """Piecewise-linear exposure multiplier from portfolio drawdown."""
    xs = [x for x, _ in levels]
    ys = [y for _, y in levels]
    if dd >= xs[0]:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(levels, levels[1:]):
        if x1 <= dd <= x0:
            t = (dd - x0) / (x1 - x0) if x1 != x0 else 1.0
            return y0 + t * (y1 - y0)
    return ys[-1]


def build(bars, ma_long=200, ma_short=50, buf=0.01, mom_long=0,
          vol_target=0.45, vol_win=60, vol_floor=0.25, vol_cap=1.0,
          dd_levels=((-0.06, 1.0), (-0.12, 0.4), (-0.18, 0.0)),
          qqq_fill=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    rets = close.pct_change().fillna(0.0).to_numpy()
    maL = close[QQQ].rolling(ma_long).mean().to_numpy()
    maS = close[QQQ].rolling(ma_short).mean().to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    warm_i = max(ma_long, ma_short, vol_win, mom_long) + 3
    bull = False
    nav = 1.0
    peak = 1.0
    started = False
    cur = np.array([0.0, 0.0, 1.0])
    stats = {"bull": 0, "exp": 0.0}

    for i in range(n):
        if i > 0:
            nav *= 1.0 + float(np.dot(cur, rets[i]))
        warm = i >= warm_i
        if warm and not started:
            started = True
            peak = nav
        dd = nav / peak - 1.0 if started else 0.0
        if nav > peak:
            peak = nav

        target = np.array([0.0, 0.0, 1.0])
        if warm:
            px = qqq[i]
            if not bull:
                bull = px > maL[i] * (1.0 + buf) and maS[i] > maL[i]
                if bull and mom_long:
                    bull = px > qqq[i - mom_long]
            else:
                bull = px > maL[i] * (1.0 - buf) and maS[i] > maL[i] * (1.0 - buf)
            if bull:
                v = tqvol[i]
                expo = 1.0
                if np.isfinite(v) and v > 1e-6:
                    expo = float(np.clip(vol_target / v, vol_floor, vol_cap))
                expo *= throttle(dd, dd_levels)
                target = np.array([expo, 0.0, 1.0 - expo])
                stats["bull"] += 1
                stats["exp"] += expo
        cur = target
        w[i] = target

    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), stats


def report(label, w, stats, bars, bench):
    r = run(w, bars, bench, label)
    net = r["net"]
    dd = net / net.cummax() - 1.0
    tr = dd.idxmin()
    pk = net.loc[:tr].idxmax()
    d = (w - w.shift(1)).abs().sum(axis=1)
    sw = int((d > 0.05).sum())
    print(f"    switches {sw} avg_exp {w[TQQQ].mean():.2f} maxDD {dd.min()*100:.1f}% {pk.date()}->{tr.date()}")
    return r


def main():
    bars, bench = load_dev()
    cases = [
        ("A vt45 dd1/.4/0 at -.06/-.12/-.18", dict()),
        ("B vt60 same", dict(vol_target=0.60)),
        ("C vt45 tighter -.04/-.08/-.14", dict(dd_levels=((-0.04, 1.0), (-0.08, 0.4), (-0.14, 0.0)))),
        ("D vt45 looser -.08/-.14/-.20", dict(dd_levels=((-0.08, 1.0), (-0.14, 0.4), (-0.20, 0.0)))),
        ("E vt60 dd -.06/-.12/-.20", dict(vol_target=0.60, dd_levels=((-0.06, 1.0), (-0.12, 0.5), (-0.20, 0.0)))),
        ("F vt45 no dd", dict(dd_levels=((-0.99, 1.0),))),
        ("G vt60 no dd", dict(vol_target=0.60, dd_levels=((-0.99, 1.0),))),
        ("H vt45 dd floor.3", dict(dd_levels=((-0.06, 1.0), (-0.12, 0.5), (-0.20, 0.25)))),
    ]
    for label, kw in cases:
        w, st = build(bars, **kw)
        report(label, w, st, bars, bench)


if __name__ == "__main__":
    main()
