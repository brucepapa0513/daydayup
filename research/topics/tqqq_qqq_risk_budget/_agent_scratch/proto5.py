"""v5: regime + vol budget + DD throttle with cycle reset. Compact output."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, ma_long=200, ma_short=50, buf=0.0, mom_long=0,
          vol_target=0.40, vol_win=60, vol_floor=0.30, vol_cap=1.0,
          dd_soft=-0.08, dd_hard=-0.12, soft_scale=0.5,
          crash_ret=-0.15, crash_win=5, crash_scale=0.0,
          qqq_fill=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    rets = close.pct_change().fillna(0.0).to_numpy()
    maL = close[QQQ].rolling(ma_long).mean().to_numpy()
    maS = close[QQQ].rolling(ma_short).mean().to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)
    qret = pd.Series(qqq).pct_change().to_numpy()

    n = len(idx)
    w = np.zeros((n, 3))
    warm_i = max(ma_long, ma_short, vol_win, crash_win, mom_long) + 3
    bull = False
    nav = 1.0
    peak = 1.0
    started = False
    brake = 0
    cur = np.array([0.0, 0.0, 1.0])
    stats = {"bull_days": 0, "flat_days": 0, "resets": 0, "regime_switches": 0}

    for i in range(n):
        if i > 0:
            nav *= 1.0 + float(np.dot(cur, rets[i]))
        warm = i >= warm_i
        if warm and not started:
            started = True
            peak = nav
        dd = nav / peak - 1.0 if started else 0.0

        target = np.array([0.0, 0.0, 1.0])
        if warm:
            px = qqq[i]
            hl = maL[i] * (1.0 + (buf if not bull else -buf))
            new_bull = px > hl and maS[i] > maL[i]
            if mom_long and new_bull:
                new_bull = px > qqq[i - mom_long]
            stay_bull = bull and px > maL[i] * (1.0 - buf) and maS[i] > maL[i] * (1.0 - buf)
            regime = new_bull or stay_bull
            if regime != bull:
                stats["regime_switches"] += 1
                if regime:  # fresh bull cycle -> reset risk budget
                    peak = nav
                    brake = 0
                    stats["resets"] += 1
            bull = regime

            # drawdown throttle
            if dd <= dd_hard:
                brake = 2
            elif dd <= dd_soft and brake == 0:
                brake = 1
            if brake and nav >= peak:
                brake = 0

            if bull and brake < 2:
                expo = 1.0
                v = tqvol[i]
                if np.isfinite(v) and v > 1e-6:
                    expo = float(np.clip(vol_target / v, vol_floor, vol_cap))
                if brake == 1:
                    expo *= soft_scale
                if crash_win and i >= crash_win:
                    r = px / qqq[i - crash_win] - 1.0
                    if r < crash_ret:
                        expo *= crash_scale
                target = np.array([expo, 0.0, 1.0 - expo])
                if qqq_fill > 0 and expo < qqq_fill:
                    target = np.array([expo, qqq_fill - expo, 1.0 - qqq_fill])
            if bull:
                stats["bull_days"] += 1
            if brake == 2:
                stats["flat_days"] += 1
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
    print(f"    switches {sw} avg_exp {w[TQQQ].mean():.2f} bull% {stats['bull_days']/max(len(w),1)*100:.0f} flat% {stats['flat_days']/max(len(w),1)*100:.0f} maxDD {dd.min()*100:.1f}% {pk.date()}->{tr.date()}")
    return r


def main():
    bars, bench = load_dev()
    cases = [
        ("A vt40 brake default", dict()),
        ("B no brake", dict(dd_soft=-0.99, dd_hard=-0.99)),
        ("C vt55", dict(vol_target=0.55)),
        ("D vt55 nobrake", dict(vol_target=0.55, dd_soft=-0.99, dd_hard=-0.99)),
        ("E vt45 brake-6/-10", dict(vol_target=0.45, dd_soft=-0.06, dd_hard=-0.10)),
        ("F vt40 soft.5 hard0", dict(soft_scale=0.0)),
        ("G vt40 crash", dict(crash_scale=0.0)),
        ("H vt40 qqqfill", dict(qqq_fill=0.3)),
        ("I vt40 buf2%", dict(buf=0.02)),
        ("J vt60", dict(vol_target=0.60)),
        ("K vt70", dict(vol_target=0.70)),
    ]
    for label, kw in cases:
        w, st = build(bars, **kw)
        report(label, w, st, bars, bench)


if __name__ == "__main__":
    main()
