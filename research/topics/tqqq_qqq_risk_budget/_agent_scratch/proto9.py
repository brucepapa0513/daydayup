"""v9: base TQQQ risk budget + fast crash detector + slow re-entry confirmation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, base=0.65, ma_reg=200, crash_ret=-0.045, crash_win=3,
          reentry_high=20, reentry_ma=50, cooldown=3, vol_target=None,
          vol_win=20, vol_floor=0.4, vol_cap=1.0, scale_after_crash=1.0,
          decay_days=0, ma_reg_exit_buf=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    maR = close[QQQ].rolling(ma_reg).mean().to_numpy()
    maRe = close[QQQ].rolling(reentry_ma).mean().to_numpy()
    hi = pd.Series(qqq).rolling(reentry_high).max().shift(1).to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    warm = max(ma_reg, reentry_ma, reentry_high, crash_win, vol_win) + 3
    risky = True      # currently allowed to hold risk
    crash_until = -1
    cd_until = -1
    scale = 1.0
    events = []
    cur = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        if i < warm:
            w[i] = cur
            continue
        px = qqq[i]
        regime = px > maR[i] * (1.0 - ma_reg_exit_buf)
        if risky:
            # crash detector on QQQ short-horizon return
            r = px / qqq[i - crash_win] - 1.0
            if r < crash_ret:
                risky = False
                crash_until = i + cooldown
                scale = scale_after_crash
                events.append((idx[i], f"crash {r:.2%}"))
            elif not regime:
                risky = False
                crash_until = i + cooldown
                events.append((idx[i], "regime break"))
        else:
            if i >= crash_until and px > hi[i] and px > maRe[i] and regime:
                risky = True
                events.append((idx[i], "reentry"))
        if risky:
            expo = base * scale
            if decay_days and scale < 1.0:
                scale = min(1.0, scale * (1.0 + 1.0 / decay_days))
            if vol_target and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6:
                expo = min(expo, float(np.clip(vol_target / tqvol[i], vol_floor, vol_cap)))
            cur = np.array([expo, 0.0, 1.0 - expo])
        else:
            cur = np.array([0.0, 0.0, 1.0])
        w[i] = cur
    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), events


def report(label, w, ev, bars, bench):
    r = run(w, bars, bench, label)
    net = r["net"]
    dd = net / net.cummax() - 1.0
    tr = dd.idxmin()
    pk = net.loc[:tr].idxmax()
    d = (w - w.shift(1)).abs().sum(axis=1)
    sw = int((d > 0.05).sum())
    print(f"    switches {sw} maxDD {dd.min()*100:.1f}% {pk.date()}->{tr.date()} ev {len(ev)}")
    return r


def main():
    bars, bench = load_dev()
    cases = [
        ("A base65 crash4.5%", dict()),
        ("B base80 crash4.5%", dict(base=0.80)),
        ("C base100 crash4.5%", dict(base=1.0)),
        ("D base65 crash6%", dict(crash_ret=-0.06)),
        ("E base65 crash3%", dict(crash_ret=-0.03)),
        ("F base65 crash5d6%", dict(crash_ret=-0.06, crash_win=5)),
        ("G base65 reentry50", dict(reentry_high=50)),
        ("H base65 cooldown10", dict(cooldown=10)),
        ("I base65 scale.5", dict(scale_after_crash=0.5, decay_days=40)),
        ("J base80 vt70", dict(base=0.80, vol_target=0.70)),
        ("K base100 vt60", dict(base=1.0, vol_target=0.60)),
    ]
    for label, kw in cases:
        w, ev = build(bars, **kw)
        report(label, w, ev, bars, bench)
        print("    ev:", "; ".join(f"{d.date()}:{s}" for d, s in ev[:14]))


if __name__ == "__main__":
    main()
