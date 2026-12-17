"""v7: TQQQ Donchian breakout entry + trailing stop exit + optional QQQ regime filter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, entry_high=20, stop=0.12, use_regime=True, ma_w=200,
          vol_target=None, vol_win=20, vol_floor=0.3, reentry_cooldown=0,
          stop_from_peak=True, min_hold=0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    tq = close[TQQQ].to_numpy()
    qqq = close[QQQ].to_numpy()
    maL = close[QQQ].rolling(ma_w).mean().to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)
    hi = pd.Series(tq).rolling(entry_high).max().shift(1).to_numpy()

    n = len(idx)
    w = np.zeros((n, 3))
    warm_i = max(ma_w if use_regime else 0, entry_high, vol_win) + 3
    held = False
    entry_i = -1
    peak_since_entry = 0.0
    cooldown = 0
    exits = []
    cur = np.array([0.0, 0.0, 1.0])

    for i in range(n):
        target = np.array([0.0, 0.0, 1.0])
        if i >= warm_i:
            regime_ok = (qqq[i] > maL[i]) if use_regime else True
            if held:
                peak_since_entry = max(peak_since_entry, tq[i])
                ref = peak_since_entry if stop_from_peak else tq[entry_i]
                stopped = tq[i] < ref * (1.0 - stop)
                regime_break = use_regime and qqq[i] < maL[i]
                if i - entry_i >= min_hold and (stopped or regime_break):
                    held = False
                    cooldown = reentry_cooldown
                    exits.append((idx[i], f"{'stop' if stopped else 'regime'} {tq[i]/ref-1:.2%}"))
            else:
                if cooldown > 0:
                    cooldown -= 1
                elif regime_ok and tq[i] > hi[i]:
                    held = True
                    entry_i = i
                    peak_since_entry = tq[i]

        if held:
            expo = 1.0
            if vol_target and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6:
                expo = float(np.clip(vol_target / tqvol[i], vol_floor, 1.0))
            target = np.array([expo, 0.0, 1.0 - expo])
        cur = target
        w[i] = target

    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), exits


def report(label, w, exits, bars, bench):
    r = run(w, bars, bench, label)
    net = r["net"]
    dd = net / net.cummax() - 1.0
    tr = dd.idxmin()
    pk = net.loc[:tr].idxmax()
    d = (w - w.shift(1)).abs().sum(axis=1)
    sw = int((d > 0.05).sum())
    in_mkt = float((w[TQQQ] > 0.01).mean())
    print(f"    switches {sw} in_mkt {in_mkt*100:.0f}% maxDD {dd.min()*100:.1f}% {pk.date()}->{tr.date()} exits {len(exits)}")
    return r


def main():
    bars, bench = load_dev()
    cases = [
        ("A don20 stop12 regime200", dict()),
        ("B don20 stop15 regime200", dict(stop=0.15)),
        ("C don20 stop10 regime200", dict(stop=0.10)),
        ("D don50 stop12 regime200", dict(entry_high=50)),
        ("E don100 stop15 regime200", dict(entry_high=100, stop=0.15)),
        ("F don20 stop12 no regime", dict(use_regime=False)),
        ("G don50 stop15 no regime", dict(entry_high=50, stop=0.15, use_regime=False)),
        ("H don20 stop12 regime100", dict(ma_w=100, stop=0.12)),
        ("I don20 stop12 vt60", dict(vol_target=0.60)),
        ("J don20 stop12 vt50", dict(vol_target=0.50)),
        ("K don50 stop18 regime200", dict(entry_high=50, stop=0.18)),
    ]
    for label, kw in cases:
        w, ex = build(bars, **kw)
        report(label, w, ex, bars, bench)
        print("    exits:", "; ".join(f"{d.date()}:{s}" for d, s in ex[:12]))


if __name__ == "__main__":
    main()
