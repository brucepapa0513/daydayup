"""Prototype exploration — dev only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run, VAL, START  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def make_weights(bars, fn):
    dates = bars[QQQ].index
    w = pd.DataFrame(0.0, index=dates, columns=[TQQQ, QQQ, BIL])
    return w, dates


def generic(bars, ma_fast=50, ma_slow=200, vol_win=20, target_vol=0.55,
            vol_floor=0.0, gear2_mid=0.0, dd_brake=None, mom_win=0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ]
    tq = close[TQQQ]
    ma_f = qqq.rolling(ma_fast).mean()
    ma_s = qqq.rolling(ma_slow).mean()
    slope = ma_s - ma_s.shift(20)
    ret = tq.pct_change()
    vol = ret.rolling(vol_win).std() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    cur = np.array([0.0, 0.0, 1.0])  # 0 TQQQ, 1 QQQ, 2 BIL
    equity = 1.0
    peak = 1.0
    brake_until = -1
    # simple daily mark-to-market using close (for brake state only; approximate)
    for i in range(n):
        dt = idx[i]
        if i < max(ma_slow, vol_win) + 5:
            w[i] = cur
            continue
        up = qqq.iloc[i] > ma_s.iloc[i]
        fast_up = qqq.iloc[i] > ma_f.iloc[i]
        rising = slope.iloc[i] > 0
        v = vol.iloc[i]
        expo = 1.0
        if target_vol and np.isfinite(v) and v > 1e-6:
            expo = min(1.0, max(vol_floor, target_vol / v))

        # gear decision
        if up and fast_up and rising:
            gear = np.array([expo, 0.0, 1.0 - expo])
        elif up and rising:
            g2 = gear2_mid if gear2_mid > 0 else expo * 0.5
            gear = np.array([0.0, g2, 1.0 - g2])
        elif up:
            gear = np.array([0.0, 0.0, 1.0])
        else:
            gear = np.array([0.0, 0.0, 1.0])

        if dd_brake is not None:
            equity *= (1.0 + float(np.dot(w[i - 1] if i > 0 else cur, [tq.iloc[i]/tq.iloc[i-1]-1 if i>0 else 0,
                                                                     qqq.iloc[i]/qqq.iloc[i-1]-1 if i>0 else 0,
                                                                     close[BIL].iloc[i]/close[BIL].iloc[i-1]-1 if i>0 else 0])))
            peak = max(peak, equity)
            dd = equity / peak - 1.0
            thr = dd_brake.get("thr", -0.12)
            rec = dd_brake.get("resume", -0.05)
            if dd <= thr:
                brake_until = i + int(dd_brake.get("cool", 10))
            if i <= brake_until:
                gear = np.array([0.0, 0.0, 1.0])

        cur = gear
        w[i] = gear

    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL])


def main():
    bars, bench = load_dev()

    # Baseline A: QQQ > MA200 -> TQQQ 100% else BIL
    w = generic(bars, ma_fast=50, ma_slow=200, vol_win=20, target_vol=0.0, gear2_mid=1e-9)
    run(w, bars, bench, "A QQQ>MA200 TQQQ100 else BIL")

    # A2: fast/slow
    for tf, ts in [(20, 100), (50, 100), (50, 150), (50, 200), (100, 200)]:
        w = generic(bars, ma_fast=tf, ma_slow=ts, vol_win=20, target_vol=0.0, gear2_mid=1e-9)
        run(w, bars, bench, f"A2 MA{tf}/{ts} TQQQ100 else BIL")

    # B: vol target
    for tv in [0.45, 0.55, 0.65, 0.75, 0.9]:
        w = generic(bars, ma_fast=50, ma_slow=150, vol_win=20, target_vol=tv, gear2_mid=1e-9)
        run(w, bars, bench, f"B MA50/150 volT{tv:.2f}/20d")

    # C: three gears (strong -> TQQQ, weak -> QQQ)
    for tv in [0.55, 0.7]:
        w = generic(bars, ma_fast=50, ma_slow=150, vol_win=20, target_vol=tv, gear2_mid=0.5)
        run(w, bars, bench, f"C3 MA50/150 volT{tv:.2f} midQQQ0.5")

    # D: drawdown brake
    for thr in [-0.08, -0.10, -0.12, -0.15]:
        w = generic(bars, ma_fast=50, ma_slow=150, vol_win=20, target_vol=0.7, gear2_mid=1e-9,
                    dd_brake={"thr": thr, "cool": 10})
        run(w, bars, bench, f"D MA50/150 volT0.7 brake{thr}")


if __name__ == "__main__":
    main()
