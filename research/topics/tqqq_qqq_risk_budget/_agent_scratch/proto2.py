"""Cleaner prototype exploration with switch counting — dev only (<2025-01-01)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def target_series(bars, decide):
    """decide(i, ctx) -> weight vector [TQQQ, QQQ, BIL] on each date."""
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ]
    ma = {w: qqq.rolling(w).mean() for w in (20, 50, 100, 150, 200)}
    ret = close.pct_change()
    vol = {w: ret[TQQQ].rolling(w).std() * np.sqrt(252) for w in (10, 20, 60)}
    n = len(idx)
    w = np.zeros((n, 3))
    w[:] = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        w[i] = decide(i, close, qqq, ma, vol, idx)
    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL])


def count_switches(w):
    d = (w - w.shift(1)).abs().sum(axis=1)
    return int((d > 0.05).sum())


def main():
    bars, bench = load_dev()

    def simple(ma_w=200, mom=0, use_qqq_ma=True):
        def dec(i, close, qqq, ma, vol, idx):
            if i < ma_w + 5:
                return np.array([0.0, 0.0, 1.0])
            up = qqq.iloc[i] > ma[ma_w].iloc[i]
            if mom and i >= mom:
                up = up and qqq.iloc[i] > qqq.iloc[i - mom]
            return np.array([1.0, 0.0, 0.0]) if up else np.array([0.0, 0.0, 1.0])
        return dec

    for ma_w in (100, 150, 200):
        w = target_series(bars, simple(ma_w))
        r = run(w, bars, bench, f"S QQQ>MA{ma_w} TQQQ else BIL")
        print("    switches", count_switches(w))

    # TQQQ own MA
    def tq_ma(ma_w=100):
        def dec(i, close, qqq, ma, vol, idx):
            if i < ma_w + 5:
                return np.array([0.0, 0.0, 1.0])
            tqm = close[TQQQ].rolling(ma_w).mean().iloc[i]
            return np.array([1.0, 0.0, 0.0]) if close[TQQQ].iloc[i] > tqm else np.array([0.0, 0.0, 1.0])
        return dec
    for ma_w in (50, 100, 150, 200):
        w = target_series(bars, tq_ma(ma_w))
        run(w, bars, bench, f"T TQQQ>MA{ma_w} TQQQ else BIL")
        print("    switches", count_switches(w))

    # momentum monthly-ish: use 126d momentum with 21d re-eval
    def mom_cross(mom=126, ma_w=100):
        def dec(i, close, qqq, ma, vol, idx):
            if i < mom + 5:
                return np.array([0.0, 0.0, 1.0])
            m = qqq.iloc[i] / qqq.iloc[i - mom] - 1.0
            up = m > 0 and qqq.iloc[i] > ma[ma_w].iloc[i]
            return np.array([1.0, 0.0, 0.0]) if up else np.array([0.0, 0.0, 1.0])
        return dec
    for mom in (63, 126, 252):
        w = target_series(bars, mom_cross(mom, 100))
        run(w, bars, bench, f"M QQQ mom{mom}>0 & >MA100")
        print("    switches", count_switches(w))


if __name__ == "__main__":
    main()
