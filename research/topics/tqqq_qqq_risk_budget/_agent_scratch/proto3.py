"""State-machine prototypes: regime + portfolio drawdown brake (dev only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, ma_w=200, buffer=0.02, slope_win=20, brake_dd=None,
          reentry_mom=20, reentry_ma=50, weak_qqq=False, vol_target=None,
          vol_win=20, confirm_days=2, use_slope=True):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    tq = close[TQQQ].to_numpy()
    bil = close[BIL].to_numpy()
    rets = close.pct_change().fillna(0.0).to_numpy()
    ma = close[QQQ].rolling(ma_w).mean().to_numpy()
    ma50 = close[QQQ].rolling(reentry_ma).mean().to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    bull = False
    brake = False
    nav = 1.0
    peak = 1.0
    below = 0
    above = 0
    cur = np.array([0.0, 0.0, 1.0])
    log = []
    for i in range(n):
        if i > 0:
            nav *= 1.0 + float(np.dot(cur, rets[i]))
            peak = max(peak, nav)
        dd = nav / peak - 1.0
        warm = i >= max(ma_w, reentry_ma, vol_win) + 5

        if warm:
            px, m = qqq[i], ma[i]
            slope = (m - ma[i - slope_win]) / ma[i - slope_win] if i >= slope_win and np.isfinite(ma[i - slope_win]) else 0.0
            ent_ok = px > m * (1.0 + buffer) and (not use_slope or slope > 0)
            exit_ok = px < m * (1.0 - buffer) or (use_slope and slope < -0.01)
            # hysteresis on regime
            if not bull and ent_ok:
                above += 1
            else:
                above = 0
            if bull and exit_ok:
                below += 1
            else:
                below = 0
            if not bull and above >= confirm_days:
                bull = True
            if bull and below >= confirm_days:
                bull = False

            # portfolio drawdown brake
            if brake_dd is not None and dd <= brake_dd:
                brake = True
            if brake and bull:
                mom_ok = i >= reentry_mom and px > qqq[i - reentry_mom]
                ma_ok = np.isfinite(ma50[i]) and px > ma50[i]
                if mom_ok and ma_ok:
                    brake = False

        if not warm or not bull or brake:
            target = np.array([0.0, 0.0, 1.0])
        else:
            expo = 1.0
            if vol_target and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6:
                expo = float(np.clip(vol_target / tqvol[i], 0.25, 1.0))
            target = np.array([expo, 0.0, 1.0 - expo])
            if weak_qqq and np.isfinite(ma50[i]) and px < ma50[i]:
                target = np.array([0.0, expo, 1.0 - expo])

        cur = target
        w[i] = target
        log.append((idx[i], dd, bull, brake, target[0]))

    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), pd.DataFrame(
        log, columns=["date", "dd", "bull", "brake", "tq_w"]
    ).set_index("date")


def main():
    bars, bench = load_dev()
    cases = []
    for brake in (None, -0.10, -0.12, -0.15):
        cases.append((f"base brake{brake}", dict(brake_dd=brake)))
    for buf in (0.01, 0.02, 0.03, 0.05):
        cases.append((f"buf{buf} brake-.12", dict(buffer=buf, brake_dd=-0.12)))
    for vt in (0.55, 0.7, 0.9):
        cases.append((f"volT{vt} brake-.12", dict(brake_dd=-0.12, vol_target=vt)))
    cases.append(("weakQQQ brake-.12", dict(brake_dd=-0.12, weak_qqq=True)))
    cases.append(("noSlope brake-.12", dict(brake_dd=-0.12, use_slope=False)))

    for label, kw in cases:
        w, lg = build(bars, **kw)
        r = run(w, bars, bench, label)
        d = (w - w.shift(1)).abs().sum(axis=1)
        print("    switches", int((d > 0.05).sum()))


if __name__ == "__main__":
    main()
