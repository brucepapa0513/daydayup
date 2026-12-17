"""State machine v4: bull regime (MA200 + golden cross + momentum) + DD circuit breaker with peak reset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, ma_long=200, ma_short=50, mom_long=126, dd_trigger=None,
          dd_reset_on_reentry=True, vol_target=None, vol_win=20, vol_floor=0.3,
          reentry_mom=20, strong_only=True, keep_qqq_dip=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    rets = close.pct_change().fillna(0.0).to_numpy()
    maL = close[QQQ].rolling(ma_long).mean().to_numpy()
    maS = close[QQQ].rolling(ma_short).mean().to_numpy()
    tqvol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    nav, peak = 1.0, 1.0
    cur = np.array([0.0, 0.0, 1.0])
    frozen = False  # circuit breaker: no new risk until regime re-confirms
    warm_i = max(ma_long, ma_short, mom_long, vol_win) + 5
    events = []

    for i in range(n):
        if i > 0:
            nav *= 1.0 + float(np.dot(cur, rets[i]))
            peak = max(peak, nav)
        dd = nav / peak - 1.0
        warm = i >= warm_i

        target = np.array([0.0, 0.0, 1.0])
        if warm:
            px = qqq[i]
            regime = px > maL[i] and maS[i] > maL[i]
            if strong_only:
                regime = regime and (px / qqq[i - mom_long] - 1.0) > 0.0

            if dd_trigger is not None and dd <= dd_trigger:
                if not frozen:
                    events.append((idx[i], f"brake {dd:.3f}"))
                frozen = True

            if regime:
                # release the breaker when trend re-confirms
                if frozen:
                    mom_ok = px > qqq[i - reentry_mom]
                    if mom_ok:
                        frozen = False
                        if dd_reset_on_reentry:
                            peak = nav
                            events.append((idx[i], "reentry+reset"))
                        else:
                            events.append((idx[i], "reentry"))
                else:
                    pass
            # exposure
            if not frozen and regime:
                expo = 1.0
                if vol_target and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6:
                    expo = float(np.clip(vol_target / tqvol[i], vol_floor, 1.0))
                target = np.array([expo, 0.0, 1.0 - expo])
            elif not frozen and (px > maS[i]) and keep_qqq_dip > 0:
                target = np.array([0.0, keep_qqq_dip, 1.0 - keep_qqq_dip])
        cur = target
        w[i] = target

    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), events


def main():
    bars, bench = load_dev()
    cases = [
        ("no brake ma200/50/mom126", dict(dd_trigger=None)),
        ("brake-8 reset", dict(dd_trigger=-0.08)),
        ("brake-10 reset", dict(dd_trigger=-0.10)),
        ("brake-12 reset", dict(dd_trigger=-0.12)),
        ("brake-15 reset", dict(dd_trigger=-0.15)),
        ("brake-10 noreset", dict(dd_trigger=-0.10, dd_reset_on_reentry=False)),
        ("brake-10 volT.55", dict(dd_trigger=-0.10, vol_target=0.55)),
        ("brake-10 volT.45", dict(dd_trigger=-0.10, vol_target=0.45)),
        ("brake-10 keepQQQ.3", dict(dd_trigger=-0.10, keep_qqq_dip=0.3)),
    ]
    for label, kw in cases:
        w, ev = build(bars, **kw)
        r = run(w, bars, bench, label)
        d = (w - w.shift(1)).abs().sum(axis=1)
        sw = int((d > 0.05).sum())
        print("    switches", sw)
        # yearly returns of net nav
        nav = r["net"]
        yr = nav.resample("YE").last().pct_change()
        yr.iloc[0] = nav.resample("YE").last().iloc[0] - 1.0
        print("    yearly:", " ".join(f"{d.year}:{v*100:+.0f}%" for d, v in yr.items()))
        print("    events:", "; ".join(f"{d.date()}:{s}" for d, s in ev))


if __name__ == "__main__":
    main()
