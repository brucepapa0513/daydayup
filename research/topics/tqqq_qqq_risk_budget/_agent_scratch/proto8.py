"""v8: systematic scan of gear-based risk budget models. Compact table output."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def make(bars, ma=200, vol_thr=0.40, vol_win=20, vol_src=QQQ,
         gears=((1.0, 0.0), (0.0, 0.8), (0.0, 0.0)), hedge_ma=50,
         vol_scale=None):
    """gears[0] used when strong (px>ma & vol<thr); gears[1] when weak uptrend; else BIL."""
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    maL = close[QQQ].rolling(ma).mean().to_numpy()
    maH = close[QQQ].rolling(hedge_ma).mean().to_numpy()
    src = close[vol_src].pct_change()
    vol = (src.rolling(vol_win).std() * np.sqrt(252)).to_numpy()
    tqvol = (close[TQQQ].pct_change().rolling(60).std() * np.sqrt(252)).to_numpy()

    n = len(idx)
    w = np.zeros((n, 3))
    warm = max(ma, hedge_ma, vol_win, 60) + 3
    cur = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        if i < warm:
            w[i] = cur
            continue
        px = qqq[i]
        up = px > maL[i]
        weak = up and px > maH[i] and (maH[i] > maL[i] or px > maL[i])
        strong = up and np.isfinite(vol[i]) and vol[i] < vol_thr
        if strong:
            a, b = gears[0]
        elif up:
            a, b = gears[1]
        else:
            a, b = gears[2]
        if vol_scale and np.isfinite(tqvol[i]) and tqvol[i] > 1e-6 and (a > 0):
            a = min(a, float(np.clip(vol_scale / tqvol[i], 0.2, a)))
        cur = np.array([a, b, max(0.0, 1.0 - a - b)])
        w[i] = cur
    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL])


def main():
    bars, bench = load_dev()
    rows = []
    for ma in (150, 200):
        for vol_thr in (0.35, 0.45, 0.55, 99.0):
            for gears in (
                ((1.0, 0.0), (0.0, 0.8), (0.0, 0.0)),
                ((0.8, 0.2), (0.0, 0.8), (0.0, 0.0)),
                ((0.6, 0.4), (0.0, 0.8), (0.0, 0.0)),
                ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
            ):
                for vs in (None, 0.6, 0.45):
                    w = make(bars, ma=ma, vol_thr=vol_thr, gears=gears, vol_scale=vs)
                    r = run(w, bars, bench, "__quiet__")
                    v = r["val"]["net"]
                    a = r["all"]["net"]
                    i_ = r["is"]["net"]
                    d = (w - w.shift(1)).abs().sum(axis=1)
                    sw = int((d > 0.05).sum())
                    rows.append(dict(ma=ma, vt=vol_thr, gears=str(gears), vs=vs,
                                     all_cagr=a["cagr"], all_dd=a["max_drawdown"],
                                     is_cagr=i_["cagr"], is_dd=i_["max_drawdown"],
                                     val_cagr=v["cagr"], val_sh=v["sharpe"], val_dd=v["max_drawdown"],
                                     to=a["annual_turnover"], sw=sw, top2=r["top2"]))
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).parent / "scan_v8.csv", index=False)
    good = df[(df.all_dd > -0.30) & (df.val_dd > -0.30)].sort_values("val_cagr", ascending=False)
    cols = ["ma", "vt", "gears", "vs", "all_cagr", "all_dd", "is_cagr", "is_dd", "val_cagr", "val_sh", "val_dd", "to", "sw", "top2"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 30, "display.float_format", lambda x: f"{x:.3f}"):
        print(good[cols].head(25).to_string(index=False))
    print("\n--- by DD<25% and val_cagr>20% ---")
    g2 = df[(df.all_dd > -0.25) & (df.val_dd > -0.25) & (df.val_cagr > 0.20)].sort_values("val_cagr", ascending=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 30, "display.float_format", lambda x: f"{x:.3f}"):
        print(g2[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
