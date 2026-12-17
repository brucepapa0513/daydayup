"""v11: MA200 regime + crash brake + vol & market-drawdown scaled risk budget. Scan frontier."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_dev, run  # noqa: E402

TQQQ, QQQ, BIL = "US:TQQQ", "US:QQQ", "US:BIL"


def build(bars, base=0.7, entry_buf=0.01, exit_buf=0.01, crash_ret=-0.05,
          crash_win=3, re_high=20, cooldown=5, vol_target=0.35, vol_win=20,
          vol_floor=0.25, dd_slope=0.12, dd_win=252, dd_floor=0.0):
    idx = bars[QQQ].index
    close = pd.DataFrame({s: bars[s]["close"] for s in [TQQQ, QQQ, BIL]}).ffill()
    qqq = close[QQQ].to_numpy()
    ma = close[QQQ].rolling(200).mean().to_numpy()
    hi = pd.Series(qqq).rolling(re_high).max().shift(1).to_numpy()
    qhi = pd.Series(qqq).rolling(dd_win).max().to_numpy()
    vol = close[TQQQ].pct_change().rolling(vol_win).std().to_numpy() * np.sqrt(252)

    n = len(idx)
    w = np.zeros((n, 3))
    warm = max(200, re_high, crash_win, vol_win, dd_win) + 3
    long = False
    until = -1
    cur = np.array([0.0, 0.0, 1.0])
    ev = []
    for i in range(n):
        if i < warm:
            w[i] = cur
            continue
        px = qqq[i]
        if long:
            trig = None
            r = px / qqq[i - crash_win] - 1.0
            if r < crash_ret:
                trig = "crash"
            elif px < ma[i] * (1.0 - exit_buf):
                trig = "ma"
            if trig:
                long = False
                until = i + cooldown
                ev.append((idx[i], trig))
        elif i >= until and px > hi[i] and px > ma[i] * (1.0 + entry_buf):
            long = True
            ev.append((idx[i], "entry"))

        if long:
            expo = base
            if vol_target and np.isfinite(vol[i]) and vol[i] > 1e-6:
                expo = min(expo, float(np.clip(vol_target / vol[i], vol_floor, 1.0)))
            qdd = px / qhi[i] - 1.0
            if dd_slope and np.isfinite(qdd):
                expo *= float(np.clip(1.0 + qdd / dd_slope, dd_floor, 1.0))
            cur = np.array([expo, 0.0, 1.0 - expo])
        else:
            cur = np.array([0.0, 0.0, 1.0])
        w[i] = cur
    return pd.DataFrame(w, index=idx, columns=[TQQQ, QQQ, BIL]), ev


def stat(w, bars, bench):
    r = run(w, bars, bench, "__q__")
    net = r["net"]
    dd = net / net.cummax() - 1.0
    d = (w - w.shift(1)).abs().sum(axis=1)
    sw = int((d > 0.05).sum())
    return dict(cagr=r["all"]["net"]["cagr"], dd=dd.min(),
                is_cagr=r["is"]["net"]["cagr"], is_dd=r["is"]["net"]["max_drawdown"],
                val_cagr=r["val"]["net"]["cagr"], val_dd=r["val"]["net"]["max_drawdown"],
                val_sh=r["val"]["net"]["sharpe"], to=r["all"]["net"]["annual_turnover"],
                sw=sw, top2=r["top2"], sh=r["all"]["net"]["sharpe"])


def main():
    bars, bench = load_dev()
    rows = []
    for base in (0.5, 0.65, 0.8, 1.0):
        for vt in (0.30, 0.35, 0.45, 0.60, None):
            for dds in (0.0, 0.10, 0.18):
                w, ev = build(bars, base=base, vol_target=vt, dd_slope=dds)
                s = stat(w, bars, bench)
                s.update(base=base, vt=vt, dds=dds, nev=len(ev))
                rows.append(s)
    df = pd.DataFrame(rows)
    cols = ["base", "vt", "dds", "cagr", "dd", "sh", "is_cagr", "is_dd", "val_cagr", "val_sh", "val_dd", "to", "sw", "top2"]
    with pd.option_context("display.width", 250, "display.float_format", lambda x: f"{x:.3f}"):
        print("=== sorted by DD closest to -20% ===")
        d2 = df[(df.dd > -0.30)].sort_values("cagr", ascending=False)
        print(d2[cols].head(18).to_string(index=False))
        print("\n=== top CAGR ===")
        print(df.sort_values("cagr", ascending=False)[cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
