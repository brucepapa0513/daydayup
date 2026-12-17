"""Independent audit of experiment 20261215_chinext_dividend_pareto_wf.

Questions this script answers (all with the same BacktestConfig as the original
experiment: next_open, 10bps one-way, 2% cash, rebalance_on_signal_change_only):

Q1  Does the reported WF stitched curve reproduce?
Q2  Does the 3x3 "plateau" selection rule actually beat Naive argmax / fixed
    prior / 3-member ensemble OUT OF SAMPLE (the whole point of the exp)?
Q3  How much of the return is timing vs. static beta mix? (matched benchmarks)
Q4  How does the WF curve rank vs all 48 fixed params evaluated on the same
    2018-2026 OOS window? (i.e. does the adaptive machinery add anything)
Q5  How sensitive is the result to the hard-coded 50/50 defensive split?
Q6  Is the walk-forward leak-free (causality / truncation test)?
Q7  Hindsight rank of each year's plateau pick inside that year's 48 combos.

Writes audit.md + audit_*.csv next to this file. Does NOT touch experiment files.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import load_bars, run_backtest  # noqa: E402
from core.report import compute_nav_metrics  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PW = _load_mod("pw_audit", ROOT / "experiments" / "20261215_chinext_dividend_pareto_wf" / "run.py")
V2 = PW._V2
CHX = PW.CHX_SYMBOL
DIVL = PW.DIV_LONG_SYMBOL
DIVC = PW.DIV_CSI_SYMBOL
IDX = PW.IDX_SYMBOL
LONG_GRID = PW.LONG_GRID
SHORT_GRID = PW.SHORT_GRID

WF_START = "2018-01-01"
WF_END = "2026-12-11"
OOS2 = "2022-01-01"


# ----------------------------------------------------------------------------- helpers
def metrics(res: Any, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    nav_n = res.nav_net
    nav_g = res.nav_gross
    to = res.turnover_daily
    if start is not None:
        nav_n, nav_g, to = nav_n.loc[start:], nav_g.loc[start:], to.loc[start:]
    if end is not None:
        nav_n, nav_g, to = nav_n.loc[:end], nav_g.loc[:end], to.loc[:end]
    m_n = compute_nav_metrics(nav_n, to)
    m_g = compute_nav_metrics(nav_g, to)
    return {
        "cagr": m_n["cagr"],
        "sharpe": m_n["sharpe"],
        "sortino": m_n["sortino"],
        "max_dd": m_n["max_drawdown"],
        "calmar": m_n["calmar"],
        "vol": m_n["volatility"],
        "turnover": m_n["annual_turnover"],
        "dd_days": m_n["max_dd_duration_days"],
        "gross_cagr": m_g["cagr"],
        "gross_sharpe": m_g["sharpe"],
        "gross_dd": m_g["max_drawdown"],
        "nav_net": nav_n,
        "nav_gross": nav_g,
    }


def annual_returns(nav: pd.Series) -> dict[int, float]:
    """Year-end to year-end, matching core/report.py's `_compute_yearly_returns`."""
    out: dict[int, float] = {}
    for yr in sorted(nav.index.year.unique()):
        yr_s = nav.loc[nav.index.year == yr]
        if yr_s.empty:
            continue
        prev = nav.loc[nav.index < yr_s.index[0]]
        base = float(prev.iloc[-1]) if len(prev) else float(yr_s.iloc[0])
        if base > 0:
            out[int(yr)] = float(yr_s.iloc[-1] / base - 1.0)
    return out


def ols_alpha(y: pd.Series, x: pd.Series) -> dict[str, float]:
    """Daily OLS: y = a + b*x. Returns annualized alpha, beta, alpha t-stat."""
    df = pd.concat([y, x], axis=1).dropna()
    yy = df.iloc[:, 0].to_numpy(dtype=float)
    xx = df.iloc[:, 1].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(xx)), xx])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    n, k = X.shape
    sigma2 = float(resid @ resid) / max(n - k, 1)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return {
        "alpha_ann": float(beta[0] * 252.0),
        "beta": float(beta[1]),
        "t_alpha": float(beta[0] / se[0]) if se[0] > 0 else float("nan"),
        "r2": float(1.0 - (resid @ resid) / float(((yy - yy.mean()) ** 2).sum())),
    }


def build_wdf(w_chx: pd.Series, dates: pd.DatetimeIndex, share: float, flat_symbol: str) -> pd.DataFrame:
    w = w_chx.reindex(dates).fillna(0.0).astype(float)
    return pd.DataFrame(
        {CHX: w, flat_symbol: (1.0 - w) * share, IDX: 0.0},
        index=dates,
    )


def fmt_pct(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:+.{digits}f}%"


def fmt_num(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def main() -> None:
    t0 = time.perf_counter()
    base = V2.BarbellV2Params()
    cfg = PW._bt_cfg(cash_rate=0.02, cost_bps_one_way=10.0)

    idx_bars = load_bars(IDX, start="2011-01-01", end=WF_END)
    chx_bars = load_bars(CHX, start="2011-12-09", end=WF_END)
    div_long_bars = load_bars(DIVL, start="2011-01-01", end=WF_END)
    dates = chx_bars.index
    idx_aligned = idx_bars["close"].reindex(dates).ffill()

    bars_full = {
        CHX: chx_bars,
        DIVL: div_long_bars.reindex(dates).ffill(),
        IDX: idx_bars.reindex(dates).ffill(),
    }
    bak = {k: v.loc[WF_START:WF_END].copy() for k, v in bars_full.items()}
    wf_dates = bak[CHX].index

    print("building 48 precomputed weight paths ...")
    grid_w = PW._precompute_grid_weights(idx_aligned, base, 0.50)

    # ---------------------------------------------------------------- Q1: WF folds
    print("Q1/Q2: reproducing rolling walk-forward folds (9 folds x 48 combos) ...")
    folds: list[dict[str, Any]] = []
    w_plateau = pd.Series(0.0, index=wf_dates)
    w_naive = pd.Series(0.0, index=wf_dates)

    for yr in range(2018, 2027):
        train_start = f"{yr - 5}-01-01"
        if pd.Timestamp(train_start) < pd.Timestamp("2012-06-01"):
            train_start = "2012-06-01"
        train_end = f"{yr - 1}-12-31"
        test_dates = wf_dates[wf_dates.year == yr]

        sh_mat, pl_mat, _ = PW._score_grid_on_window(
            grid_w, bars_full, DIVL, train_start, train_end, 0.50, cfg
        )
        n_lm, n_sm, n_val = PW._pick_argmax(sh_mat)
        p_lm, p_sm, p_val = PW._pick_argmax(pl_mat)
        w_naive.loc[test_dates] = grid_w[(n_lm, n_sm)].reindex(test_dates).fillna(0.0)
        w_plateau.loc[test_dates] = grid_w[(p_lm, p_sm)].reindex(test_dates).fillna(0.0)
        folds.append(
            {
                "year": yr,
                "train": f"{train_start}~{train_end}",
                "naive": (n_lm, n_sm, n_val),
                "plateau": (p_lm, p_sm, p_val),
            }
        )
        print(f"  {yr}: naive MA{n_lm}/MA{n_sm} ({n_val:.2f}) | plateau MA{p_lm}/MA{p_sm} ({p_val:.2f})")

    # ---------------------------------------------------------------- Q7: hindsight ranks
    print("Q7: hindsight Sharpe rank of each fold's pick within the test year ...")
    for f in folds:
        yr = f["year"]
        td = wf_dates[wf_dates.year == yr]
        sh_mat, _, _ = PW._score_grid_on_window(
            grid_w, bars_full, DIVL, str(td[0].date()), str(td[-1].date()), 0.50, cfg
        )
        flat = sh_mat.stack().sort_values(ascending=False)
        f["n_rank"] = int(flat.index.get_loc((f["naive"][0], f["naive"][1])) + 1)
        f["p_rank"] = int(flat.index.get_loc((f["plateau"][0], f["plateau"][1])) + 1)
        f["oracle"] = (flat.index[0][0], flat.index[0][1], float(flat.iloc[0]))
        f["oracle_sm"] = (f["oracle"][1], float(flat.iloc[1]))

    # ---------------------------------------------------------------- candidates
    print("building candidate curves ...")
    ens_specs = [(200, 30), (250, 40), (300, 50)]
    ens = []
    for lm, sm in ens_specs:
        p_e = replace(base, chx_long_ma=lm, chx_short_ma=sm, def_div_share=0.50)
        ens.append(V2._compute_chx_weights(idx_aligned, p_e, enable_spike_guard=True)[0])
    w_ens = sum(ens) / len(ens)

    w_fixed = grid_w[(250, 40)]

    cands: dict[str, tuple[pd.Series, float, str]] = {
        "WF_Plateau": (w_plateau, 0.50, DIVL),
        "WF_Naive": (w_naive, 0.50, DIVL),
        "Fixed_MA250/40": (w_fixed, 0.50, DIVL),
        "Ensemble_3": (w_ens, 0.50, DIVL),
        "Timing_only(cash)": (w_plateau, 0.00, DIVL),
        "Static_50Chx+25Div+25Cash": (pd.Series(0.50, index=wf_dates), 0.50, DIVL),
        "Static_50Chx+50Div": (pd.Series(0.50, index=wf_dates), 1.00, DIVL),
        "B&H_159915": (pd.Series(1.0, index=wf_dates), 0.00, DIVL),
        "B&H_510880": (pd.Series(0.0, index=wf_dates), 1.00, DIVL),
    }

    rows: list[dict[str, Any]] = []
    curves: dict[str, pd.Series] = {}
    yearly: dict[str, dict[int, float]] = {}

    for label, (w, share, flat_sym) in cands.items():
        wdf = build_wdf(w, wf_dates, share, flat_sym)
        res = run_backtest(bak, wdf, config=cfg)
        for period, (s, e) in {
            "2018-2026": (WF_START, WF_END),
            "2022-2026": (OOS2, WF_END),
        }.items():
            m = metrics(res, s, e)
            rows.append(
                {
                    "cand": label,
                    "period": period,
                    "cagr": m["cagr"],
                    "sharpe": m["sharpe"],
                    "sortino": m["sortino"],
                    "max_dd": m["max_dd"],
                    "calmar": m["calmar"],
                    "vol": m["vol"],
                    "turnover": m["turnover"],
                    "gross_cagr": m["gross_cagr"],
                    "gross_sharpe": m["gross_sharpe"],
                    "drag": (m["gross_cagr"] - m["cagr"]) if m["gross_cagr"] is not None else None,
                }
            )
        curves[label] = res.nav_net
        yearly[label] = annual_returns(res.nav_net)

    perf = pd.DataFrame(rows)

    # ---------------------------------------------------------------- Q5: div share sensitivity
    print("Q5: defensive-split sensitivity on the WF path ...")
    share_rows = []
    for share in [0.0, 0.25, 0.5, 0.75, 1.0]:
        wdf = build_wdf(w_plateau, wf_dates, share, DIVL)
        res = run_backtest(bak, wdf, config=cfg)
        m_all = metrics(res, WF_START, WF_END)
        m_oos = metrics(res, OOS2, WF_END)
        share_rows.append(
            {
                "div_share": share,
                "cagr": m_all["cagr"],
                "sharpe": m_all["sharpe"],
                "max_dd": m_all["max_dd"],
                "calmar": m_all["calmar"],
                "oos_cagr": m_oos["cagr"],
                "oos_sharpe": m_oos["sharpe"],
                "oos_dd": m_oos["max_dd"],
            }
        )
    share_df = pd.DataFrame(share_rows)

    # ---------------------------------------------------------------- Q4: 48 fixed params OOS
    print("Q4: all 48 fixed params evaluated on the same 2018-2026 window ...")
    fixed_rows = []
    for lm in LONG_GRID:
        for sm in SHORT_GRID:
            wdf = build_wdf(grid_w[(lm, sm)], wf_dates, 0.50, DIVL)
            res = run_backtest(bak, wdf, config=cfg)
            m = metrics(res, WF_START, WF_END)
            fixed_rows.append(
                {
                    "long_ma": lm,
                    "short_ma": sm,
                    "cagr": m["cagr"],
                    "sharpe": m["sharpe"],
                    "max_dd": m["max_dd"],
                    "calmar": m["calmar"],
                    "turnover": m["turnover"],
                }
            )
    fixed_df = pd.DataFrame(fixed_rows).sort_values("sharpe", ascending=False).reset_index(drop=True)

    wf_row = perf[(perf.cand == "WF_Plateau") & (perf.period == "2018-2026")].iloc[0]
    pct_sharpe = float((fixed_df["sharpe"] < wf_row["sharpe"]).mean() * 100)
    pct_cagr = float((fixed_df["cagr"] < wf_row["cagr"]).mean() * 100)

    # ---------------------------------------------------------------- Q6: causality
    print("Q6: truncation / causality check on the weight path ...")
    trunc_idx = idx_aligned.loc[:"2021-12-31"]
    p_chk = replace(base, chx_long_ma=250, chx_short_ma=40, def_div_share=0.50)
    w_trunc = V2._compute_chx_weights(trunc_idx, p_chk, enable_spike_guard=True)[0]
    w_full = grid_w[(250, 40)].reindex(trunc_idx.index)
    diff = (w_full - w_trunc).abs()
    causality = {
        "days": int(len(diff)),
        "max_abs_diff": float(diff.max()),
        "n_diff_gt_1e-9": int((diff > 1e-9).sum()),
    }

    # ---------------------------------------------------------------- exposure / behaviour
    exposure = {
        "pct_days_w1.0": float((w_plateau == 1.0).mean()),
        "pct_days_w0.5": float((w_plateau == 0.5).mean()),
        "pct_days_w0.0": float((w_plateau == 0.0).mean()),
    }
    chx_avg_w = float(w_plateau.mean())
    corr_wf_fixed = float(
        pd.concat([curves["WF_Plateau"].pct_change(), curves["Fixed_MA250/40"].pct_change()], axis=1)
        .dropna()
        .corr()
        .iloc[0, 1]
    )
    corr_wf_static = float(
        pd.concat(
            [curves["WF_Plateau"].pct_change(), curves["Static_50Chx+25Div+25Cash"].pct_change()], axis=1
        )
        .dropna()
        .corr()
        .iloc[0, 1]
    )

    # ---------------------------------------------------------------- trade / cost decomposition
    wdf_wf = build_wdf(w_plateau, wf_dates, 0.50, DIVL)
    res_wf = run_backtest(bak, wdf_wf, config=cfg)
    cost_total = float(sum(t.cost for t in res_wf.trades))
    cost_pct_of_avg_nav = cost_total / float(res_wf.nav_net.mean())

    # ---------------------------------------------------------------- Q8: alpha vs matched mix
    print("Q8: alpha/beta of the timing layer ...")
    d_wf = curves["WF_Plateau"].pct_change()
    d_static = curves["Static_50Chx+25Div+25Cash"].pct_change()
    d_div = curves["B&H_510880"].pct_change()
    reg_style = {
        "vs 静态50/25/25": ols_alpha(d_wf, d_static),
        "vs 静态50/25/25 (2022+)": ols_alpha(d_wf.loc[OOS2:], d_static.loc[OOS2:]),
        "vs 510880 B&H": ols_alpha(d_wf, d_div),
        "vs 159915 B&H": ols_alpha(d_wf, curves["B&H_159915"].pct_change()),
    }

    # ---------------------------------------------------------------- Q9: cost sensitivity
    print("Q9: transaction-cost sensitivity of the WF path ...")
    cost_rows = []
    for bps in [5.0, 10.0, 20.0, 30.0, 50.0]:
        cfg_c = PW._bt_cfg(cash_rate=0.02, cost_bps_one_way=bps)
        res_c = run_backtest(bak, build_wdf(w_plateau, wf_dates, 0.50, DIVL), config=cfg_c)
        m_c = metrics(res_c, WF_START, WF_END)
        cost_rows.append(
            {
                "bps_one_way": bps,
                "cagr": m_c["cagr"],
                "sharpe": m_c["sharpe"],
                "max_dd": m_c["max_dd"],
            }
        )
    cost_df = pd.DataFrame(cost_rows)

    # ---------------------------------------------------------------- Q10: spike-guard ablation
    print("Q10: spike-guard ablation on fixed MA250/40 ...")
    p_guard_off = replace(base, chx_long_ma=250, chx_short_ma=40, def_div_share=0.50)
    w_guard_off = V2._compute_chx_weights(idx_aligned, p_guard_off, enable_spike_guard=False)[0]
    guard_rows = []
    for label, w in [("guard_on", w_fixed), ("guard_off", w_guard_off)]:
        res_g = run_backtest(bak, build_wdf(w, wf_dates, 0.50, DIVL), config=cfg)
        m_g = metrics(res_g, WF_START, WF_END)
        guard_rows.append(
            {
                "variant": label,
                "cagr": m_g["cagr"],
                "sharpe": m_g["sharpe"],
                "max_dd": m_g["max_dd"],
                "turnover": m_g["turnover"],
            }
        )
    guard_df = pd.DataFrame(guard_rows)

    # ---------------------------------------------------------------- write report
    lines: list[str] = []
    lines.append("# Audit: `20261215_chinext_dividend_pareto_wf`\n")
    lines.append(f"生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S} · 运行耗时 {time.perf_counter() - t0:.1f}s\n")
    lines.append("口径：`next_open`, 单边 10bps, 现金 2%/年, `rebalance_on_signal_change_only=True`，与实验完全一致。\n")

    lines.append("## 1. 候选曲线绩效（2018-01-01 ~ 2026-12-11）\n")
    lines.append("| 曲线 | 区间 | 净年化 | 净夏普 | 索提诺 | 最大回撤 | Calmar | 年化波动 | 年化换手 | 毛年化 | 摩擦拖累/年 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in perf.iterrows():
        lines.append(
            f"| {r['cand']} | {r['period']} | {fmt_pct(r['cagr'])} | {fmt_num(r['sharpe'])} | {fmt_num(r['sortino'])} | "
            f"{fmt_pct(r['max_dd'])} | {fmt_num(r['calmar'])} | {fmt_pct(r['vol'])} | {fmt_pct(r['turnover'])} | "
            f"{fmt_pct(r['gross_cagr'])} | {fmt_pct(r['drag'])} |"
        )
    lines.append("")

    lines.append("## 2. 分年度净收益（%）\n")
    ylabs = sorted({y for d in yearly.values() for y in d})
    lines.append("| 曲线 | " + " | ".join(str(y) for y in ylabs) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in ylabs) + " |")
    for label, d in yearly.items():
        lines.append(
            "| " + label + " | " + " | ".join(f"{d.get(y, float('nan')) * 100:+.2f}" for y in ylabs) + " |"
        )
    lines.append("")

    lines.append("## 3. Walk-Forward 折明细与事后排名\n")
    lines.append("| 盲测年 | 训练窗 | Naive 选择(训练夏普) | Plateau 选择(训练高原中位夏普) | 该年事后最优 | Naive事后排名 | Plateau事后排名 |")
    lines.append("| ---: | --- | --- | --- | --- | ---: | ---: |")
    for f in folds:
        nl, ns, nv = f["naive"]
        pl, ps, pv = f["plateau"]
        ol, os_, ov = f["oracle"]
        lines.append(
            f"| {f['year']} | {f['train']} | MA{nl}/MA{ns} ({nv:.2f}) | MA{pl}/MA{ps} ({pv:.2f}) | "
            f"MA{ol}/MA{os_} ({ov:.2f}) | {f['n_rank']}/48 | {f['p_rank']}/48 |"
        )
    lines.append("")
    lines.append(f"- 事后排名中位数：Naive = {np.median([f['n_rank'] for f in folds]):.1f}/48，"
                 f"Plateau = {np.median([f['p_rank'] for f in folds]):.1f}/48（1 为最好）")
    lines.append("")

    lines.append("## 4. WF 路径 vs 全部 48 组固定参数（同一 2018-2026 盲测窗）\n")
    lines.append(f"- WF_Plateau 净夏普 {fmt_num(wf_row['sharpe'])}，在 48 组固定参数中排名 {int((fixed_df['sharpe'] > wf_row['sharpe']).sum()) + 1}/48（优于 {pct_sharpe:.0f}% 的固定参数）")
    lines.append(f"- WF_Plateau 净年化 {fmt_pct(wf_row['cagr'])}，优于 {pct_cagr:.0f}% 的固定参数")
    lines.append(f"- 固定参数中位数：年化 {fmt_pct(fixed_df['cagr'].median())} / 夏普 {fmt_num(fixed_df['sharpe'].median())} / 回撤 {fmt_pct(fixed_df['max_dd'].median())}")
    lines.append("\n排名前 8 的固定参数（事后，含幸存者偏差）：\n")
    lines.append("| 排名 | MA_long | MA_short | 年化 | 夏普 | 最大回撤 | Calmar |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for i, r in fixed_df.head(8).iterrows():
        lines.append(
            f"| {i + 1} | {int(r['long_ma'])} | {int(r['short_ma'])} | {fmt_pct(r['cagr'])} | {fmt_num(r['sharpe'])} | "
            f"{fmt_pct(r['max_dd'])} | {fmt_num(r['calmar'])} |"
        )
    lines.append("")

    lines.append("## 5. 防守端配比敏感性（WF 择时路径不变，只改 div/cash 拆分）\n")
    lines.append("| div_share | 年化 | 夏普 | 最大回撤 | Calmar | OOS年化 | OOS夏普 | OOS回撤 |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in share_df.iterrows():
        lines.append(
            f"| {r['div_share']:.2f} | {fmt_pct(r['cagr'])} | {fmt_num(r['sharpe'])} | {fmt_pct(r['max_dd'])} | "
            f"{fmt_num(r['calmar'])} | {fmt_pct(r['oos_cagr'])} | {fmt_num(r['oos_sharpe'])} | {fmt_pct(r['oos_dd'])} |"
        )
    lines.append("")

    lines.append("## 6. 泄漏与行为检验\n")
    lines.append(f"- 因果性（2021-12-31 截断重算 vs 全样本权重）：{causality['days']} 天，最大绝对差 {causality['max_abs_diff']:.2e}，差异天数 {causality['n_diff_gt_1e-9']}")
    lines.append(f"- 仓位分布：满仓(100%创业板) {exposure['pct_days_w1.0'] * 100:.1f}% / 半仓(50%) {exposure['pct_days_w0.5'] * 100:.1f}% / 空仓 {exposure['pct_days_w0.0'] * 100:.1f}%")
    lines.append(f"- 创业板平均权重 {chx_avg_w * 100:.1f}%；总权益暴露均值 {(chx_avg_w + (1 - chx_avg_w) * 0.5) * 100:.1f}%")
    lines.append(f"- WF 与 Fixed_MA250/40 日收益相关系数 {corr_wf_fixed:.4f}；与静态 50/25/25 哑铃 {corr_wf_static:.4f}")
    lines.append(f"- 累计交易成本占平均 NAV {cost_pct_of_avg_nav * 100:.2f}%（9年），成交 {len(res_wf.trades)} 笔")
    lines.append("")

    lines.append("## 7. 时序层相对「同平均仓位的静态哑铃」的风格归因（日频 OLS）\n")
    lines.append("| 基准 | 年化 alpha | beta | alpha t 值 | R² |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for label, r in reg_style.items():
        lines.append(
            f"| {label} | {fmt_pct(r['alpha_ann'])} | {fmt_num(r['beta'])} | {fmt_num(r['t_alpha'])} | {fmt_num(r['r2'])} |"
        )
    lines.append("")

    lines.append("## 8. 交易成本敏感性（WF 路径，单边 bps 变化）\n")
    lines.append("| 单边成本 | 净年化 | 净夏普 | 最大回撤 |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for _, r in cost_df.iterrows():
        lines.append(
            f"| {r['bps_one_way']:.0f} bps | {fmt_pct(r['cagr'])} | {fmt_num(r['sharpe'])} | {fmt_pct(r['max_dd'])} |"
        )
    lines.append("")

    lines.append("## 9. 防脉冲保护（spike guard）消融（固定 MA250/40，同区间）\n")
    lines.append("| 变体 | 净年化 | 净夏普 | 最大回撤 | 年化换手 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for _, r in guard_df.iterrows():
        lines.append(
            f"| {r['variant']} | {fmt_pct(r['cagr'])} | {fmt_num(r['sharpe'])} | {fmt_pct(r['max_dd'])} | {fmt_pct(r['turnover'])} |"
        )
    lines.append("")

    (OUT_DIR / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    perf.to_csv(OUT_DIR / "audit_performance.csv", index=False)
    fixed_df.to_csv(OUT_DIR / "audit_fixed48.csv", index=False)
    share_df.to_csv(OUT_DIR / "audit_divshare.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT_DIR / "audit_folds.csv", index=False)

    print("\n".join(lines))
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {OUT_DIR / 'audit.md'}")


if __name__ == "__main__":
    main()
