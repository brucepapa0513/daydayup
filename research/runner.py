"""Standalone autonomous Quant AutoResearch runner & detached daemon manager.

Usage examples:
  uv run python -m research.runner list
  uv run python -m research.runner start --topic cn_cross_asset_etf --backend agy --max-rounds 15
  uv run python -m research.runner status --topic cn_cross_asset_etf
  uv run python -m research.runner stop --topic cn_cross_asset_etf
  uv run python -m research.runner finalize --topic cn_cross_asset_etf
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

TOPICS_DIR = WORKSPACE_ROOT / "research" / "topics"

from research.llm_backends import LLMBackend, build_backend
from research.safety import check_strategy_source
from research.schema import (
    EvaluationResult,
    LedgerEntry,
    TopicConfig,
    append_ledger,
    read_ledger,
)


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:+.2f}%" if v is not None else "N/A"


def _fmt_num(v: float | None, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if v is not None else "N/A"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_better_candidate(cand: EvaluationResult, best: EvaluationResult | None) -> bool:
    if not cand.ok or cand.score <= -1e8:
        return False
    if best is None or not best.ok or best.score <= -1e8:
        return True
    if cand.passed_gates and not best.passed_gates:
        return True
    if not cand.passed_gates and best.passed_gates:
        return False
    if cand.passed_gates and best.passed_gates:
        return cand.score > best.score + 1e-4
    # Both failed gates: prefer fewer gate failures, then materially higher score
    if len(cand.gate_failures) < len(best.gate_failures):
        return True
    if len(cand.gate_failures) > len(best.gate_failures):
        return False
    return cand.score > best.score + 0.02


def _extract_metrics_summary(ev: EvaluationResult) -> dict[str, Any]:
    m_is = (ev.metrics.get("is") or {}).get("net") or {}
    m_val = (ev.metrics.get("val") or {}).get("net") or {}
    m_dev = (ev.metrics.get("dev") or {}).get("net") or {}
    m_val_trades = (ev.metrics.get("val") or {}).get("trades") or {}
    stress_val = (ev.robustness.get("stress_val") or {}).get("net") or {}
    top2 = ev.robustness.get("top2_concentration") or {}
    return {
        "is_cagr": m_is.get("cagr"),
        "is_sharpe": m_is.get("sharpe"),
        "is_max_dd": m_is.get("max_drawdown"),
        "val_cagr": m_val.get("cagr"),
        "val_sharpe": m_val.get("sharpe"),
        "val_max_dd": m_val.get("max_drawdown"),
        "stress_val_cagr": stress_val.get("cagr"),
        "top2_pnl_share": top2.get("top2_pnl_share"),
        "annual_turnover": m_dev.get("annual_turnover"),
        "val_trades": m_val_trades.get("total_trades"),
    }


def _make_diagnosis_note(ev: EvaluationResult) -> str:
    if not ev.ok:
        return f"运行报错: {(ev.error or '').splitlines()[0][:120]}"
    parts: list[str] = []
    if ev.gate_failures:
        parts.append("未通过门槛: " + "; ".join(ev.gate_failures[:3]))
    worst_years = (ev.diagnostics or {}).get("worst_years") or []
    if worst_years:
        wy = worst_years[0]
        parts.append(f"最差年份 {wy.get('year')}({_fmt_pct(wy.get('net'))})")
    dd_ep = (ev.diagnostics or {}).get("worst_drawdown_episode") or {}
    if dd_ep.get("peak_date"):
        parts.append(
            f"最大回撤 {dd_ep['peak_date']}~{dd_ep['trough_date']}({_fmt_pct(dd_ep.get('depth'))})"
        )
    return " | ".join(parts)


def run_judge_subprocess(
    topic_config_path: Path,
    strategy_path: Path,
    output_json_path: Path,
    timeout_sec: int = 90,
    unlock_holdout: bool = False,
    export_exp_id: str | None = None,
    conclusion: str = "",
) -> EvaluationResult:
    """Execute immutable research/judge.py in an isolated child process with timeout."""
    cmd = [
        sys.executable,
        "-m",
        "research.judge",
        "--topic-config",
        str(topic_config_path),
        "--strategy",
        str(strategy_path),
        "--output-json",
        str(output_json_path),
    ]
    if unlock_holdout:
        cmd.append("--unlock-holdout")
    if export_exp_id:
        cmd.extend(["--export-exp-id", export_exp_id])
    if conclusion:
        cmd.extend(["--conclusion", conclusion])

    if output_json_path.exists():
        output_json_path.unlink()

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return EvaluationResult(
            ok=False,
            score=-1e9,
            passed_gates=False,
            target_met=False,
            gate_failures=[f"TIMEOUT: evaluation exceeded {timeout_sec}s"],
            error=f"Evaluation subprocess timed out after {timeout_sec}s.",
        )

    if output_json_path.exists():
        data = json.loads(output_json_path.read_text(encoding="utf-8"))
        return EvaluationResult.from_dict(data)

    err_tail = (proc.stderr or proc.stdout or "Unknown judge failure").strip()[-1000:]
    return EvaluationResult(
        ok=False,
        score=-1e9,
        passed_gates=False,
        target_met=False,
        gate_failures=["JUDGE_SUBPROCESS_CRASH"],
        error=f"Judge exited with code {proc.returncode}: {err_tail}",
    )


def build_research_prompt(
    topic: TopicConfig,
    program_md: str,
    best_code: str,
    best_eval: EvaluationResult,
    ledger: list[LedgerEntry],
    round_num: int,
    stagnation: int,
) -> str:
    """Assemble compact, high-signal research context for the next autonomous round."""
    recent = ledger[-12:]
    ledger_lines = [
        "| Round | Status | Score | Gates | IS Sharpe | Val CAGR | Val Sharpe | Val MaxDD | Hypothesis / Change | Diagnosis |",
        "|---:|---|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for e in recent:
        ledger_lines.append(
            f"| {e.round_num} | {e.status} | {e.score:.3f} | {'PASS' if e.passed_gates else 'FAIL'} | "
            f"{_fmt_num(e.is_sharpe)} | {_fmt_pct(e.val_cagr)} | {_fmt_num(e.val_sharpe)} | "
            f"{_fmt_pct(e.val_max_dd)} | {e.hypothesis[:70]} | {e.diagnosis_note[:70]} |"
        )

    diag_compact = {
        "score": best_eval.score,
        "passed_gates": best_eval.passed_gates,
        "target_met": best_eval.target_met,
        "gate_failures": best_eval.gate_failures,
        "params": best_eval.params,
        "is_net": (best_eval.metrics.get("is") or {}).get("net"),
        "val_net": (best_eval.metrics.get("val") or {}).get("net"),
        "val_gross": (best_eval.metrics.get("val") or {}).get("gross"),
        "val_benchmark": (best_eval.metrics.get("val") or {}).get("benchmark"),
        "val_trades": (best_eval.metrics.get("val") or {}).get("trades"),
        "stress_val_net": (best_eval.robustness.get("stress_val") or {}).get("net"),
        "top2_concentration": {
            "top2_pnl_share": (best_eval.robustness.get("top2_concentration") or {}).get("top2_pnl_share"),
            "cagr_without_top2_approx": (best_eval.robustness.get("top2_concentration") or {}).get("cagr_without_top2_approx"),
        },
        "param_perturbation": {
            "median_val_sharpe": (best_eval.robustness.get("param_perturbation") or {}).get("median_val_sharpe"),
            "min_val_sharpe": (best_eval.robustness.get("param_perturbation") or {}).get("min_val_sharpe"),
            "stability_ratio": (best_eval.robustness.get("param_perturbation") or {}).get("stability_ratio"),
        },
        "diagnostics": best_eval.diagnostics,
    }

    paradigm_hint = ""
    if stagnation >= topic.paradigm_shift_after:
        paradigm_hint = (
            f"\n⚠️ STAGNATION ALERT: {stagnation} consecutive rounds produced NO improvement. "
            "STOP minor parameter nudging! Propose a meaningful STRUCTURAL / MECHANISM shift "
            "(e.g., regime filter, trend/volatility interaction, rebalance cadence, risk parity / inverse-vol sizing, "
            "or drawdown circuit breaker) grounded in the worst years & drawdown episode below.\n"
        )

    return f"""# Autonomous Quantitative Research — Round {round_num}

## 1. Research Mandate (`program.md`)
{program_md.strip()}

## 2. Hard Rules & Strategy Contract
- Universe symbols (exact keys): `{topic.symbols}`
- Leverage cap: `max_gross_leverage = {topic.max_gross_leverage}` (long-only, every row sum <= cap, no negatives, no Inf).
- Time windows visible to you: IS = `{topic.start_date}` .. `< {topic.val_start}`, Val = `{topic.val_start}` .. `< {topic.holdout_start}`. (A locked Holdout period exists after `{topic.holdout_start}` and is hidden until finalization.)
- **ZERO LOOKAHEAD**: Judge runs an automated causal prefix-invariance test. Never use `.shift(-k)`, `bfill()`, `center=True`, or full-sample statistics.
- **AST Import Whitelist**: Only import from `math`, `statistics`, `dataclasses`, `typing`, `functools`, `itertools`, `collections`, `datetime`, `numpy`, `pandas`, `__future__`. No file I/O, no `os`/`sys`/`subprocess`/`core`.
- Keep `DEFAULT_PARAMS` as a flat dict of key numeric parameters (the judge auto-tests ±15% parameter perturbation stability!).
- Return a dict `{{"weights": DataFrame, "reasons": DataFrame, "indicators": dict, "params": dict}}` from `generate_signals(bars, params=None)`.
- Prefer **mechanism-level improvements** (1 clear falsifiable change per round) over fragile parameter overfitting. Avoid repeating previously discarded ideas.
{paradigm_hint}
## 3. Recent Experiment Ledger
{chr(10).join(ledger_lines)}

## 4. Current Best Evaluation & Diagnostics (IS + Val only)
```json
{json.dumps(diag_compact, ensure_ascii=False, indent=2)}
```

## 5. Current Best Strategy Code (`best_strategy.py`)
```python
{best_code.strip()}
```

## 6. Required Output Format
Respond with:
HYPOTHESIS: <one concise sentence explaining what market/failure mechanism you are targeting and why>
CHANGE_SUMMARY: <one concise sentence summarizing the exact code change from best_strategy.py>

```python
# Complete, self-contained replacement for strategy.py
...
```
"""


def write_progress_markdown(
    topic_dir: Path,
    topic: TopicConfig,
    state: dict[str, Any],
    ledger: list[LedgerEntry],
    best_eval: EvaluationResult | None,
) -> None:
    lines = [
        f"# AutoResearch 实时看板 — {topic.name} (`{topic.slug}`)",
        "",
        f"- **运行状态**：`{state.get('status')}` | PID: `{state.get('pid')}` | 后端: `{state.get('backend')}`",
        f"- **当前轮次**：`{state.get('current_round', 0)} / {state.get('max_rounds', topic.max_rounds)}` | 连续无提升：`{state.get('stagnation', 0)} / {topic.max_stagnation}`",
        f"- **更新时间**：`{state.get('updated_at')}`",
        f"- **最优综合分**：`{_fmt_num(state.get('best_score'), 4)}` | 门槛：`{'✅ PASS' if state.get('best_passed_gates') else '❌ FAIL'}` | 目标达成：`{'🎯 YES' if state.get('best_target_met') else '⏳ NO'}`",
        "",
    ]
    if best_eval and best_eval.ok:
        ms = _extract_metrics_summary(best_eval)
        lines.extend(
            [
                "## 当前最优策略快照（IS + Val，Holdout 封存中）",
                "",
                f"- **策略名称**：{best_eval.strategy_name}",
                f"- **核心假设**：{best_eval.strategy_hypothesis}",
                f"- **IS 区间（{topic.start_date} ~ <{topic.val_start}）**：年化 `{_fmt_pct(ms['is_cagr'])}` / 夏普 `{_fmt_num(ms['is_sharpe'])}` / 最大回撤 `{_fmt_pct(ms['is_max_dd'])}`",
                f"- **Val 区间（{topic.val_start} ~ <{topic.holdout_start}）**：年化 `{_fmt_pct(ms['val_cagr'])}` / 夏普 `{_fmt_num(ms['val_sharpe'])}` / 最大回撤 `{_fmt_pct(ms['val_max_dd'])}` / 交易 `{ms['val_trades']}` 笔",
                f"- **稳健性体检**：2x 成本({topic.stress_cost_bps_one_way:.0f}bps) Val 年化 `{_fmt_pct(ms['stress_val_cagr'])}` | Top-2 利润占比 `{_fmt_pct(ms['top2_pnl_share'])}` | 年换手 `{_fmt_pct(ms['annual_turnover'])}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 迭代演化账本",
            "",
            "| 轮次 | 状态 | 综合分 | 门槛 | IS夏普 | Val年化 | Val夏普 | Val回撤 | 2x成本Val年化 | 假设与改动 |",
            "|---:|---|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for e in ledger:
        lines.append(
            f"| {e.round_num} | {e.status} | {e.score:.3f} | {'PASS' if e.passed_gates else 'FAIL'} | "
            f"{_fmt_num(e.is_sharpe)} | {_fmt_pct(e.val_cagr)} | {_fmt_num(e.val_sharpe)} | "
            f"{_fmt_pct(e.val_max_dd)} | {_fmt_pct(e.stress_val_cagr)} | {e.hypothesis[:60]} |"
        )
    lines.append("")
    (topic_dir / "PROGRESS.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_report(
    topic_dir: Path,
    topic: TopicConfig,
    final_eval: EvaluationResult,
    ledger: list[LedgerEntry],
    exp_id: str,
) -> Path:
    hold = final_eval.holdout or {}
    m_is = (final_eval.metrics.get("is") or {}).get("net") or {}
    m_val = (final_eval.metrics.get("val") or {}).get("net") or {}
    m_hold = ((hold.get("holdout_metrics") or {}).get("net")) or {}
    m_hold_bench = ((hold.get("holdout_metrics") or {}).get("benchmark")) or {}
    m_full = ((hold.get("full_metrics") or {}).get("net")) or {}
    m_full_gross = ((hold.get("full_metrics") or {}).get("gross")) or {}
    m_full_bench = ((hold.get("full_metrics") or {}).get("benchmark")) or {}

    rob = final_eval.robustness or {}
    stress = (rob.get("stress_val") or {}).get("net") or {}
    top2 = rob.get("top2_concentration") or {}
    pert = rob.get("param_perturbation") or {}

    kept_rounds = [e for e in ledger if e.status in ("BASELINE", "KEEP")]
    discard_rounds = [e for e in ledger if e.status == "DISCARD"]
    error_rounds = [e for e in ledger if e.status == "ERROR"]

    hold_verdict = "盲测表现稳健"
    if not hold.get("holdout_causal_ok", True):
        hold_verdict = "⚠️ 警告：跨 Holdout 边界检测到前视偏差！"
    elif m_hold.get("sharpe") is not None and m_val.get("sharpe") is not None:
        if float(m_hold["sharpe"]) < 0.3 * float(m_val["sharpe"]):
            hold_verdict = "⚠️ 提示：Holdout 盲测较 Val 明显衰减，需警惕阶段性失效或过拟合"
        elif float(m_hold["sharpe"]) >= 0.7 * float(m_val["sharpe"]):
            hold_verdict = "✅ Holdout 盲测与 Val 一致性良好"

    lines = [
        f"# Quant AutoResearch 终版研究报告 — {topic.name}",
        "",
        f"- **课题 ID**：`{topic.slug}`",
        f"- **生成时间**：`{_now_str()}`",
        f"- **优胜策略**：{final_eval.strategy_name}",
        f"- **核心假设**：{final_eval.strategy_hypothesis}",
        f"- **迭代统计**：总计 `{len(ledger)}` 轮（含基线）— 保留 `{len(kept_rounds)}` / 淘汰 `{len(discard_rounds)}` / 异常 `{len(error_rounds)}`",
        f"- **盲测结论**：{hold_verdict}",
        f"- **TradingView 可视化**：`http://127.0.0.1:8765/?exp={exp_id}`（已同步至 `experiments/{exp_id}/` 与 `experiments/LOG.md`）",
        "",
        "## 1. IS / Val / Holdout（盲测）/ 全期 核心指标对比",
        "",
        "| 区间 | 净年化 (Net CAGR) | 净夏普 | 最大回撤 | Calmar | 年换手 | 基准年化 | 基准最大回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **IS** (`{topic.start_date}` ~ `<{topic.val_start}`) | {_fmt_pct(m_is.get('cagr'))} | {_fmt_num(m_is.get('sharpe'))} | {_fmt_pct(m_is.get('max_drawdown'))} | {_fmt_num(m_is.get('calmar'))} | {_fmt_pct(m_is.get('annual_turnover'))} | {_fmt_pct(((final_eval.metrics.get('is') or {}).get('benchmark') or {}).get('cagr'))} | {_fmt_pct(((final_eval.metrics.get('is') or {}).get('benchmark') or {}).get('max_drawdown'))} |",
        f"| **Val** (`{topic.val_start}` ~ `<{topic.holdout_start}`) | {_fmt_pct(m_val.get('cagr'))} | {_fmt_num(m_val.get('sharpe'))} | {_fmt_pct(m_val.get('max_drawdown'))} | {_fmt_num(m_val.get('calmar'))} | {_fmt_pct(m_val.get('annual_turnover'))} | {_fmt_pct(((final_eval.metrics.get('val') or {}).get('benchmark') or {}).get('cagr'))} | {_fmt_pct(((final_eval.metrics.get('val') or {}).get('benchmark') or {}).get('max_drawdown'))} |",
        f"| **Holdout 盲测** (`{topic.holdout_start}`+) | {_fmt_pct(m_hold.get('cagr'))} | {_fmt_num(m_hold.get('sharpe'))} | {_fmt_pct(m_hold.get('max_drawdown'))} | {_fmt_num(m_hold.get('calmar'))} | {_fmt_pct(m_hold.get('annual_turnover'))} | {_fmt_pct(m_hold_bench.get('cagr'))} | {_fmt_pct(m_hold_bench.get('max_drawdown'))} |",
        f"| **全期 Net** | {_fmt_pct(m_full.get('cagr'))} | {_fmt_num(m_full.get('sharpe'))} | {_fmt_pct(m_full.get('max_drawdown'))} | {_fmt_num(m_full.get('calmar'))} | {_fmt_pct(m_full.get('annual_turnover'))} | {_fmt_pct(m_full_bench.get('cagr'))} | {_fmt_pct(m_full_bench.get('max_drawdown'))} |",
        f"| **全期 Gross (免佣)** | {_fmt_pct(m_full_gross.get('cagr'))} | {_fmt_num(m_full_gross.get('sharpe'))} | {_fmt_pct(m_full_gross.get('max_drawdown'))} | {_fmt_num(m_full_gross.get('calmar'))} | - | - | - |",
        "",
        "## 2. 稳健性与防过拟合体检",
        "",
        f"- **因果前缀一致性（防未来函数）**：`{'PASS' if rob.get('causal_ok') else 'FAIL'}`（Dev 边界最大差异 `{rob.get('causal_max_diff')}`，Holdout 边界最大差异 `{hold.get('holdout_boundary_max_diff')}`）",
        f"- **2x 摩擦成本压力测试（单边 {topic.stress_cost_bps_one_way:.0f} bps）**：Val 净年化 `{_fmt_pct(stress.get('cagr'))}` / Val 夏普 `{_fmt_num(stress.get('sharpe'))}`",
        f"- **盈利集中度检验**：Top-2 盈利交易占总正盈利 `{_fmt_pct(top2.get('top2_pnl_share'))}`，剔除后近似全期年化 `{_fmt_pct(top2.get('cagr_without_top2_approx'))}`",
        f"- **参数 ±15% 扰动稳定性**：测试 `{pert.get('tested', 0)}` 组，Val 夏普中位数 `{_fmt_num(pert.get('median_val_sharpe'))}` / 最小值 `{_fmt_num(pert.get('min_val_sharpe'))}` / 稳定比 `{_fmt_num(pert.get('stability_ratio'))}`",
        "",
        "## 3. 策略进化路径（全部保留节点）",
        "",
        "| 轮次 | 状态 | 综合分 | Val年化 | Val夏普 | Val回撤 | 假设与核心改动 |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for e in kept_rounds:
        lines.append(
            f"| {e.round_num} | {e.status} | {e.score:.3f} | {_fmt_pct(e.val_cagr)} | "
            f"{_fmt_num(e.val_sharpe)} | {_fmt_pct(e.val_max_dd)} | {e.hypothesis}（{e.change_summary}） |"
        )

    yearly_full = hold.get("yearly_full") or []
    if yearly_full:
        lines.extend(
            [
                "",
                "## 4. 分年度收益（全期含 Holdout）",
                "",
                "| 年份 | 净收益 | 基准收益 | 超额 | 当年最大回撤 |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for yr in yearly_full:
            lines.append(
                f"| {yr['year']} | {_fmt_pct(yr.get('net'))} | {_fmt_pct(yr.get('benchmark'))} | "
                f"{_fmt_pct(yr.get('excess'))} | {_fmt_pct(yr.get('max_dd'))} |"
            )

    lines.extend(
        [
            "",
            "## 5. 最终优胜策略参数",
            "",
            "```json",
            json.dumps(final_eval.params, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )

    out_path = topic_dir / "FINAL_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


class ResearchRunner:
    """Executes an autonomous multi-round strategy optimization loop for a topic."""

    def __init__(
        self,
        topic_dir: Path,
        backend: LLMBackend | None = None,
        max_rounds: int | None = None,
        auto_finalize: bool = True,
    ) -> None:
        self.topic_dir = topic_dir.resolve()
        self.topic_config_path = self.topic_dir / "topic.json"
        self.program_path = self.topic_dir / "program.md"
        self.best_strategy_path = self.topic_dir / "best_strategy.py"
        self.candidate_strategy_path = self.topic_dir / "candidate_strategy.py"
        self.baseline_strategy_path = self.topic_dir / "baseline_strategy.py"
        self.ledger_path = self.topic_dir / "ledger.jsonl"
        self.state_path = self.topic_dir / "state.json"
        self.stop_file = self.topic_dir / "STOP"
        self.history_dir = self.topic_dir / "history"
        self.scratch_dir = self.topic_dir / "_agent_scratch"

        self.topic = TopicConfig.load(self.topic_config_path)
        self.backend = backend
        self.max_rounds = max_rounds if max_rounds is not None else self.topic.max_rounds
        self.auto_finalize = auto_finalize

        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str) -> None:
        print(f"[{_now_str()}] [{self.topic.slug}] {msg}", flush=True)

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = _now_str()
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_or_init_best(self, preserve_candidate: bool = False) -> tuple[EvaluationResult, list[LedgerEntry]]:
        if not self.best_strategy_path.exists():
            if not self.baseline_strategy_path.exists():
                raise FileNotFoundError(
                    f"Missing baseline_strategy.py or best_strategy.py in {self.topic_dir}"
                )
            shutil.copy2(self.baseline_strategy_path, self.best_strategy_path)
        if not preserve_candidate or not self.candidate_strategy_path.exists():
            shutil.copy2(self.best_strategy_path, self.candidate_strategy_path)

        ledger = read_ledger(self.ledger_path)
        eval_out = self.scratch_dir / "eval_baseline.json"
        best_eval = run_judge_subprocess(
            self.topic_config_path,
            self.best_strategy_path,
            eval_out,
            timeout_sec=self.topic.eval_timeout_sec,
        )

        if not ledger:
            snap = self.history_dir / "round_000_baseline.py"
            shutil.copy2(self.best_strategy_path, snap)
            ms = _extract_metrics_summary(best_eval)
            entry = LedgerEntry(
                round_num=0,
                timestamp=_now_str(),
                status="BASELINE" if best_eval.ok else "ERROR",
                hypothesis=best_eval.strategy_hypothesis or "初始基线策略",
                change_summary="Baseline evaluation",
                score=best_eval.score,
                best_score_after=best_eval.score,
                passed_gates=best_eval.passed_gates,
                target_met=best_eval.target_met,
                gate_failures=best_eval.gate_failures,
                snapshot_file=str(snap.relative_to(self.topic_dir)),
                error=best_eval.error,
                diagnosis_note=_make_diagnosis_note(best_eval),
                **ms,
            )
            append_ledger(self.ledger_path, entry)
            ledger.append(entry)
            self._log(
                f"Round 0 BASELINE: score={best_eval.score:.4f}, gates={best_eval.passed_gates}, "
                f"Val CAGR={_fmt_pct(ms['val_cagr'])}, Val Sharpe={_fmt_num(ms['val_sharpe'])}"
            )
        else:
            self._log(
                f"Resuming from existing ledger ({len(ledger)} entries). "
                f"Current best score={best_eval.score:.4f}, gates={best_eval.passed_gates}."
            )
        return best_eval, ledger

    def step(self, hypothesis: str, change_summary: str) -> dict[str, Any]:
        """Evaluate current `candidate_strategy.py` as one Antigravity-driven research round.

        Enforces AST safety, immutable Judge (Holdout hidden), causal prefix check,
        KEEP/DISCARD rollback, snapshot archiving, ledger append, and PROGRESS.md update.
        """
        best_eval, ledger = self._load_or_init_best(preserve_candidate=True)
        r = (ledger[-1].round_num + 1) if ledger else 1

        stagnation = 0
        for e in reversed(ledger):
            if e.status in ("KEEP", "BASELINE"):
                break
            stagnation += 1

        if not self.candidate_strategy_path.exists():
            raise FileNotFoundError(f"Missing candidate_strategy.py in {self.topic_dir}")

        cand_code = self.candidate_strategy_path.read_text(encoding="utf-8")
        safety = check_strategy_source(cand_code)

        if not safety.ok:
            stagnation += 1
            bad_snap = self.history_dir / f"round_{r:03d}_rejected_ast.py"
            bad_snap.write_text(cand_code, encoding="utf-8")
            shutil.copy2(self.best_strategy_path, self.candidate_strategy_path)
            cand_eval = EvaluationResult(
                ok=False,
                score=-1e9,
                passed_gates=False,
                target_met=False,
                gate_failures=[f"AST_SAFETY: {e}" for e in safety.errors],
                error="; ".join(safety.errors),
            )
            status = "DISCARD"
            snap = bad_snap
        else:
            eval_out = self.scratch_dir / f"eval_r{r:03d}.json"
            cand_eval = run_judge_subprocess(
                self.topic_config_path,
                self.candidate_strategy_path,
                eval_out,
                timeout_sec=self.topic.eval_timeout_sec,
            )
            if _is_better_candidate(cand_eval, best_eval):
                status = "KEEP"
                stagnation = 0
                best_eval = cand_eval
                shutil.copy2(self.candidate_strategy_path, self.best_strategy_path)
                snap = self.history_dir / f"round_{r:03d}_keep.py"
                shutil.copy2(self.candidate_strategy_path, snap)
            else:
                status = "DISCARD" if cand_eval.ok else "ERROR"
                stagnation += 1
                snap = self.history_dir / f"round_{r:03d}_{status.lower()}.py"
                shutil.copy2(self.candidate_strategy_path, snap)
                shutil.copy2(self.best_strategy_path, self.candidate_strategy_path)

        ms = _extract_metrics_summary(cand_eval)
        entry = LedgerEntry(
            round_num=r,
            timestamp=_now_str(),
            status=status,
            hypothesis=hypothesis,
            change_summary=change_summary,
            score=cand_eval.score,
            best_score_after=best_eval.score,
            passed_gates=cand_eval.passed_gates,
            target_met=cand_eval.target_met,
            gate_failures=cand_eval.gate_failures,
            snapshot_file=str(snap.relative_to(self.topic_dir)),
            error=cand_eval.error,
            diagnosis_note=_make_diagnosis_note(cand_eval),
            **ms,
        )
        append_ledger(self.ledger_path, entry)
        ledger.append(entry)

        state = {
            "topic": self.topic.slug,
            "status": "interactive",
            "pid": None,
            "backend": "antigravity",
            "current_round": r,
            "max_rounds": max(self.topic.max_rounds, r),
            "stagnation": stagnation,
            "best_score": best_eval.score,
            "best_passed_gates": best_eval.passed_gates,
            "best_target_met": best_eval.target_met,
            "stop_reason": "",
        }
        self._save_state(state)
        write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)

        return {
            "round": r,
            "decision": status,
            "stagnation": stagnation,
            "paradigm_shift_recommended": stagnation >= self.topic.paradigm_shift_after,
            "candidate_score": cand_eval.score,
            "best_score": best_eval.score,
            "passed_gates": cand_eval.passed_gates,
            "target_met": cand_eval.target_met,
            "gate_failures": cand_eval.gate_failures,
            "metrics_summary": ms,
            "diagnostics": cand_eval.diagnostics,
            "robustness": {
                "causal_ok": (cand_eval.robustness or {}).get("causal_ok"),
                "stress_val_net": ((cand_eval.robustness or {}).get("stress_val") or {}).get("net"),
                "top2_concentration": (cand_eval.robustness or {}).get("top2_concentration"),
                "param_perturbation": (cand_eval.robustness or {}).get("param_perturbation"),
            },
            "error": cand_eval.error,
        }

    def finalize(self, exp_id: str | None = None) -> tuple[EvaluationResult, Path]:
        """Unlock Holdout blind test once, export to experiments/, and generate FINAL_REPORT.md."""
        if not self.best_strategy_path.exists():
            raise FileNotFoundError(f"No best_strategy.py found in {self.topic_dir}")

        date_prefix = datetime.now().strftime("%Y%m%d")
        final_exp_id = exp_id or f"{date_prefix}_auto_{self.topic.slug}"
        ledger = read_ledger(self.ledger_path)

        self._log(f"Unlocking Holdout ({self.topic.holdout_start}+) and exporting to experiments/{final_exp_id} ...")
        eval_out = self.scratch_dir / "eval_finalize.json"
        final_eval = run_judge_subprocess(
            self.topic_config_path,
            self.best_strategy_path,
            eval_out,
            timeout_sec=max(self.topic.eval_timeout_sec, 120),
            unlock_holdout=True,
            export_exp_id=final_exp_id,
            conclusion=f"AutoResearch 优胜策略（共 {len(ledger)} 轮，Holdout 起点 {self.topic.holdout_start}）",
        )
        if not final_eval.ok:
            raise RuntimeError(f"Finalization failed: {final_eval.error}")

        # Copy winning strategy into experiments/<exp_id>/strategy.py for reproducibility
        exp_dir = WORKSPACE_ROOT / "experiments" / final_exp_id
        if exp_dir.exists():
            shutil.copy2(self.best_strategy_path, exp_dir / "strategy.py")

        report_path = write_final_report(self.topic_dir, self.topic, final_eval, ledger, final_exp_id)
        (self.topic_dir / "final_eval.json").write_text(
            json.dumps(final_eval.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._log(f"FINAL_REPORT written to {report_path}")
        return final_eval, report_path

    def run(self) -> dict[str, Any]:
        if self.backend is None:
            raise ValueError("ResearchRunner requires an LLMBackend to execute rounds.")

        if self.stop_file.exists():
            self.stop_file.unlink()

        best_eval, ledger = self._load_or_init_best(preserve_candidate=False)
        start_round = (ledger[-1].round_num + 1) if ledger else 1
        end_round = start_round + self.max_rounds - 1

        # Count trailing stagnation from ledger
        stagnation = 0
        for e in reversed(ledger):
            if e.status in ("KEEP", "BASELINE"):
                break
            stagnation += 1

        state: dict[str, Any] = {
            "topic": self.topic.slug,
            "status": "running",
            "pid": os.getpid(),
            "backend": self.backend.name,
            "current_round": start_round - 1,
            "max_rounds": end_round,
            "stagnation": stagnation,
            "best_score": best_eval.score,
            "best_passed_gates": best_eval.passed_gates,
            "best_target_met": best_eval.target_met,
            "started_at": _now_str(),
            "stop_reason": "",
        }
        self._save_state(state)
        write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)

        program_md = self.program_path.read_text(encoding="utf-8") if self.program_path.exists() else self.topic.description
        stop_reason = "completed_max_rounds"

        try:
            for r in range(start_round, end_round + 1):
                if self.stop_file.exists():
                    stop_reason = "stopped_by_user"
                    self._log("STOP sentinel detected; exiting loop gracefully.")
                    break
                if stagnation >= self.topic.max_stagnation:
                    stop_reason = f"max_stagnation_reached ({stagnation})"
                    self._log(f"Reached max_stagnation={self.topic.max_stagnation}; ending optimization loop.")
                    break
                if self.topic.stop_on_target_met and best_eval.target_met:
                    stop_reason = "target_met"
                    self._log("Target thresholds met; stopping early per topic.stop_on_target_met.")
                    break

                state["current_round"] = r
                self._save_state(state)
                self._log(f"--- Round {r}/{end_round} (stagnation={stagnation}) ---")

                best_code = self.best_strategy_path.read_text(encoding="utf-8")
                prompt = build_research_prompt(
                    topic=self.topic,
                    program_md=program_md,
                    best_code=best_code,
                    best_eval=best_eval,
                    ledger=ledger,
                    round_num=r,
                    stagnation=stagnation,
                )

                # 1. Propose candidate via LLM backend
                try:
                    proposal = self.backend.propose(prompt, r, self.scratch_dir)
                except Exception as exc:
                    stagnation += 1
                    entry = LedgerEntry(
                        round_num=r,
                        timestamp=_now_str(),
                        status="ERROR",
                        hypothesis="LLM 调用失败",
                        change_summary="",
                        score=-1e9,
                        best_score_after=best_eval.score,
                        passed_gates=False,
                        target_met=False,
                        error=str(exc),
                        diagnosis_note=f"后端异常: {str(exc)[:120]}",
                    )
                    append_ledger(self.ledger_path, entry)
                    ledger.append(entry)
                    state["stagnation"] = stagnation
                    self._save_state(state)
                    write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)
                    self._log(f"Round {r} backend error: {exc}")
                    continue

                # 2. Static AST safety check (blocks file I/O, Holdout peeking, arbitrary imports)
                safety = check_strategy_source(proposal.code)
                if not safety.ok:
                    stagnation += 1
                    bad_snap = self.history_dir / f"round_{r:03d}_rejected_ast.py"
                    bad_snap.write_text(proposal.code, encoding="utf-8")
                    entry = LedgerEntry(
                        round_num=r,
                        timestamp=_now_str(),
                        status="DISCARD",
                        hypothesis=proposal.hypothesis,
                        change_summary=proposal.change_summary,
                        score=-1e9,
                        best_score_after=best_eval.score,
                        passed_gates=False,
                        target_met=False,
                        gate_failures=[f"AST_SAFETY: {e}" for e in safety.errors],
                        snapshot_file=str(bad_snap.relative_to(self.topic_dir)),
                        diagnosis_note="安全检查拦截: " + "; ".join(safety.errors[:2]),
                    )
                    append_ledger(self.ledger_path, entry)
                    ledger.append(entry)
                    state["stagnation"] = stagnation
                    self._save_state(state)
                    write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)
                    self._log(f"Round {r} REJECTED by AST safety guard: {safety.errors}")
                    continue

                # 3. Write candidate & run immutable judge subprocess
                self.candidate_strategy_path.write_text(proposal.code, encoding="utf-8")
                eval_out = self.scratch_dir / f"eval_r{r:03d}.json"
                cand_eval = run_judge_subprocess(
                    self.topic_config_path,
                    self.candidate_strategy_path,
                    eval_out,
                    timeout_sec=self.topic.eval_timeout_sec,
                )

                # 4. Decide KEEP vs DISCARD (with automatic rollback)
                keep = _is_better_candidate(cand_eval, best_eval)
                ms = _extract_metrics_summary(cand_eval)
                if keep:
                    status = "KEEP"
                    stagnation = 0
                    best_eval = cand_eval
                    shutil.copy2(self.candidate_strategy_path, self.best_strategy_path)
                    snap = self.history_dir / f"round_{r:03d}_keep.py"
                    shutil.copy2(self.candidate_strategy_path, snap)
                    self._log(
                        f"Round {r} KEEP! score={cand_eval.score:.4f} (gates={cand_eval.passed_gates}) | "
                        f"Val CAGR={_fmt_pct(ms['val_cagr'])}, Val Sharpe={_fmt_num(ms['val_sharpe'])} | {proposal.hypothesis}"
                    )
                else:
                    status = "DISCARD" if cand_eval.ok else "ERROR"
                    stagnation += 1
                    snap = self.history_dir / f"round_{r:03d}_{status.lower()}.py"
                    shutil.copy2(self.candidate_strategy_path, snap)
                    # Rollback candidate_strategy.py to best_strategy.py
                    shutil.copy2(self.best_strategy_path, self.candidate_strategy_path)
                    self._log(
                        f"Round {r} {status} (rolled back). score={cand_eval.score:.4f} vs best={best_eval.score:.4f} | "
                        f"{_make_diagnosis_note(cand_eval)}"
                    )

                entry = LedgerEntry(
                    round_num=r,
                    timestamp=_now_str(),
                    status=status,
                    hypothesis=proposal.hypothesis,
                    change_summary=proposal.change_summary,
                    score=cand_eval.score,
                    best_score_after=best_eval.score,
                    passed_gates=cand_eval.passed_gates,
                    target_met=cand_eval.target_met,
                    gate_failures=cand_eval.gate_failures,
                    snapshot_file=str(snap.relative_to(self.topic_dir)),
                    error=cand_eval.error,
                    diagnosis_note=_make_diagnosis_note(cand_eval),
                    **ms,
                )
                append_ledger(self.ledger_path, entry)
                ledger.append(entry)

                state["stagnation"] = stagnation
                state["best_score"] = best_eval.score
                state["best_passed_gates"] = best_eval.passed_gates
                state["best_target_met"] = best_eval.target_met
                self._save_state(state)
                write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)

            # Loop ended -> finalize if requested and not forcefully aborted with failed baseline
            if self.auto_finalize and best_eval.ok:
                final_eval, report_path = self.finalize()
                state["final_report"] = str(report_path.relative_to(WORKSPACE_ROOT))
                state["exported_exp_id"] = (final_eval.holdout or {}).get("exported_exp_id")

            state["status"] = "stopped" if stop_reason == "stopped_by_user" else "completed"
            state["stop_reason"] = stop_reason
            self._save_state(state)
            write_progress_markdown(self.topic_dir, self.topic, state, ledger, best_eval)
            self._log(f"Research loop finished: status={state['status']}, reason={stop_reason}")
            return state
        except Exception as exc:
            state["status"] = "failed"
            state["stop_reason"] = f"unhandled_exception: {exc}"
            self._save_state(state)
            self._log(f"FATAL runner error: {exc}")
            raise


# ---------------------------------------------------------------------------
# Topic scaffolding templates & daemon lifecycle CLI
# ---------------------------------------------------------------------------

def _resolve_topic_dir(topic_arg: str) -> Path:
    p = Path(topic_arg)
    if p.exists() and (p / "topic.json").exists():
        return p.resolve()
    return (TOPICS_DIR / topic_arg).resolve()


def cmd_init(args: argparse.Namespace) -> None:
    slug = args.topic.strip()
    tdir = (TOPICS_DIR / slug).resolve()
    if (tdir / "topic.json").exists() and not args.force:
        raise SystemExit(f"Topic already exists: {tdir} (pass --force to overwrite)")
    tdir.mkdir(parents=True, exist_ok=True)

    symbols = args.symbols or ["CN_ETF:510300", "CN_ETF:159915", "CN_ETF:513100", "CN_ETF:518880", "CN_ETF:511010"]
    bench = args.benchmark or symbols[0]
    cfg = TopicConfig(
        slug=slug,
        name=args.name or f"AutoResearch Topic: {slug}",
        description=args.description or f"Automated strategy optimization over {', '.join(symbols)}.",
        symbols=symbols,
        benchmark_symbol=bench,
        benchmark_name=bench,
        start_date=args.start_date,
        val_start=args.val_start,
        holdout_start=args.holdout_start,
        end_date=args.end_date,
        max_rounds=args.max_rounds,
    )
    cfg.save(tdir / "topic.json")

    program_text = f"""# 研究任务书：{cfg.name}

## 标的池
- 交易标的：`{', '.join(symbols)}`
- 基准：`{bench}`

## 时间切分
- IS：`{cfg.start_date}` ~ `< {cfg.val_start}`
- Val：`{cfg.val_start}` ~ `< {cfg.holdout_start}`
- Holdout（封存盲测）：`{cfg.holdout_start}` 起

## 目标与约束
- Val 净年化 ≥ {cfg.target_val_cagr*100:.0f}%，Val 净夏普 ≥ {cfg.target_val_sharpe:.2f}，最大回撤优于 {cfg.max_drawdown_limit*100:.0f}%；
- 严格防未来函数，每轮仅做 1 个清晰可证伪的机制假设。
"""
    (tdir / "program.md").write_text(program_text, encoding="utf-8")

    # Simple equal-weight MA60 trend baseline compatible with any universe
    baseline_code = f'''"""Auto-scaffolded baseline strategy for {slug}."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STRATEGY_NAME = "MA60 趋势过滤等权基线"
STRATEGY_HYPOTHESIS = "对标的池内收盘价站上MA60的资产等权配置，其余保持现金，作为初始基线。"

DEFAULT_PARAMS: dict[str, int | float] = {{
    "ma_window": 60,
    "mom_window": 20,
}}


def generate_signals(
    bars: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    ma_w = max(5, int(round(cfg["ma_window"])))
    mom_w = max(5, int(round(cfg["mom_window"])))

    symbols = list(bars.keys())
    close = pd.concat({{s: bars[s]["close"].astype(float) for s in symbols}}, axis=1).sort_index().ffill().dropna()
    ma = close.rolling(ma_w).mean()
    mom = close.pct_change(mom_w)

    cond = (close > ma) & (mom > 0.0)
    active_cnt = cond.sum(axis=1)
    weights = cond.astype(float).div(active_cnt.replace(0, np.nan), axis=0).fillna(0.0)
    reasons = pd.DataFrame("", index=close.index, columns=symbols)
    indicators = {{s: {{f"MA{{ma_w}}": ma[s]}} for s in symbols}}
    return {{"weights": weights, "reasons": reasons, "indicators": indicators, "params": {{"ma_window": ma_w, "mom_window": mom_w}}}}
'''
    (tdir / "baseline_strategy.py").write_text(baseline_code, encoding="utf-8")
    print(f"Initialized topic at {tdir}")


def cmd_list(_args: argparse.Namespace) -> None:
    if not TOPICS_DIR.exists():
        print("No research topics found yet.")
        return
    rows = []
    for tdir in sorted(TOPICS_DIR.iterdir()):
        cfg_path = tdir / "topic.json"
        if not cfg_path.exists():
            continue
        cfg = TopicConfig.load(cfg_path)
        st = json.loads((tdir / "state.json").read_text(encoding="utf-8")) if (tdir / "state.json").exists() else {}
        pid = st.get("pid")
        alive = _pid_alive(pid) if st.get("status") == "running" else False
        status = "running" if alive else (st.get("status") or "ready")
        rows.append(
            f"- {cfg.slug:26s} | status={status:9s} | rounds={st.get('current_round', 0):2d}/{st.get('max_rounds', cfg.max_rounds):2d} "
            f"| best_score={_fmt_num(st.get('best_score'), 3):>6s} | {cfg.name}"
        )
    if not rows:
        print("No research topics found yet.")
    else:
        print("\n".join(rows))


def cmd_start(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    if not (tdir / "topic.json").exists():
        raise SystemExit(f"Topic not found: {tdir}")

    # Prevent duplicate daemon on the same topic
    pid_path = tdir / "runner.pid"
    if pid_path.exists():
        try:
            old_pid = int(pid_path.read_text(encoding="utf-8").strip())
            if _pid_alive(old_pid):
                print(f"Topic '{tdir.name}' is ALREADY running (PID={old_pid}). Use `status` or `stop` first.")
                return
        except Exception:
            pass

    log_path = tdir / "runner.log"
    cmd = [
        sys.executable,
        "-m",
        "research.runner",
        "run",
        "--topic",
        str(tdir),
        "--backend",
        args.backend,
    ]
    if args.max_rounds is not None:
        cmd.extend(["--max-rounds", str(args.max_rounds)])
    if args.model:
        cmd.extend(["--model", args.model])
    if args.base_url:
        cmd.extend(["--base-url", args.base_url])
    if args.llm_timeout is not None:
        cmd.extend(["--llm-timeout", str(args.llm_timeout)])
    if args.no_finalize:
        cmd.append("--no-finalize")

    log_f = log_path.open("a", encoding="utf-8")
    log_f.write(f"\n===== DETACHED START [{_now_str()}] cmd={' '.join(cmd)} =====\n")
    log_f.flush()

    proc = subprocess.Popen(
        cmd,
        cwd=str(WORKSPACE_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    print(f"Started detached AutoResearch daemon for '{tdir.name}'")
    print(f"  PID      : {proc.pid}")
    print(f"  Backend  : {args.backend}")
    print(f"  Log file : {log_path}")
    print(f"  Progress : {tdir / 'PROGRESS.md'}")
    print(f"  Check    : uv run python -m research.runner status --topic {tdir.name}")
    print(f"  Stop     : uv run python -m research.runner stop --topic {tdir.name}")


def cmd_run(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    pid_path = tdir / "runner.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        backend = build_backend(
            backend=args.backend,
            model=args.model,
            base_url=args.base_url,
            timeout_sec=args.llm_timeout,
        )
        runner = ResearchRunner(
            topic_dir=tdir,
            backend=backend,
            max_rounds=args.max_rounds,
            auto_finalize=not args.no_finalize,
        )
        runner.run()
    finally:
        if pid_path.exists():
            try:
                if int(pid_path.read_text(encoding="utf-8").strip()) == os.getpid():
                    pid_path.unlink()
            except Exception:
                pass


def cmd_status(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    if not (tdir / "topic.json").exists():
        raise SystemExit(f"Topic not found: {tdir}")
    st = json.loads((tdir / "state.json").read_text(encoding="utf-8")) if (tdir / "state.json").exists() else {}
    pid = st.get("pid")
    if not pid and (tdir / "runner.pid").exists():
        try:
            pid = int((tdir / "runner.pid").read_text(encoding="utf-8").strip())
        except Exception:
            pid = None
    alive = _pid_alive(pid)
    ledger = read_ledger(tdir / "ledger.jsonl")

    print(f"Topic      : {tdir.name}")
    print(f"Status     : {st.get('status', 'ready')} (process {'ALIVE' if alive else 'NOT RUNNING'}, pid={pid})")
    print(f"Backend    : {st.get('backend', '-')}")
    print(f"Rounds     : {st.get('current_round', 0)} / {st.get('max_rounds', '-')} (ledger entries: {len(ledger)})")
    print(f"Stagnation : {st.get('stagnation', 0)}")
    print(f"Best Score : {_fmt_num(st.get('best_score'), 4)} | gates={st.get('best_passed_gates')} | target_met={st.get('best_target_met')}")
    print(f"Updated At : {st.get('updated_at', '-')}")
    if st.get("exported_exp_id"):
        print(f"Viewer URL : http://127.0.0.1:8765/?exp={st['exported_exp_id']}")
    if st.get("stop_reason"):
        print(f"Stop Reason: {st['stop_reason']}")

    log_path = tdir / "runner.log"
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:]
        if tail:
            print("\n--- Recent Log ---")
            print("\n".join(tail))


def cmd_stop(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    if not (tdir / "topic.json").exists():
        raise SystemExit(f"Topic not found: {tdir}")
    (tdir / "STOP").write_text(f"stop requested at {_now_str()}\n", encoding="utf-8")
    pid = None
    if (tdir / "runner.pid").exists():
        try:
            pid = int((tdir / "runner.pid").read_text(encoding="utf-8").strip())
        except Exception:
            pid = None
    if args.force and pid and _pid_alive(pid):
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to PID {pid} and created STOP sentinel.")
    else:
        print(f"Created STOP sentinel at {tdir / 'STOP'}. Daemon (PID={pid}) will exit cleanly after current round.")


def cmd_step(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    runner = ResearchRunner(topic_dir=tdir, backend=None, auto_finalize=False)
    out = runner.step(hypothesis=args.hypothesis, change_summary=args.change)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_finalize(args: argparse.Namespace) -> None:
    tdir = _resolve_topic_dir(args.topic)
    runner = ResearchRunner(topic_dir=tdir, backend=None, auto_finalize=True)
    final_eval, report_path = runner.finalize(exp_id=args.exp_id)
    exp_id = (final_eval.holdout or {}).get("exported_exp_id")
    print(f"Finalized topic '{tdir.name}'.")
    print(f"  FINAL_REPORT : {report_path}")
    if exp_id:
        print(f"  Viewer URL   : http://127.0.0.1:8765/?exp={exp_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DayDayUp Standalone Quant AutoResearch Runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all research topics and statuses")
    p_list.set_defaults(func=cmd_list)

    p_init = sub.add_parser("init", help="Scaffold a new research topic directory")
    p_init.add_argument("--topic", required=True, help="New topic slug under research/topics/")
    p_init.add_argument("--name", default=None)
    p_init.add_argument("--description", default=None)
    p_init.add_argument("--symbols", nargs="+", default=None, help="Trading symbols, e.g. HK:00700 HK:01810")
    p_init.add_argument("--benchmark", default=None)
    p_init.add_argument("--start-date", default="2016-12-14")
    p_init.add_argument("--val-start", default="2022-01-01")
    p_init.add_argument("--holdout-start", default="2025-01-01")
    p_init.add_argument("--end-date", default=None)
    p_init.add_argument("--max-rounds", type=int, default=15)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    for name, fn in (("run", cmd_run), ("start", cmd_start)):
        p = sub.add_parser(name, help="Run loop in foreground (`run`) or detached background (`start`)")
        p.add_argument("--topic", required=True, help="Topic slug under research/topics/ or directory path")
        p.add_argument("--backend", default="auto", choices=["auto", "agy", "openai", "gemini", "mock"])
        p.add_argument("--model", default=None, help="Model override for OpenAI-compatible backend")
        p.add_argument("--base-url", default=None, help="Base URL override for OpenAI-compatible backend")
        p.add_argument("--max-rounds", type=int, default=None, help="Max rounds to run in this invocation")
        p.add_argument("--llm-timeout", type=int, default=300, help="Per-round LLM timeout in seconds")
        p.add_argument("--no-finalize", action="store_true", help="Do not auto-unlock Holdout at loop end")
        p.set_defaults(func=fn)

    p_status = sub.add_parser("status", help="Show daemon status and recent logs for a topic")
    p_status.add_argument("--topic", required=True)
    p_status.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Stop a running research daemon")
    p_stop.add_argument("--topic", required=True)
    p_stop.add_argument("--force", action="store_true", help="Send SIGTERM immediately")
    p_stop.set_defaults(func=cmd_stop)

    p_step = sub.add_parser("step", help="Evaluate candidate_strategy.py as one Antigravity-driven round")
    p_step.add_argument("--topic", required=True)
    p_step.add_argument("--hypothesis", required=True, help="Concise falsifiable hypothesis for this round")
    p_step.add_argument("--change", required=True, help="Concise summary of code change")
    p_step.set_defaults(func=cmd_step)

    p_fin = sub.add_parser("finalize", help="Unlock Holdout blind test and export TradingView report")
    p_fin.add_argument("--topic", required=True)
    p_fin.add_argument("--exp-id", default=None, help="Custom experiment ID under experiments/")
    p_fin.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
