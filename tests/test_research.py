"""Unit and integration tests for the standalone Quant AutoResearch framework."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from research.judge import evaluate_strategy
from research.llm_backends import MockBackend, StrategyProposal, parse_proposal_response
from research.runner import ResearchRunner
from research.safety import check_strategy_source
from research.schema import TopicConfig, read_ledger

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
STARTER_TOPIC_DIR = WORKSPACE_ROOT / "research" / "topics" / "cn_cross_asset_etf"


LOOKAHEAD_STRATEGY = '''"""Intentional lookahead strategy to verify causal prefix check."""
import numpy as np
import pandas as pd

STRATEGY_NAME = "Lookahead Cheater"
STRATEGY_HYPOTHESIS = "Peeks at future returns via shift(-5)."
DEFAULT_PARAMS = {"horizon": 5}

def generate_signals(bars, params=None):
    syms = list(bars.keys())
    close = pd.concat({s: bars[s]["close"].astype(float) for s in syms}, axis=1).sort_index().ffill().dropna()
    fut = close.pct_change(5).shift(-5).fillna(0.0)
    best = fut.idxmax(axis=1)
    weights = pd.DataFrame(0.0, index=close.index, columns=syms)
    for dt, sym in best.items():
        if fut.at[dt, sym] > 0:
            weights.at[dt, sym] = 1.0
    return {"weights": weights, "params": DEFAULT_PARAMS}
'''


IMPROVED_STRATEGY = '''"""Half-monthly dual-momentum + vol-target strategy."""
import numpy as np
import pandas as pd

STRATEGY_NAME = "半月双动量 + 18%目标波动率"
STRATEGY_HYPOTHESIS = "缩短动量响应窗口至10/20日并加入18%目标波动率定仓与国债防守，降低回撤并提升夏普。"
DEFAULT_PARAMS = {
    "lb_short": 10,
    "lb_long": 20,
    "ma_window": 60,
    "vol_target": 0.18,
}

RISK_SYMBOLS = ["CN_ETF:510300", "CN_ETF:159915", "CN_ETF:513100", "CN_ETF:518880"]
DEF_SYMBOL = "CN_ETF:511010"

def generate_signals(bars, params=None):
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)
    lb_s = max(3, int(round(cfg["lb_short"])))
    lb_l = max(lb_s + 2, int(round(cfg["lb_long"])))
    ma_w = max(10, int(round(cfg["ma_window"])))
    vt = max(0.05, float(cfg["vol_target"]))

    all_symbols = list(bars.keys())
    close = pd.concat({s: bars[s]["close"].astype(float) for s in all_symbols}, axis=1).sort_index().ffill().dropna()
    risk_cols = [s for s in RISK_SYMBOLS if s in close.columns]
    px = close[risk_cols]
    score = 0.5 * px.pct_change(lb_s) + 0.5 * px.pct_change(lb_l)
    ma = px.rolling(ma_w).mean()
    mom60 = px.pct_change(60)
    vol20 = px.pct_change().rolling(20).std() * np.sqrt(252.0)

    dates = close.index
    weights = pd.DataFrame(0.0, index=dates, columns=all_symbols)
    reasons = pd.DataFrame("", index=dates, columns=all_symbols)
    prev_w = pd.Series(0.0, index=all_symbols)
    prev_w[DEF_SYMBOL] = 1.0
    last_key = None

    for i in range(max(lb_l, ma_w, 60) + 2, len(dates)):
        dt = dates[i]
        key = (dt.year, dt.month, 1 if dt.day < 15 else 2)
        if key == last_key:
            weights.iloc[i] = prev_w.values
            continue
        last_key = key

        sc = score.iloc[i].dropna()
        valid = [
            s for s in sc.index
            if sc[s] > 0.0 and px.at[dt, s] > ma.at[dt, s] and np.isfinite(mom60.at[dt, s]) and mom60.at[dt, s] > 0.0
        ]
        new_w = pd.Series(0.0, index=all_symbols)
        if not valid:
            new_w[DEF_SYMBOL] = 1.0
            reasons.at[dt, DEF_SYMBOL] = "全风险资产转弱，国债防守"
        else:
            top_s = sc[valid].idxmax()
            v = float(vol20.at[dt, top_s]) if np.isfinite(vol20.at[dt, top_s]) else vt
            w_risk = min(1.0, round((vt / max(v, 1e-6)) * 20.0) / 20.0)
            new_w[top_s] = w_risk
            new_w[DEF_SYMBOL] = max(0.0, round(1.0 - w_risk, 4))
            reasons.at[dt, top_s] = f"半月双动量居首，目标波仓位{w_risk*100:.0f}%"
        weights.iloc[i] = new_w.values
        prev_w = new_w

    return {"weights": weights, "reasons": reasons, "params": {"lb_short": lb_s, "lb_long": lb_l, "ma_window": ma_w, "vol_target": vt}}
'''


class TestResearchFramework(unittest.TestCase):
    def test_ast_safety_guard(self) -> None:
        baseline_src = (STARTER_TOPIC_DIR / "baseline_strategy.py").read_text(encoding="utf-8")
        self.assertTrue(check_strategy_source(baseline_src).ok)

        bad_os = "import os\ndef generate_signals(bars, params=None): return {}\n"
        self.assertFalse(check_strategy_source(bad_os).ok)

        bad_open = "def generate_signals(bars, params=None):\n    open('data/x.parquet')\n    return {}\n"
        self.assertFalse(check_strategy_source(bad_open).ok)

        bad_read_parquet = (
            "import pandas as pd\ndef generate_signals(bars, params=None):\n"
            "    pd.read_parquet('data/CN_ETF_510300.parquet')\n    return {}\n"
        )
        self.assertFalse(check_strategy_source(bad_read_parquet).ok)

        missing_fn = "import numpy as np\nx = 1\n"
        self.assertFalse(check_strategy_source(missing_fn).ok)

    def test_parse_proposal_response(self) -> None:
        md = (
            "HYPOTHESIS: Add volatility scaling\n"
            "CHANGE_SUMMARY: Cap weight by 18% target vol\n\n"
            "```python\ndef generate_signals(bars, params=None):\n    return {}\n```\n"
        )
        p1 = parse_proposal_response(md, "test")
        self.assertEqual(p1.hypothesis, "Add volatility scaling")
        self.assertIn("def generate_signals", p1.code)

        js = '```json\n{"hypothesis": "h2", "change_summary": "c2", "code": "def generate_signals(bars, params=None): return {}"}\n```'
        p2 = parse_proposal_response(js, "test")
        self.assertEqual(p2.hypothesis, "h2")
        self.assertEqual(p2.change_summary, "c2")

    def test_judge_hides_holdout_and_catches_lookahead(self) -> None:
        topic = TopicConfig.load(STARTER_TOPIC_DIR / "topic.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Verify Holdout dates (>= holdout_start) are strictly hidden from strategy during loop
            spy_path = tmp_dir / "spy_holdout.py"
            spy_path.write_text(
                (
                    "import pandas as pd\n"
                    "def generate_signals(bars, params=None):\n"
                    "    for df in bars.values():\n"
                    "        assert df.index.max() < pd.Timestamp('2025-01-01'), f'Holdout leaked: {df.index.max()}'\n"
                    "    syms = list(bars.keys())\n"
                    "    idx = bars[syms[0]].index\n"
                    "    w = pd.DataFrame(0.0, index=idx, columns=syms)\n"
                    "    w[syms[-1]] = 1.0\n"
                    "    return {'weights': w}\n"
                ),
                encoding="utf-8",
            )
            ev_spy = evaluate_strategy(topic, spy_path, unlock_holdout=False)
            self.assertTrue(ev_spy.ok, msg=ev_spy.error)
            self.assertIsNone(ev_spy.holdout)

            # 2. Verify lookahead bias is automatically caught by causal prefix invariance check
            cheat_path = tmp_dir / "cheat.py"
            cheat_path.write_text(LOOKAHEAD_STRATEGY, encoding="utf-8")
            ev_cheat = evaluate_strategy(topic, cheat_path, unlock_holdout=False)
            self.assertTrue(ev_cheat.ok)
            self.assertFalse(ev_cheat.passed_gates)
            self.assertLess(ev_cheat.score, -1e8)
            self.assertTrue(any("LOOKAHEAD" in f for f in ev_cheat.gate_failures))

    def test_runner_full_loop_with_keep_discard_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "test_topic"
            shutil.copytree(STARTER_TOPIC_DIR, tdir)

            bad_ast = StrategyProposal(
                hypothesis="Malicious attempt to read data dir",
                change_summary="Imports os",
                code="import os\ndef generate_signals(bars, params=None): return {}\n",
                raw_response="",
                backend_name="mock",
            )
            lookahead = StrategyProposal(
                hypothesis="Try lookahead signal",
                change_summary="Uses shift(-5)",
                code=LOOKAHEAD_STRATEGY,
                raw_response="",
                backend_name="mock",
            )
            improved = StrategyProposal(
                hypothesis="半月双动量+18%目标波动率定仓",
                change_summary="缩短动量至10/20日+60日动量确认+目标波动率定仓",
                code=IMPROVED_STRATEGY,
                raw_response="",
                backend_name="mock",
            )
            backend = MockBackend(proposals=[bad_ast, lookahead, improved])

            runner = ResearchRunner(
                topic_dir=tdir,
                backend=backend,
                max_rounds=3,
                auto_finalize=False,
            )
            state = runner.run()
            self.assertEqual(state["status"], "completed")

            ledger = read_ledger(tdir / "ledger.jsonl")
            # Round 0 baseline + 3 rounds
            self.assertEqual(len(ledger), 4)
            self.assertEqual(ledger[0].status, "BASELINE")
            self.assertEqual(ledger[1].status, "DISCARD")  # AST blocked
            self.assertEqual(ledger[2].status, "DISCARD")  # Lookahead blocked
            self.assertEqual(ledger[3].status, "KEEP")     # Improved strategy kept!
            self.assertGreater(ledger[3].score, ledger[0].score)
            self.assertTrue((tdir / "PROGRESS.md").exists())
            self.assertIn("半月双动量", (tdir / "best_strategy.py").read_text(encoding="utf-8"))

            # Test Holdout unlock directly (without polluting repo experiments/LOG.md)
            topic = TopicConfig.load(tdir / "topic.json")
            ev_final = evaluate_strategy(topic, tdir / "best_strategy.py", unlock_holdout=True)
            self.assertTrue(ev_final.ok)
            self.assertIsNotNone(ev_final.holdout)
            self.assertTrue(ev_final.holdout["holdout_causal_ok"])
            self.assertIsNotNone(ev_final.holdout["holdout_metrics"]["net"]["cagr"])

    def test_antigravity_single_step_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "agy_topic"
            shutil.copytree(STARTER_TOPIC_DIR, tdir)

            runner = ResearchRunner(topic_dir=tdir, backend=None, auto_finalize=False)
            # Antigravity writes candidate_strategy.py and calls step()
            (tdir / "candidate_strategy.py").write_text(IMPROVED_STRATEGY, encoding="utf-8")
            res1 = runner.step(
                hypothesis="缩短动量窗口并加入目标波动率定仓",
                change_summary="半月双动量10/20 + 60日确认 + 18%目标波动率",
            )
            self.assertEqual(res1["round"], 1)
            self.assertEqual(res1["decision"], "KEEP")
            self.assertTrue(res1["passed_gates"])
            self.assertIn("半月双动量", (tdir / "best_strategy.py").read_text(encoding="utf-8"))

            # Next round: lookahead candidate must be DISCARDED and candidate_strategy.py rolled back
            (tdir / "candidate_strategy.py").write_text(LOOKAHEAD_STRATEGY, encoding="utf-8")
            res2 = runner.step(
                hypothesis="未来函数反例",
                change_summary="shift(-5)",
            )
            self.assertEqual(res2["round"], 2)
            self.assertEqual(res2["decision"], "DISCARD")
            self.assertIn("半月双动量", (tdir / "candidate_strategy.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
