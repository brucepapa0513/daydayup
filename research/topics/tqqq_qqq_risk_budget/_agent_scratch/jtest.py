"""Judge-exact evaluator for scratch strategies (dev only, no holdout)."""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from research.judge import evaluate_strategy
from research.schema import TopicConfig

SLUG = "tqqq_qqq_risk_budget"
for a in sys.argv[1:]:
    if a.startswith("--topic="):
        SLUG = a.split("=",1)[1]
TOPIC = ROOT / "research/topics" / SLUG

def show(res, label=""):
    if not res.ok:
        print(f"{label}: ERROR {res.error.splitlines()[0] if res.error else ''}"); return
    def f(k):
        m = (res.metrics.get(k) or {}).get("net") or {}
        return f"{m.get('cagr',0)*100:5.1f}%/{m.get('max_drawdown',0)*100:6.1f}%({m.get('sharpe',0):4.2f})"
    rob = res.robustness or {}
    st = (rob.get("stress_val") or {}).get("net") or {}
    t2 = (rob.get("top2_concentration") or {}).get("top2_pnl_share") or 0
    pt = rob.get("param_perturbation") or {}
    dd = res.diagnostics or {}
    print(f"{label:28s} score {res.score:6.2f} gates {res.passed_gates!s:5s} | dev {f('dev')} IS {f('is')} VAL {f('val')} | stressCAGR {st.get('cagr',0)*100:5.1f}% TO {(res.metrics.get('dev',{}).get('net',{}) or {}).get('annual_turnover',0)*100:4.0f}% top2 {t2*100:3.0f}% stab {pt.get('stability_ratio',0):.2f}")
    if res.gate_failures: print("     fails:", res.gate_failures)

if __name__ == "__main__":
    strat = Path(sys.argv[1])
    cfg = TopicConfig.load(TOPIC / "topic.json")
    res = evaluate_strategy(topic=cfg, strategy_path=strat)
    show(res, strat.stem)
    if "--json" in sys.argv:
        print(json.dumps(res.diagnostics.get("worst_drawdown_episode"), ensure_ascii=False))
        print(json.dumps(res.diagnostics.get("yearly_dev"), ensure_ascii=False))
