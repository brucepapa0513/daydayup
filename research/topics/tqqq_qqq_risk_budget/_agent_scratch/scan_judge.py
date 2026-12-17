"""Judge-exact parameter scan (dev only)."""
from __future__ import annotations
import sys, itertools, re, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from research.judge import evaluate_strategy
from research.schema import TopicConfig

TOPIC = ROOT / "research/topics/tqqq_qqq_risk_budget"
BASE_SRC = (TOPIC / "baseline_strategy.py").read_text()
cfg = TopicConfig.load(TOPIC / "topic.json")

def run(params):
    src = BASE_SRC
    for k, v in params.items():
        src = re.sub(rf'"{k}": [0-9.]+', f'"{k}": {v}', src, count=1)
    tmp = Path(tempfile.mkdtemp()) / "s.py"
    tmp.write_text(src)
    res = evaluate_strategy(topic=cfg, strategy_path=tmp)
    if not res.ok:
        return dict(err=(res.error or "").splitlines()[0][:80])
    d = res.metrics["dev"]["net"]; i = res.metrics["is"]["net"]; v = res.metrics["val"]["net"]
    return dict(dev_c=d["cagr"], dev_dd=d["max_drawdown"], dev_sh=d["sharpe"],
                is_c=i["cagr"], is_dd=i["max_drawdown"], is_sh=i["sharpe"],
                val_c=v["cagr"], val_dd=v["max_drawdown"], val_sh=v["sharpe"],
                to=d["annual_turnover"], score=res.score, gates=res.passed_gates,
                top2=(res.robustness["top2_concentration"]["top2_pnl_share"] or 0))

if __name__ == "__main__":
    import json
    grid = json.loads(sys.argv[1])
    keys = list(grid)
    rows = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, combo))
        r = run(p)
        r.update(p)
        rows.append(r)
        print(json.dumps(r, default=str), flush=True)
