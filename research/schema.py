"""Data schemas for autonomous quantitative strategy research topics and ledgers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TopicConfig:
    slug: str
    name: str
    description: str
    symbols: list[str]
    benchmark_symbol: str
    benchmark_name: str
    start_date: str
    val_start: str
    holdout_start: str
    end_date: str | None = None

    # Execution & friction (follows AGENTS.md defaults)
    execution: str = "next_open"
    commission_bps: float = 5.0
    slippage_bps: float = 5.0
    initial_capital: float = 100_000.0
    rebalance_threshold: float = 0.01
    cash_rate_annual: float = 0.0
    rebalance_on_signal_change_only: bool = False
    max_gross_leverage: float = 1.0
    borrow_rate_annual: float = 0.0
    maintenance_margin: float = 0.0

    # Research targets & hard gates (evaluated strictly on IS + Val)
    target_val_cagr: float = 0.15
    target_val_sharpe: float = 1.00
    max_drawdown_limit: float = -0.22
    min_is_sharpe: float = 0.40
    min_val_trades: int = 4
    max_annual_turnover: float = 15.0
    stress_cost_bps_one_way: float = 20.0
    max_top2_pnl_share: float = 0.65

    # Autonomous loop controls
    max_rounds: int = 20
    max_stagnation: int = 6
    paradigm_shift_after: int = 3
    eval_timeout_sec: int = 90
    stop_on_target_met: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TopicConfig:
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> TopicConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class EvaluationResult:
    ok: bool
    score: float
    passed_gates: bool
    target_met: bool
    gate_failures: list[str] = field(default_factory=list)
    error: str | None = None
    strategy_name: str = ""
    strategy_hypothesis: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    robustness: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    holdout: dict[str, Any] | None = None
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationResult:
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class LedgerEntry:
    round_num: int
    timestamp: str
    status: str  # "BASELINE", "KEEP", "DISCARD", "ERROR"
    hypothesis: str
    change_summary: str
    score: float
    best_score_after: float
    passed_gates: bool
    target_met: bool
    gate_failures: list[str] = field(default_factory=list)
    is_cagr: float | None = None
    is_sharpe: float | None = None
    is_max_dd: float | None = None
    val_cagr: float | None = None
    val_sharpe: float | None = None
    val_max_dd: float | None = None
    stress_val_cagr: float | None = None
    top2_pnl_share: float | None = None
    annual_turnover: float | None = None
    val_trades: int | None = None
    snapshot_file: str = ""
    error: str | None = None
    diagnosis_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerEntry:
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def append_ledger(path: Path, entry: LedgerEntry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")


def read_ledger(path: Path) -> list[LedgerEntry]:
    if not path.exists():
        return []
    entries: list[LedgerEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(LedgerEntry.from_dict(json.loads(line)))
        except Exception:
            continue
    return entries
