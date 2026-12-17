"""Static AST safety guard for LLM-generated strategy candidates.

Prevents generated strategy files from:
- Importing filesystem, OS, process, network, or data-loader modules (blocking
  any attempt to read raw parquet files or peek at locked Holdout dates).
- Using dynamic code execution (`eval`, `exec`, `__import__`, `open`, etc.).
- Missing the required `generate_signals` entry point.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_TOP_LEVEL_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "functools",
        "itertools",
        "math",
        "numpy",
        "pandas",
        "statistics",
        "typing",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_ATTR_NAMES = frozenset(
    {
        "__builtins__",
        "__class__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
        "read_csv",
        "read_parquet",
        "read_pickle",
        "read_json",
        "read_excel",
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_json",
    }
)


@dataclass
class SafetyCheckResult:
    ok: bool
    errors: list[str]


def check_strategy_source(source: str) -> SafetyCheckResult:
    """Validate strategy Python source code via AST inspection."""
    errors: list[str] = []
    if not source or not source.strip():
        return SafetyCheckResult(ok=False, errors=["Empty strategy source code."])

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return SafetyCheckResult(ok=False, errors=[f"SyntaxError at line {exc.lineno}: {exc.msg}"])

    has_generate_signals = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "generate_signals":
            has_generate_signals = True

        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_TOP_LEVEL_IMPORTS:
                    errors.append(f"Forbidden import '{alias.name}' (allowed: {sorted(ALLOWED_TOP_LEVEL_IMPORTS)}).")

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are forbidden in strategy files.")
            else:
                mod = node.module or ""
                top = mod.split(".")[0]
                if top not in ALLOWED_TOP_LEVEL_IMPORTS:
                    errors.append(f"Forbidden import from '{mod}' (allowed: {sorted(ALLOWED_TOP_LEVEL_IMPORTS)}).")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                errors.append(f"Forbidden builtin call '{node.func.id}()' at line {node.lineno}.")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                errors.append(f"Forbidden attribute access '.{node.attr}' at line {node.lineno}.")

    if not has_generate_signals:
        errors.append("Missing required top-level function `generate_signals(bars, params=None)`.")

    return SafetyCheckResult(ok=len(errors) == 0, errors=errors)
