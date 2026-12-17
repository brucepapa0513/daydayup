"""Pluggable LLM / Agent backends for the standalone Quant AutoResearch loop.

Zero third-party dependencies: supports local `agy` CLI, `gemini` CLI,
any OpenAI-compatible HTTP endpoint (OpenAI / DeepSeek / OpenRouter / Ollama),
and a deterministic `mock` backend for tests and dry runs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class StrategyProposal:
    hypothesis: str
    change_summary: str
    code: str
    raw_response: str
    backend_name: str


class LLMBackend(Protocol):
    name: str

    def propose(self, prompt: str, round_num: int, scratch_dir: Path) -> StrategyProposal:
        ...


def parse_proposal_response(raw_text: str, backend_name: str) -> StrategyProposal:
    """Parse structured strategy proposal from JSON or Markdown text."""
    text = raw_text.strip()
    if not text:
        raise ValueError(f"[{backend_name}] Received empty response from LLM backend.")

    # 1. Try JSON payload first (either raw JSON or fenced ```json ... ```)
    json_candidates: list[str] = []
    fenced_json = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    json_candidates.extend(fenced_json)
    if text.startswith("{") and text.endswith("}"):
        json_candidates.append(text)

    for cand in json_candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("code"), str) and obj["code"].strip():
                return StrategyProposal(
                    hypothesis=str(obj.get("hypothesis") or "未提供假设").strip(),
                    change_summary=str(obj.get("change_summary") or "策略更新").strip(),
                    code=obj["code"].strip() + "\n",
                    raw_response=raw_text,
                    backend_name=backend_name,
                )
        except Exception:
            pass

    # 2. Fallback to tagged Markdown + ```python ... ``` fenced code block
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not py_blocks:
        # Try generic fenced code block containing `def generate_signals`
        any_blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
        py_blocks = [b for b in any_blocks if "def generate_signals" in b]
    if not py_blocks:
        raise ValueError(
            f"[{backend_name}] Could not find a ```python code block with `generate_signals` in response."
        )

    # Pick the last python block containing generate_signals (or the largest one)
    matching = [b for b in py_blocks if "def generate_signals" in b]
    code = (matching[-1] if matching else py_blocks[-1]).strip() + "\n"

    hyp_match = re.search(
        r"(?:^|\n)\s*(?:\*\*)?(?:HYPOTHESIS|假设)(?:\*\*)?\s*[:：]\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    chg_match = re.search(
        r"(?:^|\n)\s*(?:\*\*)?(?:CHANGE_SUMMARY|CHANGE|改动摘要|改动)(?:\*\*)?\s*[:：]\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )

    hypothesis = hyp_match.group(1).strip() if hyp_match else "基于上轮诊断提出的新机制改进"
    change_summary = chg_match.group(1).strip() if chg_match else "更新 candidate_strategy.py 信号逻辑"

    return StrategyProposal(
        hypothesis=hypothesis,
        change_summary=change_summary,
        code=code,
        raw_response=raw_text,
        backend_name=backend_name,
    )


def _resolve_binary(name: str, extra_paths: tuple[str, ...] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths:
        expanded = os.path.expanduser(p)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return None


class AgyCLIBackend:
    """Invoke local Antigravity CLI (`agy -p`) inside an isolated empty directory."""

    def __init__(self, timeout_sec: int = 300, binary: str | None = None) -> None:
        resolved = binary or _resolve_binary("agy", ("~/.local/bin/agy", "/usr/local/bin/agy"))
        if not resolved:
            raise FileNotFoundError("`agy` CLI not found in PATH or ~/.local/bin/agy.")
        self.binary = resolved
        self.timeout_sec = timeout_sec
        self.name = "agy"

    def propose(self, prompt: str, round_num: int, scratch_dir: Path) -> StrategyProposal:
        iso_dir = scratch_dir / f"agy_r{round_num:03d}"
        iso_dir.mkdir(parents=True, exist_ok=True)

        guarded_prompt = (
            "IMPORTANT EXECUTION RULE: Do NOT invoke any tools, do NOT run shell commands, "
            "and do NOT read or write any files. Reply directly in plain text using ONLY the "
            "requested HYPOTHESIS / CHANGE_SUMMARY / ```python code block format.\n\n"
            + prompt
        )
        cmd = [
            self.binary,
            "-p",
            guarded_prompt,
            "--print-timeout",
            f"{self.timeout_sec}s",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(iso_dir),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec + 30,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-1000:]
            raise RuntimeError(f"agy CLI failed (exit={proc.returncode}): {err}")
        return parse_proposal_response(proc.stdout, self.name)


class GeminiCLIBackend:
    """Invoke local Gemini CLI (`gemini -p`) inside an isolated empty directory."""

    def __init__(self, timeout_sec: int = 240, binary: str | None = None) -> None:
        resolved = binary or _resolve_binary("gemini", ("/opt/homebrew/bin/gemini", "/usr/local/bin/gemini"))
        if not resolved:
            raise FileNotFoundError("`gemini` CLI not found in PATH.")
        self.binary = resolved
        self.timeout_sec = timeout_sec
        self.name = "gemini"

    def propose(self, prompt: str, round_num: int, scratch_dir: Path) -> StrategyProposal:
        iso_dir = scratch_dir / f"gemini_r{round_num:03d}"
        iso_dir.mkdir(parents=True, exist_ok=True)
        cmd = [self.binary, "-p", prompt]
        proc = subprocess.run(
            cmd,
            cwd=str(iso_dir),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-1000:]
            raise RuntimeError(f"gemini CLI failed (exit={proc.returncode}): {err}")
        return parse_proposal_response(proc.stdout, self.name)


class OpenAICompatBackend:
    """Zero-dependency OpenAI-compatible Chat Completions backend (OpenAI/DeepSeek/OpenRouter/Ollama)."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: int = 180,
        temperature: float = 0.4,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("AUTORESEARCH_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("AUTORESEARCH_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or ""
        )
        self.model = (
            model
            or os.environ.get("AUTORESEARCH_MODEL")
            or ("deepseek-chat" if os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("OPENAI_API_KEY") else "gpt-4o-mini")
        )
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.name = f"openai:{self.model}"

        is_local = "127.0.0.1" in self.base_url or "localhost" in self.base_url
        if not self.api_key and not is_local:
            raise ValueError(
                "No API key found for OpenAI-compatible backend. "
                "Set OPENAI_API_KEY / AUTORESEARCH_API_KEY / DEEPSEEK_API_KEY (or use --base-url for local Ollama)."
            )

    def propose(self, prompt: str, round_num: int, scratch_dir: Path) -> StrategyProposal:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an elite quantitative researcher specializing in daily ETF/equity timing "
                        "and cross-asset rotation. Strictly avoid lookahead bias and overfitting. "
                        "Always respond with HYPOTHESIS, CHANGE_SUMMARY, and a single complete ```python block."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:800]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc

        content = data["choices"][0]["message"]["content"]
        return parse_proposal_response(content, self.name)


class MockBackend:
    """Deterministic scripted backend for automated tests & offline smoke runs."""

    def __init__(self, proposals: list[StrategyProposal] | None = None) -> None:
        self._proposals = list(proposals or [])
        self.name = "mock"

    def propose(self, prompt: str, round_num: int, scratch_dir: Path) -> StrategyProposal:
        if self._proposals:
            idx = min(round_num - 1, len(self._proposals) - 1)
            return self._proposals[idx]

        # Default fallback: pick the code block containing generate_signals
        blocks = re.findall(r"```python\s*\n(.*?)```", prompt, flags=re.DOTALL)
        matching = [b for b in blocks if "def generate_signals" in b]
        if not matching:
            raise RuntimeError("MockBackend requires either explicit proposals or a ```python block in prompt.")
        base_code = matching[-1]
        return StrategyProposal(
            hypothesis=f"Mock round {round_num}: keep baseline structure intact",
            change_summary=f"No-op mock probe for round {round_num}",
            code=base_code,
            raw_response=f"HYPOTHESIS: Mock round {round_num}\n```python\n{base_code}\n```",
            backend_name=self.name,
        )


def build_backend(
    backend: str = "auto",
    model: str | None = None,
    base_url: str | None = None,
    timeout_sec: int = 300,
) -> LLMBackend:
    """Instantiate an LLM backend by name ('auto', 'agy', 'openai', 'gemini', 'mock')."""
    b = backend.lower().strip()
    if b == "mock":
        return MockBackend()
    if b == "agy":
        return AgyCLIBackend(timeout_sec=timeout_sec)
    if b == "gemini":
        return GeminiCLIBackend(timeout_sec=timeout_sec)
    if b in ("openai", "openai_compat", "http"):
        return OpenAICompatBackend(model=model, base_url=base_url, timeout_sec=timeout_sec)
    if b == "auto":
        has_api = any(
            os.environ.get(k)
            for k in ("AUTORESEARCH_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY")
        ) or bool(base_url or os.environ.get("AUTORESEARCH_BASE_URL"))
        if has_api:
            return OpenAICompatBackend(model=model, base_url=base_url, timeout_sec=timeout_sec)
        if _resolve_binary("agy", ("~/.local/bin/agy", "/usr/local/bin/agy")):
            return AgyCLIBackend(timeout_sec=timeout_sec)
        if _resolve_binary("gemini", ("/opt/homebrew/bin/gemini", "/usr/local/bin/gemini")):
            return GeminiCLIBackend(timeout_sec=timeout_sec)
        raise RuntimeError(
            "No LLM backend detected. Install/authenticate `agy` CLI, or set OPENAI_API_KEY / AUTORESEARCH_BASE_URL."
        )
    raise ValueError(f"Unknown backend '{backend}'. Expected one of: auto, agy, openai, gemini, mock.")
