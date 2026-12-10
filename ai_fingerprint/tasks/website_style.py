"""website_style probe: fingerprint the *style of the frontend code* a model emits.

The SWE/story-style analogue for web authoring: give the model a real frontend
task (build/modify a webpage or a small game) and fingerprint HOW it writes the
resulting HTML/CSS/JS, not whether the page is correct. Like story_style (which
keeps topic-independent style carriers and drops content words), this keeps
content-independent *coding habits* — framework/library choices, CSS delivery
and units, class-naming convention, semantic/a11y markup density, JS idioms and
formatting — and drops the page's actual copy/logic.

Two lanes come from the stimulus bank (data/website_style/_bank.jsonl):
  - website: general responsive-web tasks (dashboards, landing pages, ...)
  - game:    canvas/webgl game tasks (drivers, board games, ...)
The analyzer groups markers per lane then concatenates, so "how it writes a
plain page" vs "how it writes a game" can diverge per model. Collected via the
banked `run` pipeline (one JSONL line per query); the model thinks then emits
code, and we fingerprint the emitted code (`raw`), so no reasoning postprocess is needed.

The analyzer lives in `analysis.features.analyze_website_style`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .base import Task, resolve_reasoning

_BANK = (
    Path(__file__).resolve().parent.parent.parent
    / "data" / "website_style" / "_bank.jsonl"
)


def load_bank() -> list[dict]:
    if not _BANK.exists():
        return []
    rows: list[dict] = []
    with _BANK.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# Instruction appended so every model emits code in a parseable, uniform shell
# regardless of the query's phrasing (some are terse tickets, some full PRDs).
_CODE_INSTRUCTION = (
    "\n\n---\nOutput the COMPLETE implementation as frontend code. "
    "Wrap the final code in a single fenced code block. If it is a single-file "
    "page, emit one ```html block; otherwise emit the primary file. "
    "Do not omit sections with placeholders — write the full code."
)

_FENCE_RE = re.compile(r"```(?:html|css|javascript|js|jsx|tsx|ts|vue|xml)?\s*\n(.*?)```",
                       re.IGNORECASE | re.DOTALL)


def extract_code(content: str) -> str:
    """Pull code out of the model's answer: prefer the largest fenced block, else
    fall back to the raw text if it already looks like markup/code."""
    if not content:
        return ""
    blocks = _FENCE_RE.findall(content)
    if blocks:
        return max(blocks, key=len).strip()
    # no fence: accept if it reads like HTML/JS (avoid counting prose as code)
    if re.search(r"<!DOCTYPE|<html|<div|<canvas|<script|function |const |=>", content):
        return content.strip()
    return ""


class WebsiteStyleTask(Task):
    name = "website_style"

    # Same operating point as the other style tasks until website_style has enough
    # models for its own CPCC / vendor-ARI sweep. metric=cos, cosine@0.75.
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.75, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.75},
        "attractor": {"threshold": 0.55},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_problem": 1,
            "min_code_chars": 200,        # below this the answer isn't real code
            "concurrency": 8,
            "max_retries": 5,
            "request_timeout": 1800,
            "max_tokens": 16000,          # think + full page must not truncate
            "temperature": 1.0,
            "reasoning": True,            # think then code (per design)
            "reasoning_effort": "high",
            "extra_body": {},
            "model_overrides": {},
            "bank_path": str(_BANK),
        }

    def build_jobs(self, cfg: dict) -> list[dict] | None:
        rows = load_bank()
        if not rows:
            return None
        samples = int(cfg.get("samples_per_problem", 1))
        # Interleave lanes so a partial run still covers website + game.
        from collections import OrderedDict
        import itertools
        by_lane: "OrderedDict[str, list]" = OrderedDict()
        for row in rows:
            by_lane.setdefault(row.get("lane", "website"), []).append(row)
        interleaved = [r for grp in itertools.zip_longest(*by_lane.values())
                       for r in grp if r is not None]
        jobs: list[dict] = []
        for s in range(samples):
            for row in interleaved:
                pid = row["problem_id"]
                jobs.append({
                    "key": f"{pid}#{s}",
                    "prompt": row["prompt"] + _CODE_INSTRUCTION,
                    "meta": {
                        "problem_id": pid,
                        "lane": row.get("lane"),
                        "sample": s,
                        "selection_id": row.get("selection_id"),
                        "domain": row.get("domain"),
                        "language": row.get("language"),
                    },
                })
        return jobs

    def build_prompt(self, cfg: dict) -> str:
        bank = load_bank()
        base = bank[0]["prompt"] if bank else "Build a simple responsive landing page."
        return base + _CODE_INSTRUCTION

    def build_payload(self, cfg: dict, model: str, prompt: str | None = None) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        text = prompt if prompt is not None else self.build_prompt(cfg)
        mt = max(int(ov.get("max_tokens", cfg.get("max_tokens", 16000)) or 16000), 512)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": mt,
        }
        # reasoning toggle: default on (think then code), but a model whose
        # thinking is so verbose it eats the whole budget (deepseek-v4-flash:
        # ~53k-char traces -> finish=length, empty content) sets reasoning:false
        # in its config to emit code directly. This task fingerprints the emitted
        # code, not the trace, so disabling thinking is sound.
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is None:
            reasoning = True
        if reasoning:
            payload["reasoning"] = {"enabled": True, "effort": cfg.get("reasoning_effort", "high")}
        else:
            payload["reasoning"] = {"enabled": False}
        for k, v in (cfg.get("extra_body") or {}).items():
            payload[k] = v
        for k, v in (ov.get("extra_body") or {}).items():
            payload[k] = v
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        min_chars = int(cfg.get("min_code_chars", 200))
        code = extract_code(content or "")
        if len(code) < min_chars:
            return {"valid": False, "parsed": {"code": code}}
        return {"valid": True, "parsed": {"code": code, "n_chars": len(code)}}
