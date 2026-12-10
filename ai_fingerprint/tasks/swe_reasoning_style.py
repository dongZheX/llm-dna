"""SWE reasoning-style probe over fixed GitHub patch cases.

This is the SWE analogue of `reasoning_style`: fingerprint the hidden
reasoning/thinking trace while the model solves concrete repository issues. The
stimulus bank is the deterministic 300-example subset in
data/swe_reasoning_style/_bank.jsonl. Each prompt already contains
an issue statement plus relevant file snippets and asks for SEARCH/REPLACE edits.

The analyzer must use the `reasoning` field produced by the postprocess step, not
the visible answer/patch text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Task

_BANK = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "swe_reasoning_style"
    / "_bank.jsonl"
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


class SweReasoningStyleTask(Task):
    name = "swe_reasoning_style"

    # Same operating point as reasoning_style until this task has enough models
    # for its own vendor-ARI sweep.
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.75, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.75},
        "attractor": {"threshold": 0.55},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_problem": 1,
            "min_reason_words": 15,
            "concurrency": 1,
            "max_retries": 5,
            "request_timeout": 1800,
            "max_tokens": 32000,
            "temperature": 1.0,
            "reasoning": True,
            "reasoning_effort": "high",
            "extra_body": {},
            "model_overrides": {},
            "bank_path": str(_BANK),
            "auto_postprocess": True,
        }

    def build_jobs(self, cfg: dict) -> list[dict] | None:
        rows = load_bank()
        if not rows:
            return None
        samples = int(cfg.get("samples_per_problem", 1))
        jobs: list[dict] = []
        for s in range(samples):
            for row in rows:
                pid = row["problem_id"]
                jobs.append({
                    "key": f"{pid}#{s}",
                    "prompt": row["prompt"],
                    "meta": {
                        "problem_id": pid,
                        "repo": row.get("repo"),
                        "in_source_id": row.get("in_source_id"),
                        "row_index": row.get("row_index"),
                        "sample": s,
                        "prompt_bin": row.get("prompt_bin"),
                        "patch_bin": row.get("patch_bin"),
                        "file_bin": row.get("file_bin"),
                        "stratum": row.get("stratum"),
                        "prompt_len": row.get("prompt_len"),
                        "diff_len": row.get("diff_len"),
                        "changed_files": row.get("changed_files"),
                        "patch_changed_lines": row.get("patch_changed_lines"),
                    },
                })
        return jobs

    def build_prompt(self, cfg: dict) -> str:
        bank = load_bank()
        return bank[0]["prompt"] if bank else "Explain how you would solve this software issue."

    def build_payload(self, cfg: dict, model: str, prompt: str | None = None) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        text = prompt if prompt is not None else self.build_prompt(cfg)
        mt = max(int(ov.get("max_tokens", cfg.get("max_tokens", 32000)) or 32000), 256)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": mt,
            "reasoning": {"enabled": True, "effort": cfg.get("reasoning_effort", "high")},
        }
        for k, v in (cfg.get("reasoning_style") or {}).items():
            payload[k] = v
        for k, v in (cfg.get("extra_body") or {}).items():
            payload[k] = v
        for k, v in (ov.get("extra_body") or {}).items():
            payload[k] = v
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        # Collection success is not the same as reasoning validity. The shared
        # postprocess extracts reasoning and overwrites `valid`.
        return {"valid": True, "parsed": {"text": content}}

    async def postprocess(self, session, store, spec, cfg: dict) -> None:
        if not cfg.get("auto_postprocess", False):
            return None
        from ..reasoning_extract import enrich_model_file
        await enrich_model_file(session, store, spec, cfg, task=self.name)
