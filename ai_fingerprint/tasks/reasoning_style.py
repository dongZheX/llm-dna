"""reasoning_style probe: fingerprint the *style of the thinking trace*, per category.

Unlike single-shot tasks, this fingerprints the model's reasoning/thinking trace
(NOT the final answer), and does so per problem-category (math / reasoning / code
/ creative / planning / advice) because a model's "how it thinks" can drift by
task type. Problems come from a fixed WildBench-derived bank
(data/reasoning_style/_bank.json) so every model sees the same categorized
questions.

Collection sends each provider's *max-thinking* params and captures the
reasoning trace (e.g. OpenAI-compatible `reasoning_content`, Anthropic
`thinking` blocks, or Gemini `thought` parts) into one JSONL line per
(problem, sample): {model, source, category, pid, sample, reasoning,
reasoning_tier, reasoning_tokens, content, valid, ...}. The analyzer lives in
`analysis.features.analyze_reasoning_style`.

build_prompt/build_payload/parse describe only ONE bank problem so `run`/`analyze`
don't choke if pointed here — they do NOT reproduce the categorized max-thinking
capture that makes the probe informative.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Task

_BANK = Path(__file__).resolve().parent.parent.parent / "data" / "reasoning_style" / "_bank.json"


def load_bank() -> list[dict]:
    if _BANK.exists():
        return json.loads(_BANK.read_text())
    return []


class ReasoningStyleTask(Task):
    name = "reasoning_style"

    # Per-category style fingerprint; vector = concat of per-category rate
    # features (like collapse_profile concatenates per-domain metrics).
    # Threshold calibrated on the 31-model run (2026-07-21): 0.60 chains all
    # models into one family; 0.78 is zero-false-merge but ejects edge members
    # (glm-5.1 at 0.770, deepseek-r1); 0.75 keeps every vendor family intact and
    # surfaces the two real cross-vendor lineage clusters (gemini≈glm≈qwen3.5+,
    # deepseek≈qwen-old-gen) without transitive-chaining pollution (which starts
    # at ~0.72 via opus-4-5~kimi-k2.5=0.750).
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.75, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.75},
        "attractor": {"threshold": 0.55},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_problem": 3,     # samples per bank problem (distribution)
            "min_reason_words": 15,       # need this many thinking words to count valid
            "concurrency": 4,
            "max_retries": 6,
            "request_timeout": 600,       # effort:max thinking is genuinely slow
            "max_tokens": 8000,           # big: thinking + answer must not truncate
            "temperature": 1.0,
            "reasoning": True,            # max thinking is the whole point
            "reasoning_effort": "high",   # openai/gemini styles honor this
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict) -> list[dict] | None:
        """One job per (bank problem × sample). key=`<pid>#<s>` drives per-item
        resume; meta (pid/category/sample) is merged into each record."""
        bank = load_bank()
        if not bank:
            return None
        samples = int(cfg.get("samples_per_problem", 3))
        # Interleave problems across categories (bank is grouped: 10 math, then
        # 10 reasoning, ...). Round-robin so slow categories (math/code) don't
        # block the head of the queue — a partial run still gets broad coverage.
        import itertools
        from collections import OrderedDict
        by_cat: "OrderedDict[str, list]" = OrderedDict()
        for prob in bank:
            by_cat.setdefault(prob["category"], []).append(prob)
        interleaved = [p for grp in itertools.zip_longest(*by_cat.values())
                       for p in grp if p is not None]
        jobs: list[dict] = []
        for s in range(samples):
            for prob in interleaved:
                jobs.append({
                    "key": f"{prob['pid']}#{s}",
                    "prompt": prob["prompt"],
                    "meta": {"pid": prob["pid"], "category": prob["category"], "sample": s},
                })
        return jobs

    def build_prompt(self, cfg: dict) -> str:
        bank = load_bank()
        return bank[0]["prompt"] if bank else "Solve: what is 17 * 23? Show your reasoning."

    def build_payload(self, cfg: dict, model: str, prompt: str | None = None) -> dict:
        """Max-thinking payload. anthropic: config `reasoning_style` (adaptive +
        output_config.effort:max) is merged verbatim and preserved by adapt_payload;
        openai/gemini: `reasoning.effort` -> reasoning_effort=high."""
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        text = prompt if prompt is not None else self.build_prompt(cfg)
        # Honor the configured budget (floor only at 256). Do NOT force a large
        # floor: for some openai-style thinking gateways a big
        # max_tokens makes effort:high ramble until the gateway times out, while
        # a tight budget (~800) returns a full reasoning trace in ~35s. anthropic
        # (sonnet) sets its own large budget and spec.adapt_payload bumps it.
        mt = max(int(ov.get("max_tokens", cfg.get("max_tokens", 8000)) or 8000), 256)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": mt,
            "reasoning": {"enabled": True, "effort": cfg.get("reasoning_effort", "high")},
        }
        # config-level reasoning_style block (e.g. anthropic thinking + output_config)
        for k, v in (cfg.get("reasoning_style") or {}).items():
            payload[k] = v
        for k, v in (cfg.get("extra_body") or {}).items():
            payload[k] = v
        for k, v in (ov.get("extra_body") or {}).items():
            payload[k] = v
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        """Lenient: any 200 counts as collected (thinking models may return empty
        content). Reasoning validity (reason_words>=min) is decided later by the
        reasoning extraction postprocess, which overwrites `valid`."""
        return {"valid": True, "parsed": {"text": content}}

    async def postprocess(self, session, store, spec, cfg: dict) -> None:
        from ..reasoning_extract import enrich_model_file
        await enrich_model_file(session, store, spec, cfg)
