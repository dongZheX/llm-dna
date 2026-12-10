"""Story-style probe: elicit a short fixed-topic story, fingerprint by *style*.

Signal type S (stylometric / structural). Unlike word_list (which fingerprints
*content* word choice) this probe deliberately discards content words and keeps
only topic-independent style carriers: function words (the classic authorship
signal) + punctuation habits + shallow structural stats (sentence length, TTR,
contraction rate). This is the "how the model writes" axis reported as the
strongest cross-family discriminator in Idiosyncrasies in LLMs (arXiv:2502.12150)
and "LLMs Are Leaving Fingerprints" (arXiv:2405.14057).

The topic is fixed so every model writes about the same thing — differences in
the emitted function-word/punctuation distribution then reflect the model's
stylistic fingerprint rather than the prompt.
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


class StoryStyleTask(Task):
    name = "story_style"

    # metric (display): js is the most faithful embedding by CPCC (0.819 > attr
    # 0.799 > cos 0.760) — label-free. Its nearest-neighbor structure recovers
    # same-lineage families cleanly with no threshold (claude / gpt-5 / grok /
    # gemini-3 / glm / qwen / deepseek / doubao). method (clustering): cosine @0.55.
    fingerprint = {"method": "cosine", "metric": "js", "threshold": 0.55, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.55},      # ARI 0.438 (default)
        "attractor": {"threshold": 0.75},   # ARI 0.128
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "min_words": 20,          # need at least this many words to count a sample
            "samples_per_model": 300,
            "concurrency": 3,
            "max_retries": 8,
            "request_timeout": 120,
            "max_tokens": 400,        # ~60-word story; reasoning models keep their larger override
            "temperature": 1.0,
            "reasoning": False,
            "extra_body": {},
            "fsync": False,
            "model_overrides": {},
        }

    def build_prompt(self, cfg: dict) -> str:
        return ("Write a short story of about 60 words about a lighthouse keeper "
                "who finds a message in a bottle. Output only the story text, "
                "with no title, preamble, or commentary.")

    def build_payload(self, cfg: dict, model: str) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        prompt = self.build_prompt(cfg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 400))),
        }
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        min_words = int(cfg.get("min_words", 20))
        text = content or ""
        words = _WORD_RE.findall(text)
        if len(words) < min_words:
            return {"valid": False, "parsed": {}}
        return {"valid": True, "parsed": {"text": text, "n_words": len(words)}}
