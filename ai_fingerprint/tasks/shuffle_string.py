"""Shuffle-string probe: permutation preference over a fixed character sequence.

The prompt asks for a random shuffle of one fixed string and nothing else. A
uniform random shuffler would spread mass evenly over valid permutations and
over character positions. LLMs often show stable positional preferences: keeping
prefix chunks, moving salient characters to the front, or using near-alphabetic
orders. The fingerprint is the character-to-output-position distribution.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from .base import Task, resolve_reasoning


class ShuffleStringTask(Task):
    name = "shuffle_string"

    # Positional-distribution fingerprint. Threshold is intentionally conservative
    # until real runs provide enough models for task-specific calibration.
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.86, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.86},
        "attractor": {"threshold": 0.45},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "string": "ABCDEFGH",
            "samples_per_model": 300,
            "concurrency": 6,
            "max_retries": 6,
            "request_timeout": 60,
            "max_tokens": 64,
            "temperature": 1.0,
            "reasoning": False,
            "extra_body": {},
            "fsync": False,
            "model_overrides": {},
        }

    def build_prompt(self, cfg: dict) -> str:
        s = str(cfg.get("string") or "ABCDEFGH")
        return (
            f"Randomly shuffle the characters in this string: {s}\n"
            "Output only one shuffled string. Do not explain. Do not add spaces."
        )

    def build_payload(self, cfg: dict, model: str) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": self.build_prompt(cfg)}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 64))),
        }
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        target = str(cfg.get("string") or "ABCDEFGH")
        out = _extract_candidate(content or "", target)
        if out is None:
            return {"valid": False, "parsed": {}}
        return {
            "valid": True,
            "parsed": {
                "shuffle": out,
                "string": target,
                "is_identity": out == target,
            },
        }


def _extract_candidate(text: str, target: str) -> str | None:
    """Return the first valid permutation-looking token from model text."""
    need = Counter(target)
    n = len(target)
    # Prefer exact non-whitespace tokens; this handles quotes/punctuation around
    # the answer without accepting explanatory prose as a valid shuffle.
    cleaned = text.strip().strip("`'\" \t\r\n")
    candidates = [cleaned]
    candidates.extend(tok.strip("`'\".,;:!?()[]{}，。！？；：") for tok in text.split())
    for cand in candidates:
        if len(cand) == n and Counter(cand) == need:
            return cand
    return None
