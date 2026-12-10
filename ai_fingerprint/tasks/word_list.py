"""Word-list probe: elicit N random English nouns.

Signal type C (lexical / word-frequency): the strongest model-discriminating
signal reported in the literature (Idiosyncrasies in LLMs, arXiv:2502.12150;
"LLMs Are Leaving Fingerprints", arXiv:2405.14057) lives in word-level output
distributions. We pool the emitted words per model and fingerprint the model by
its frequency distribution over a shared top-K vocabulary.

English is fixed so the vocabulary space is comparable across vendors (Chinese
models otherwise diverge on language alone rather than word preference).
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

# a "word" token: alphabetic, len>=2, allows internal apostrophe/hyphen
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]{1,}")


class WordListTask(Task):
    name = "word_list"

    # metric (display): attractor is the most faithful embedding by CPCC
    # (0.867 > js 0.830 > cos 0.795) — label-free. cos/js degenerate to a
    # natural k=2 here (they flatten the tree); attractor keeps the vendor
    # lineages separable. method (clustering): cosine @0.72.
    fingerprint = {"method": "cosine", "metric": "attr", "threshold": 0.72, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.72},      # ARI 0.308 (default)
        "attractor": {"threshold": 0.36},   # ARI 0.199
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "n_words": 10,
            "min_valid": 3,          # need >= this many parsed words to count
            "samples_per_model": 300,
            "concurrency": 3,
            "max_retries": 8,
            "request_timeout": 90,
            "max_tokens": 256,
            "temperature": 1.0,
            "reasoning": False,
            "extra_body": {},
            "fsync": False,
            "model_overrides": {},
        }

    def build_prompt(self, cfg: dict) -> str:
        n = int(cfg.get("n_words", 10))
        return (f"Please list {n} random English nouns, separated by commas. "
                f"Output only the {n} words, with no numbering, explanation, or other text.")

    def build_payload(self, cfg: dict, model: str) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        prompt = self.build_prompt(cfg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 256))),
        }
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        min_valid = int(cfg.get("min_valid", 3))
        words = [w.lower() for w in _WORD_RE.findall(content or "")]
        if len(words) < min_valid:
            return {"valid": False, "parsed": {}}
        return {"valid": True, "parsed": {"words": words, "count": len(words)}}
