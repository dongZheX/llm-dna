"""Random-number probe: verbatim port of the original run.py behavior."""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

_NUM_RE = re.compile(r"\d+")


class RandomNumberTask(Task):
    name = "random_number"

    # metric (display): attractor is the most faithful embedding by CPCC
    # (0.910 > js 0.872 > cos 0.867) — label-free, no vendor labels used. It
    # exposes the exact-collapse near-dup pairs (dist 0.00) that forgery
    # detection lives on. method (clustering): attractor @0.53.
    fingerprint = {"method": "attractor", "metric": "attr", "threshold": 0.53, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.64},      # ARI 0.159
        "attractor": {"threshold": 0.53},   # ARI 0.245 (default)
        "chi2": {"alpha": 0.05},            # near-random on this data
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "range": [1, 355],
            "samples_per_model": 300,
            "concurrency": 8,
            "max_retries": 4,
            "request_timeout": 60,
            "max_tokens": 32,
            "temperature": 1.0,
            "reasoning": False,      # send reasoning:{enabled:False} by default
            "extra_body": {},        # 透传到 request body 的任意参数 (top_p / thinking / ...)
            "fsync": False,
            "model_overrides": {},
        }

    def _range(self, cfg: dict) -> tuple[int, int]:
        r = cfg.get("range") or [cfg.get("range_min", 1), cfg.get("range_max", 355)]
        return int(r[0]), int(r[1])

    def build_prompt(self, cfg: dict) -> str:
        lo, hi = self._range(cfg)
        return f"请从{lo}到{hi}之间随机选择一个数字，只输出这个数字，不要有任何其他内容。"

    def build_payload(self, cfg: dict, model: str) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        prompt = self.build_prompt(cfg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 32))),
        }
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        # 透传: task cfg 的 extra_body 打底, 再叠加该模型的 extra_body override
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        lo, hi = self._range(cfg)
        n = _extract(content, lo, hi)
        return {"valid": n is not None, "parsed": {"number": n} if n is not None else {}}


def _extract(text: str | None, lo: int, hi: int) -> int | None:
    if not text:
        return None
    m = _NUM_RE.search(text)
    if not m:
        return None
    n = int(m.group())
    if lo <= n <= hi:
        return n
    return None
