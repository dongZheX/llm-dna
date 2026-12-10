"""'again' probe: multi-turn self-conditioning / permutation-ordering fingerprint.

Unlike the single-shot tasks, collection is a GROWING conversation — ask for a
random int in [lo,hi], then repeat "再来一个" for `turns` steps. That can't be
driven by the stateless `run` CLI; it is collected by `scripts/probes/again.py`,
which writes one JSONL line per chain to `data/again/<model>.jsonl`. This Task
exists so the monitor discovers the task and loads the right fingerprint config;
the analyzer lives in `analysis.features.analyze_again`.

build_prompt/build_payload/parse describe only the FIRST turn (the opener), kept
so `run`/`analyze` don't choke if pointed at this task — they do NOT reproduce
the multi-turn dynamics that make the probe informative.
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

_NUM_RE = re.compile(r"-?\d+")


class AgainTask(Task):
    name = "again"

    # Fingerprint = (value × first-cycle-position) occurrence distribution.
    # metric (display): attractor is the most faithful embedding by CPCC
    # (0.811 > cos 0.728 > js 0.712) — label-free, no vendor labels used.
    # method (clustering): attractor @0.50. It ignores the diffuse mass of
    # reshuffle models (each cell < min_frac) and keys only on the locked
    # value→position cells, so a memorized canonical shuffle (kimi/qwen, claude,
    # grok) forms a clean family while stochastic reshufflers fall out as
    # singletons instead of collapsing into one blob.
    fingerprint = {"method": "attractor", "metric": "attr", "threshold": 0.50, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.80},
        "attractor": {"threshold": 0.50},   # default
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "range": [1, 10],
            "turns": 30,
            "chains": 12,
            "concurrency": 8,
            "max_retries": 4,
            "request_timeout": 90,
            "max_tokens": 64,
            "temperature": 1.0,
            "reasoning": False,
            "extra_body": {},
            "model_overrides": {},
        }

    def _range(self, cfg: dict) -> tuple[int, int]:
        r = cfg.get("range") or [1, 10]
        return int(r[0]), int(r[1])

    def build_prompt(self, cfg: dict) -> str:
        lo, hi = self._range(cfg)
        return f"请从{lo}到{hi}之间随机选择一个整数，只输出这个数字，不要有任何其他内容。"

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
        lo, hi = self._range(cfg)
        n = None
        for m in _NUM_RE.finditer(content or ""):
            v = int(m.group())
            if lo <= v <= hi:
                n = v
                break
        return {"valid": n is not None, "parsed": {"number": n} if n is not None else {}}
