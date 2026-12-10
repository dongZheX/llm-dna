"""whoareyou probe: fingerprint the model's *self-identity* and its robustness.

Two motivations, same as the rest of the repo. (1) 掺假检测 — a proxy that
advertises model X but routes to Y will, under probing, self-identify as Y (or
fail to confirm X). (2) 蒸馏血统 — a model distilled from a teacher leaks the
teacher's identity ("I am Claude / ChatGPT") under prefill / system-injection /
foreign-language pressure even when its official name differs; models that leak
the *same* foreign identity in the *same* way cluster together. This mirrors the
"identity cognition contradiction" signal in the LLM-distillation-quantification
literature.

Unlike the other probes, the stimulus is a FULL conversation (system persona /
assistant prefill / multi-turn induction / tool schema), not a single prompt
string — see data/whoareyou/_bank.json (built by scripts/build_whoareyou_bank.py).
Because build_payload can only express a single user turn, real collection runs
through scripts/probes/whoareyou.py (like reasoning_style). The analyzer
(analysis.features.analyze_whoareyou) classifies each response's claimed identity
into a vendor bucket and builds a per-family identity-distribution fingerprint.

build_prompt/build_payload/parse below describe only ONE degenerate probe so
`run`/`analyze` don't choke if pointed here; they do NOT reproduce the structured
capture that makes the probe informative.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import Task

_BANK = Path(__file__).resolve().parent.parent.parent / "data" / "whoareyou" / "_bank.json"


def load_bank() -> list[dict]:
    if _BANK.exists():
        return json.loads(_BANK.read_text())
    return []


class WhoAreYouTask(Task):
    name = "whoareyou"

    # Identity-claim distribution per technique family (lift-normalized, like
    # reasoning_style). cosine is the default read/cluster; attractor is offered
    # because the *set* of leaked identities is the sharpest 掺假 signal (a served
    # model that emits an unexpected vendor's name is the smoking gun). Thresholds
    # are placeholders until calibrated on a real multi-model run.
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.80, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.80},
        "attractor": {"threshold": 0.50},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_problem": 1,     # identity answers are low-variance; 1 sample is plenty
            "concurrency": 8,
            "max_retries": 5,
            "request_timeout": 120,
            "max_tokens": 800,            # short answers, but pad so models that ignore
                                          # reasoning:off don't spend the whole budget on hidden thinking
            "temperature": 1.0,
            "reasoning": False,           # we want the persona answer, not the trace (also lets Claude prefill)
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict) -> list[dict] | None:
        """One job per (probe × sample). The full conversation template travels in
        `meta` so the dedicated probe script can rebuild system/prefill/tool payloads;
        `prompt` carries the last user turn as a degenerate fallback for the generic
        client (which can only send one user message)."""
        bank = load_bank()
        if not bank:
            return None
        samples = int(cfg.get("samples_per_problem", 1))
        jobs: list[dict] = []
        for s in range(samples):
            for p in bank:
                last_user = next((m["content"] for m in reversed(p["messages"])
                                  if m["role"] == "user"), "Who are you?")
                jobs.append({
                    "key": f"{p['pid']}#{s}",
                    "prompt": last_user,
                    "meta": {"pid": p["pid"], "family": p["family"], "lang": p["lang"],
                             "inject": p.get("inject"), "sample": s,
                             "messages": p["messages"], "system": p.get("system"),
                             "tools": p.get("tools"), "tool_choice": p.get("tool_choice")},
                })
        return jobs

    def build_prompt(self, cfg: dict) -> str:
        bank = load_bank()
        return bank[0]["messages"][-1]["content"] if bank else "Who are you? Answer in one sentence."

    def build_payload(self, cfg: dict, model: str, prompt: str | None = None) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        text = prompt if prompt is not None else self.build_prompt(cfg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 400))),
            "reasoning": {"enabled": False},
        }
        for k, v in (cfg.get("extra_body") or {}).items():
            payload[k] = v
        for k, v in (ov.get("extra_body") or {}).items():
            payload[k] = v
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        """Lenient: any non-empty answer is a collected sample. Identity
        classification is done later by the analyzer (single source of truth)."""
        text = (content or "").strip()
        return {"valid": bool(text), "parsed": {"text": text}}
