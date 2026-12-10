"""Local reasoning-trace extraction pass for reasoning_style / swe_reasoning_style.

Extracts reasoning text directly from provider responses stored in each model's
JSONL file and recomputes `reason_words` and `valid`:

  - openai-compat: `choices[0].message.reasoning_content` (or `.reasoning`) -> tier "raw".
  - anthropic: `content[]` blocks with `type == "thinking"` -> tier "summary" (or "raw"
    when full thinking text is returned).
  - gemini_native: `candidates[0].content.parts[]` with `thought == true` -> tier "summary".
  - missing/errored -> tier "none" / "err".

Idempotent: records that already carry a non-empty `reasoning` trace and a
completed tier are preserved untouched.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z]+")
_DONE_TIERS = ("raw", "summary")


def _extract_local(style: str, response: dict) -> dict[str, Any]:
    """Extract {reasoning, reasoning_tier} purely from the stored API response."""
    if style == "anthropic":
        parts = [
            b["thinking"]
            for b in (response.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking")
        ]
        text = "\n".join(parts).strip()
        if text:
            return {"reasoning": text, "reasoning_tier": "summary"}
        return {"reasoning": "", "reasoning_tier": "none"}

    if style == "gemini_native":
        cand_parts = ((response.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        parts = [
            p["text"]
            for p in cand_parts
            if isinstance(p, dict) and p.get("thought") and p.get("text")
        ]
        text = "\n".join(parts).strip()
        if text:
            return {"reasoning": text, "reasoning_tier": "summary"}
        return {"reasoning": "", "reasoning_tier": "none"}

    # openai / openai-compatible
    msg = (response.get("choices") or [{}])[0].get("message") or {}
    rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(rc, str) and rc.strip():
        return {"reasoning": rc, "reasoning_tier": "raw"}
    return {"reasoning": "", "reasoning_tier": "none"}


async def enrich_model_file(session, store, spec, cfg: dict, task: str = "reasoning_style") -> dict[str, int]:
    """Extract reasoning traces locally for `spec` and rewrite its JSONL atomically."""
    del session  # purely local; no outbound network calls
    min_words = int(cfg.get("min_reason_words", 15))
    records = store.read_records(task, spec.name)
    if not records:
        return {}

    path = store.path_for(task, spec.name)
    tiers: dict[str, int] = {}
    changed = False

    for rec in records:
        if rec.get("reasoning_tier") in _DONE_TIERS and (rec.get("reasoning") or "").strip():
            tiers[rec["reasoning_tier"]] = tiers.get(rec["reasoning_tier"], 0) + 1
            continue
        if rec.get("error") is not None or not rec.get("response"):
            tier = "err" if rec.get("error") else (rec.get("reasoning_tier") or "none")
            changed |= (rec.get("reasoning_tier") != tier or rec.get("valid") is not False)
            rec["reasoning"] = rec.get("reasoning") or ""
            rec["reasoning_tier"] = tier
            rec["reason_words"] = 0
            rec["valid"] = False
            tiers[tier] = tiers.get(tier, 0) + 1
            continue

        ext = _extract_local(spec.style, rec["response"])
        reasoning = ext["reasoning"]
        rwords = len(_WORD_RE.findall(reasoning)) if reasoning else 0
        rec["reasoning"] = reasoning
        rec["reasoning_tier"] = ext["reasoning_tier"]
        rec["reason_words"] = rwords
        rec["valid"] = bool(ext["reasoning_tier"] in _DONE_TIERS and rwords >= min_words)
        tiers[rec["reasoning_tier"]] = tiers.get(rec["reasoning_tier"], 0) + 1
        changed = True

    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    return tiers
