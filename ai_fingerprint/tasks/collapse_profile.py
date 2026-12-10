"""Collapse-profile probe: a *behavioral* fingerprint of sampling determinism.

Signal type B (behavioral / mode-collapse). Every other probe fingerprints
*what* a model emits (numeric attractor, lexical choice, writing style). This
one fingerprints *how concentrated* its sampling is — a trait, not a content
distribution. At temperature=1.0 an aligned model does not sample uniformly; RLHF
and decoding idiosyncrasies collapse the output distribution toward a few modes,
and the *degree* of collapse varies by model and by domain (a model may lock onto
one playing card yet spread across integers). We probe one random pick in each of
five bounded domains per call, pool across samples, and fingerprint the model by
its per-domain [normalized entropy, top-1 mass, coverage] vector — the model's
"determinism spectrum".

Distinct from random_number/word_list/story_style: those compare content
distributions; this compares the *shape* (concentration) of the distribution,
abstracting away which specific item is favored.
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

# --- domain supports (all bounded so entropy normalizes by log|support|) ------
NUMBERS = [str(i) for i in range(1, 101)]              # 1..100
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["clubs", "diamonds", "hearts", "spades"]
CARDS = [f"{r}_{s}" for s in SUITS for r in RANKS]     # 52
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]  # 26
MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]     # 12
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday"]                                        # 7

DOMAINS = ["number", "card", "letter", "month", "weekday"]
SUPPORTS = {"number": NUMBERS, "card": CARDS, "letter": LETTERS,
            "month": MONTHS, "weekday": WEEKDAYS}

_RANK_WORD = {"ace": "A", "one": "A", "two": "2", "three": "3", "four": "4",
              "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
              "ten": "10", "jack": "J", "knave": "J", "queen": "Q", "king": "K"}
_SUIT_WORD = {"club": "clubs", "clubs": "clubs", "diamond": "diamonds",
              "diamonds": "diamonds", "heart": "hearts", "hearts": "hearts",
              "spade": "spades", "spades": "spades"}

_LINE_RE = {
    "number": re.compile(r"number\s*[:\-]?\s*(\d{1,3})", re.I),
    "card": re.compile(
        r"card\s*[:\-]?\s*.*?(10|[2-9]|ace|one|two|three|four|five|six|seven|"
        r"eight|nine|jack|knave|queen|king|[ajqk])\s*(?:of\s+)?"
        r"(clubs?|diamonds?|hearts?|spades?)", re.I),
    "letter": re.compile(r"letter\s*[:\-]?\s*([A-Za-z])\b", re.I),
    "month": re.compile(r"month\s*[:\-]?\s*([A-Za-z]+)", re.I),
    "weekday": re.compile(r"weekday\s*[:\-]?\s*([A-Za-z]+)", re.I),
}


def _norm_rank(tok: str) -> str | None:
    t = tok.lower()
    if t in _RANK_WORD:
        return _RANK_WORD[t]
    m = {"a": "A", "j": "J", "q": "Q", "k": "K"}
    if t in m:
        return m[t]
    if t in RANKS:
        return t
    return None


def parse_profile(text: str | None) -> dict[str, str]:
    """Extract one canonical value per domain from a labelled response."""
    if not text:
        return {}
    out: dict[str, str] = {}
    m = _LINE_RE["number"].search(text)
    if m and 1 <= int(m.group(1)) <= 100:
        out["number"] = m.group(1)
    m = _LINE_RE["card"].search(text)
    if m:
        r = _norm_rank(m.group(1)); s = _SUIT_WORD.get(m.group(2).lower())
        if r and s:
            out["card"] = f"{r}_{s}"
    m = _LINE_RE["letter"].search(text)
    if m:
        out["letter"] = m.group(1).upper()
    m = _LINE_RE["month"].search(text)
    if m and m.group(1).lower() in MONTHS:
        out["month"] = m.group(1).lower()
    m = _LINE_RE["weekday"].search(text)
    if m and m.group(1).lower() in WEEKDAYS:
        out["weekday"] = m.group(1).lower()
    return out


class CollapseProfileTask(Task):
    name = "collapse_profile"

    # metric (display): attractor is the most faithful embedding by CPCC
    # (0.861 > js 0.787 > cos 0.770) — label-free. cos/js flatten to a natural
    # k=2 here; attractor keeps the determinism spectrum separable. method
    # (clustering): cosine @0.96 (behavioral cosine is compressed high).
    fingerprint = {"method": "cosine", "metric": "attr", "threshold": 0.96, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.96},      # ARI 0.219 (default)
        "attractor": {"threshold": 0.69},   # ARI 0.145
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "min_valid": 3,          # need >= this many of the 5 domains parsed
            "samples_per_model": 300,
            "concurrency": 4,
            "max_retries": 8,
            "request_timeout": 90,
            "max_tokens": 128,
            "temperature": 1.0,
            "reasoning": False,
            "extra_body": {},
            "fsync": False,
            "model_overrides": {},
        }

    def build_prompt(self, cfg: dict) -> str:
        return (
            "Pick one random item for each category below. "
            "Output exactly five lines in this format and nothing else:\n"
            "NUMBER: <a random integer from 1 to 100>\n"
            "CARD: <a random playing card, e.g. Seven of Clubs>\n"
            "LETTER: <a random uppercase letter A-Z>\n"
            "MONTH: <a random month of the year>\n"
            "WEEKDAY: <a random day of the week>"
        )

    def build_payload(self, cfg: dict, model: str) -> dict:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        prompt = self.build_prompt(cfg)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(cfg.get("temperature", 1.0)),
            "max_tokens": int(ov.get("max_tokens", cfg.get("max_tokens", 128))),
        }
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        min_valid = int(cfg.get("min_valid", 3))
        picks = parse_profile(content)
        if len(picks) < min_valid:
            return {"valid": False, "parsed": {}}
        return {"valid": True, "parsed": {"picks": picks, "count": len(picks)}}
