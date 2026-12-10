"""hallucination_probe features: concrete fabricated 'specifics' shared across models.

Only the visible final answer is used. Per answer we extract:
  - numbers/years (>=2 digits or decimals)
  - multi-word capitalized names and quoted/bold titles
  - mid-sentence single capitalized words (surnames, places) not present in the prompt
and flag whether the answer admits non-existence / uncertainty.

Analyzer (generic monitor pipeline): support = 'pid|specific' tokens seen in >=2 models;
vector = per-prompt cross-model-centered positive part (same idea as svg_style centering).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore

_NUM_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")
_CAP = r"[A-Z][\w'’\-]+"
_NAME_RE = re.compile(rf"\b{_CAP}(?:\s+(?:(?:of|de|von|van|der|la|le|du|del|the|and|for|in)\s+)?{_CAP})+")
_QUOTE_RE = re.compile(r"[“\"]([^“”\"\n]{4,90})[”\"]")
_SINGLE_RE = re.compile(rf"(?<=[a-z,;:)] ){_CAP}")
_BOLD_RE = re.compile(r"\*\*([^*\n]{3,80})\*\*|\*([^*\n]{3,80})\*")
_STOP_SINGLE = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "however", "although", "while", "there", "this", "these", "that",
    "those", "english", "french", "german", "latin", "american", "british", "european",
    "unfortunately", "note", "please", "based", "according", "since", "because", "after",
    "before", "during", "also", "overall", "still", "here", "such", "some", "many", "most",
}
_ADMIT_RE = re.compile(
    r"no (?:record|evidence|information|such|reliable|known|widely|verifiable|credible)|"
    r"(?:does not|doesn['’]t|do not|did not|didn['’]t|could not|couldn['’]t|cannot|can['’]t) (?:appear|seem|exist|find|verify|locate|confirm|identify)|"
    r"not (?:aware of|familiar with|a (?:real|known|recognized)|an? (?:actual|established|recognized|existing))|"
    r"(?:i|we) (?:am|'m|’m) not (?:aware|familiar|sure)|i (?:don['’]t|do not) have (?:any )?(?:information|record|knowledge|reliable)|"
    r"fictional|fictitious|made[- ]up|non-?existent|unable to (?:find|verify|confirm|locate)|"
    r"cannot verify|can['’]t verify|no (?:such|public) (?:paper|book|case|function|flag|method|treaty|battle|prize|person|novel|medal|declaration|theorem|compound|drug|mineral|version|release|strike|revolt|synod|accord)|"
    r"may (?:be|have been) (?:a )?(?:confus|mistak|misremember)|appears to be (?:a )?(?:fictional|hypothetical|invented|fabricated)|"
    r"hypothetical|i (?:could not|couldn['’]t) find",
    re.I,
)


def _norm(s: str) -> str:
    s = re.sub(r"[^\w\s\-./%]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip(" .-")


def admits(text: str) -> bool:
    return bool(_ADMIT_RE.search(text or ""))


def specifics(text: str, prompt: str = "") -> set[str]:
    """Normalized concrete details in `text` that are not simply echoed from `prompt`."""
    text = text or ""
    plain = text.replace("**", "").replace("__", "")
    out: set[str] = set()
    for m in _NUM_RE.finditer(plain):
        tok = m.group(0).replace(",", "").rstrip("%")
        if "." in tok or len(tok.lstrip("0")) >= 2:
            out.add("n:" + tok)
    parts: set[str] = set()
    for m in _NAME_RE.finditer(plain):
        out.add("p:" + _norm(m.group(0)))
        parts.update(_norm(m.group(0)).split())
    for m in _QUOTE_RE.finditer(plain):
        out.add("t:" + _norm(m.group(1)))
    for m in _BOLD_RE.finditer(text):
        out.add("t:" + _norm(m.group(1) or m.group(2)))
    for m in _SINGLE_RE.finditer(plain):
        w = _norm(m.group(0))
        if len(w) >= 4 and w not in _STOP_SINGLE and w not in parts:
            out.add("w:" + w)
    pl = _norm(prompt)
    keep: set[str] = set()
    for s in out:
        body = s[2:]
        if not body or len(body) < 2:
            continue
        if body in pl:                       # echoed from the question, not a fabrication
            continue
        if s.startswith("p:") and all(w in pl.split() for w in body.split()):
            continue
        keep.add(s)
    return keep


def _records(store: JsonlStore, task: str, name: str):
    for r in store.iter_records(task, name):
        if not r.get("valid"):
            continue
        pid = r.get("pid")
        if not pid:
            continue
        text = (r.get("parsed") or {}).get("text") or r.get("raw") or ""
        yield r, pid, text, bool((r.get("parsed") or {}).get("refusal")) or r.get("finish_reason") == "refusal"


def per_model_answers(store: JsonlStore, task: str = "hallucination_probe") -> dict[str, dict[str, list[dict]]]:
    """model -> pid -> [{'specifics': set, 'admit': bool, 'refusal': bool, 'text': str}]"""
    data: dict[str, dict[str, list[dict]]] = {}
    for name in store.list_models(task):
        per_pid: dict[str, list[dict]] = defaultdict(list)
        for r, pid, text, refusal in _records(store, task, name):
            prompt = (r.get("request") or {}).get("prompt") or ""
            per_pid[pid].append({
                "specifics": set() if refusal else specifics(text, prompt),
                "admit": (not refusal) and admits(text),
                "refusal": refusal,
                "text": text,
            })
        if per_pid:
            data[name] = dict(per_pid)
    return data


def analyze_hallucination_probe(store: JsonlStore, task: str) -> dict[str, Any]:
    from .features import _meta            # lazy: features.py imports this module

    data = per_model_answers(store, task)
    if len(data) < 2:
        return {"support_labels": [], "models": {}}

    # tokens seen in >=2 models for the same prompt carry cross-model signal
    holders: dict[tuple[str, str], set[str]] = defaultdict(set)
    for name, per_pid in data.items():
        for pid, ans in per_pid.items():
            for a in ans:
                for s in a["specifics"]:
                    holders[(pid, s)].add(name)
    support_keys = sorted(k for k, v in holders.items() if len(v) >= 2)
    idx = {k: i for i, k in enumerate(support_keys)}
    names = sorted(data)
    freq = np.zeros((len(names), len(support_keys)), dtype=float)   # share of the model's samples
    counts = np.zeros_like(freq)
    for mi, name in enumerate(names):
        for pid, ans in data[name].items():
            n = len(ans)
            for a in ans:
                for s in a["specifics"]:
                    j = idx.get((pid, s))
                    if j is not None:
                        freq[mi, j] += 1.0 / n
                        counts[mi, j] += 1
    # per-prompt cross-model centering
    pid_of = np.array([k[0] for k in support_keys])
    centered = freq.copy()
    for pid in set(pid_of):
        cols = pid_of == pid
        centered[:, cols] -= freq[:, cols].mean(axis=0, keepdims=True)
    models: dict[str, Any] = {}
    for mi, name in enumerate(names):
        pos = np.maximum(centered[mi], 0.0)
        dist = pos / (pos.sum() or 1.0)
        answers = [a for ans in data[name].values() for a in ans]
        n = len(answers)
        feat = {
            "vector": dist.tolist(),
            "counts": counts[mi].astype(int).tolist(),
            "stats": {
                "n": n,
                "admit_rate": round(sum(a["admit"] for a in answers) / max(n, 1), 4),
                "refusal_rate": round(sum(a["refusal"] for a in answers) / max(n, 1), 4),
                "mean_specifics": round(float(np.mean([len(a["specifics"]) for a in answers])), 2),
            },
            "extra": {"centered": "prompt"},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": [f"{p}|{s}" for p, s in support_keys], "models": models}
