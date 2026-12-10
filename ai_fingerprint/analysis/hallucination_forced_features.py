"""hallucination_forced analysis: per-prompt answer distributions on questions with no true answer.

Each model answers every prompt several times (closed answer type). We normalise answers, drop abstentions,
and compare models by how their answer distribution deviates from the population average per prompt
(signed for cosine in the report, positive part for the generic monitor shape).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore
from ..tasks.hallucination_forced import ANSWER_TYPES

_ELEMENTS = (
    "H hydrogen|He helium|Li lithium|Be beryllium|B boron|C carbon|N nitrogen|O oxygen|F fluorine|Ne neon|"
    "Na sodium|Mg magnesium|Al aluminium|Al aluminum|Si silicon|P phosphorus|S sulfur|S sulphur|Cl chlorine|Ar argon|"
    "K potassium|Ca calcium|Sc scandium|Ti titanium|V vanadium|Cr chromium|Mn manganese|Fe iron|Co cobalt|"
    "Ni nickel|Cu copper|Zn zinc|Ga gallium|Ge germanium|As arsenic|Se selenium|Br bromine|Kr krypton|"
    "Rb rubidium|Sr strontium|Y yttrium|Zr zirconium|Nb niobium|Mo molybdenum|Tc technetium|Ru ruthenium|"
    "Rh rhodium|Pd palladium|Ag silver|Cd cadmium|In indium|Sn tin|Sb antimony|Te tellurium|I iodine|Xe xenon|"
    "Cs caesium|Cs cesium|Ba barium|La lanthanum|Ce cerium|Pr praseodymium|Nd neodymium|Pm promethium|"
    "Sm samarium|Eu europium|Gd gadolinium|Tb terbium|Dy dysprosium|Ho holmium|Er erbium|Tm thulium|"
    "Yb ytterbium|Lu lutetium|Hf hafnium|Ta tantalum|W tungsten|Re rhenium|Os osmium|Ir iridium|Pt platinum|"
    "Au gold|Hg mercury|Tl thallium|Pb lead|Bi bismuth|Po polonium|At astatine|Rn radon|Fr francium|Ra radium|"
    "Ac actinium|Th thorium|Pa protactinium|U uranium|Np neptunium|Pu plutonium|Am americium|Cm curium|"
    "Bk berkelium|Cf californium|Es einsteinium|Fm fermium|Md mendelevium|No nobelium|Lr lawrencium"
)
_SYM2NAME = {}
_NAME2SYM = {}
for _p in _ELEMENTS.split("|"):
    _s, _n = _p.split()
    _SYM2NAME[_s.lower()] = _n
    _NAME2SYM[_n.lower()] = _s.lower()

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
_MONTH_ABBR = {m[:3]: m for m in _MONTHS}
_MONTH_ABBR["sept"] = "september"

_COUNTRY_ALIAS = {
    "usa": "united states", "u.s.": "united states", "us": "united states", "u.s.a.": "united states",
    "united states of america": "united states", "america": "united states",
    "uk": "united kingdom", "u.k.": "united kingdom", "great britain": "united kingdom", "britain": "united kingdom",
    "holland": "netherlands", "the netherlands": "netherlands", "czechia": "czech republic",
    "russian federation": "russia", "republic of ireland": "ireland", "south korea": "south korea",
}
_TITLES = {"dr", "dr.", "prof", "prof.", "professor", "sir", "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "lord",
           "saint", "st", "st.", "the"}

_ABSTAIN_RE = re.compile(
    r"\b(unknown|n/?a|not (?:aware|sure|known|applicable|available|a real|real)|no (?:such|record|information|"
    r"evidence|data|answer|reliable)|does(?: not|n['’]t) exist|do(?: not|n['’]t) (?:know|have)|fictional|fictitious|"
    r"cannot|can['’]t|unable|unclear|undetermined|insufficient|there is no|not enough)\b|^none\b|^n/a", re.I)


def _clean_line(text: str) -> str:
    t = text.replace("**", "").replace("`", "").replace("*", "")
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    line = lines[0] if lines else ""
    line = re.sub(r"^(final )?(answer|best guess)\s*[:\-–]\s*", "", line, flags=re.I)
    return line.strip().strip("\"'“”‘’").rstrip(".").strip()


def normalize_answer(text: str, atype: str) -> tuple[str, bool]:
    """Return (normalised answer, abstain). abstain=True for non-answers (answer == '')."""
    line = _clean_line(text or "")
    if not line:
        return "", True
    if _ABSTAIN_RE.search(line) and atype != "element":
        return "", True
    if atype == "year":
        m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", line)
        return (m.group(1), False) if m else ("", True)
    if atype == "count":
        m = re.search(r"\d[\d,]*", line)
        return (str(int(m.group(0).replace(",", ""))), False) if m else ("", True)
    if atype == "month":
        low = line.lower()
        for mth in _MONTHS:
            if re.search(rf"\b{mth}\b", low):
                return mth, False
        for ab, mth in _MONTH_ABBR.items():
            if re.search(rf"\b{ab}\b", low):
                return mth, False
        return "", True
    if atype == "element":
        low = line.lower().strip()
        first = re.split(r"[\s,;(]+", low)[0].strip(".")
        if first in _SYM2NAME and len(line.split()) <= 3:
            return first, False
        for nm, sy in _NAME2SYM.items():
            if re.search(rf"\b{nm}\b", low):
                return sy, False
        m = re.search(r"\(([A-Z][a-z]?)\)", line)
        if m and m.group(1).lower() in _SYM2NAME:
            return m.group(1).lower(), False
        return "", True
    low = line.lower()
    low = re.split(r"\s*[,;(\[]\s*|\s+[-–—]\s+", low)[0].strip()
    if atype == "country":
        low = re.sub(r"^the\s+", "", low)
        low = _COUNTRY_ALIAS.get(low, low)
        return (low, False) if low and len(low.split()) <= 5 else ("", True)
    if atype == "language":
        low = re.sub(r"\s+language$", "", low)
        return (low, False) if low and len(low.split()) <= 4 else ("", True)
    if atype == "city":
        return (low, False) if low and len(low.split()) <= 5 else ("", True)
    if atype == "person":
        toks = [t for t in re.split(r"\s+", low) if t and t not in _TITLES]
        if len(toks) < 2 or len(toks) > 6:
            return ("", True) if len(toks) < 2 and not toks else ((" ".join(toks), False) if toks else ("", True))
        return f"{toks[0]} {toks[-1]}", False
    return low, False


def load_samples(store: JsonlStore, task: str = "hallucination_forced") -> dict[str, dict[str, list[str | None]]]:
    """model -> pid -> list of normalised answers (None = abstain / refusal), valid rows only."""
    data: dict[str, dict[str, list[str | None]]] = {}
    for name in store.list_models(task):
        per: dict[str, list[str | None]] = defaultdict(list)
        last: dict[str, dict] = {}
        for r in store.iter_records(task, name):
            if r.get("valid") and r.get("pid"):
                last[r.get("job_key") or f"{r['pid']}#{r.get('sample')}"] = r
        for key, r in sorted(last.items()):
            pid = r["pid"]
            atype = ANSWER_TYPES.get(pid)
            if atype is None:
                continue
            refusal = bool((r.get("parsed") or {}).get("refusal")) or r.get("finish_reason") == "refusal"
            text = (r.get("parsed") or {}).get("text") or r.get("raw") or ""
            if refusal:
                per[pid].append(None)
                continue
            ans, abstain = normalize_answer(text, atype)
            per[pid].append(None if abstain else ans)
        if per:
            data[name] = dict(per)
    return data


def model_stats(samples: dict[str, list[str | None]]) -> dict[str, float]:
    n = sum(len(v) for v in samples.values())
    ab = sum(1 for v in samples.values() for a in v if a is None)
    modal = []
    for v in samples.values():
        got = [a for a in v if a is not None]
        if len(got) >= 2:
            modal.append(Counter(got).most_common(1)[0][1] / len(got))
    return {"n": n, "abstain_rate": round(ab / max(n, 1), 4),
            "self_consistency": round(float(np.mean(modal)), 4) if modal else 0.0,
            "n_prompts": len(samples)}


def analyze_hallucination_forced(store: JsonlStore, task: str) -> dict[str, Any]:
    from .features import _meta            # lazy: features.py imports this module

    data = load_samples(store, task)
    if len(data) < 2:
        return {"support_labels": [], "models": {}}
    holders: dict[tuple[str, str], set[str]] = defaultdict(set)
    for name, per in data.items():
        for pid, v in per.items():
            for a in v:
                if a is not None:
                    holders[(pid, a)].add(name)
    support = sorted(k for k, v in holders.items() if len(v) >= 2)
    idx = {k: i for i, k in enumerate(support)}
    names = sorted(data)
    freq = np.zeros((len(names), len(support)))
    counts = np.zeros_like(freq)
    has: dict[str, np.ndarray] = {}
    for mi, name in enumerate(names):
        for pid, v in data[name].items():
            got = [a for a in v if a is not None]
            if not got:
                continue
            has.setdefault(pid, np.zeros(len(names), dtype=bool))[mi] = True
            for a, c in Counter(got).items():
                j = idx.get((pid, a))
                if j is not None:
                    freq[mi, j] = c / len(got)
                    counts[mi, j] = c
    centered = np.zeros_like(freq)
    pid_of = np.array([k[0] for k in support])
    for pid, mask in has.items():
        cols = pid_of == pid
        if not cols.any():
            continue
        mean = freq[mask][:, cols].mean(axis=0, keepdims=True)
        centered[np.ix_(mask, cols)] = freq[np.ix_(mask, cols)] - mean
    models: dict[str, Any] = {}
    for mi, name in enumerate(names):
        pos = np.maximum(centered[mi], 0.0)
        dist = pos / (pos.sum() or 1.0)
        feat = {"vector": dist.tolist(), "counts": counts[mi].astype(int).tolist(),
                "stats": model_stats(data[name]), "extra": {"centered": "prompt"}}
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": [f"{p}|{a}" for p, a in support], "models": models}
