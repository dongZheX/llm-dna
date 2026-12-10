"""Tokenizer-probe fingerprints: per-copy prompt-token counts over a fixed string bank."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore

MIN_STRINGS = 30   # a model needs at least this many strings with both x1 and x8 counts


def prompt_tokens(rec: dict) -> int | None:
    """Total prompt tokens. OpenAI-style prompt_tokens wins when non-zero (some gateways also emit a
    zeroed input_tokens); anthropic usage excludes cached tokens from input_tokens, so add them back."""
    u = (rec.get("response") or {}).get("usage") or {}
    if u.get("prompt_tokens"):
        return int(u["prompt_tokens"])
    if "input_tokens" in u:
        return int(u["input_tokens"] or 0) + int(u.get("cache_read_input_tokens") or 0) \
            + int(u.get("cache_creation_input_tokens") or 0)
    pt = (rec.get("usage") or {}).get("prompt_tokens")
    return int(pt) if pt is not None else None


def per_copy_counts(store: JsonlStore, task: str, name: str) -> dict[str, float]:
    """sid -> (n8 - n1) / 7 for one model (only strings where both probes returned prompt_tokens)."""
    n: dict[tuple[str, int], int] = {}
    for r in store.iter_records(task, name):
        pt = prompt_tokens(r)
        if r.get("error") is not None or pt is None:
            continue
        n[(r["sid"], int(r["mult"]))] = pt
    out: dict[str, float] = {}
    for sid in {s for s, _ in n}:
        if (sid, 1) in n and (sid, 8) in n:
            out[sid] = (n[(sid, 8)] - n[(sid, 1)]) / 7.0
    return out


def analyze_tokenizer_probe(store: JsonlStore, task: str) -> dict[str, Any]:
    from .features import _meta  # lazy: features imports this module at import time

    per_model = {m: per_copy_counts(store, task, m) for m in store.list_models(task)}
    per_model = {m: c for m, c in per_model.items() if len(c) >= MIN_STRINGS}
    if not per_model:
        return {"support_labels": [], "models": {}}
    sids = sorted(set().union(*[set(c) for c in per_model.values()]))
    mat = np.array([[c.get(s, np.nan) for s in sids] for c in per_model.values()], dtype=float)
    gmean = np.nanmean(mat, axis=0)
    labels = [f"{s}+" for s in sids] + [f"{s}-" for s in sids]
    models: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(per_model):
        dev = np.nan_to_num(mat[i] - gmean, nan=0.0)
        # two non-negative halves keep the full signed deviation (cosine on [pos|neg] == cosine on dev)
        vec = np.concatenate([np.maximum(dev, 0.0), np.maximum(-dev, 0.0)])
        total = vec.sum() or 1.0
        dist = vec / total
        raw = {s: round(float(mat[i, j]), 3) for j, s in enumerate(sids) if not np.isnan(mat[i, j])}
        models[name] = {
            "vector": dist.tolist(),
            "counts": np.rint(dist * 1_000_000).astype(int).tolist(),
            "stats": {"n": len(raw), "mean_tokens_per_copy": round(float(np.nanmean(mat[i])), 2)},
            "extra": {"per_copy": raw, "centered": "cross-model mean"},
            **_meta(store, task, name),
        }
    return {"support_labels": labels, "models": models}
