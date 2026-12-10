"""Build the summary artifact from JSONL storage (model = narrative unit).

Dispatch by task:
  - random_number → value-histogram fingerprint over [lo, hi] (original behavior,
    schema unchanged: models[name] carries numbers/distribution/stats).
  - word_list → generic fingerprint via analysis.features analyzers
    (models[name] carries vector/counts/stats/extra).

Both paths share the same downstream cosine/JS similarity + cosine/chi2 clustering.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore
from .fingerprint import (distribution, stats, similarity, extract_number_v2,
                          homogeneity_pvalue, homogeneity_pvalue_counts)
from .cluster import cluster_from_cosine, cluster_from_pvalues
from .features import ANALYZERS
from .attractor import attractor_matrix


def _cluster(names, cos_m, js_m, models, cluster_method, family_threshold,
             alpha, correction, pv_fn, attr_m=None):
    """Shared clustering across scales.

    - cosine:    distribution-shape similarity, cosine ≥ family_threshold ⇒ family.
    - chi2:      statistical same-distribution test (pv_fn), adjusted-p ≥ alpha ⇒ family.
    - attractor: coarse attractor-set overlap (attr_m), Jaccard ≥ family_threshold ⇒ family.
    """
    n_m = len(names)
    if cluster_method == "chi2":
        pv = np.ones((n_m, n_m))
        for i in range(n_m):
            for j in range(i + 1, n_m):
                p = pv_fn(i, j)
                pv[i, j] = pv[j, i] = p
        return cluster_from_pvalues(names, pv.tolist(), jsd=js_m.tolist(),
                                    alpha=alpha, correction=correction)
    if cluster_method == "attractor":
        return cluster_from_cosine(names, attr_m,
                                   family_threshold=family_threshold)
    return cluster_from_cosine(names, cos_m.tolist(),
                               family_threshold=family_threshold)


def _sim_matrices(names, vecs):
    n_m = len(names)
    cos_m = np.zeros((n_m, n_m))
    js_m = np.zeros_like(cos_m)
    for i in range(n_m):
        for j in range(n_m):
            sim = similarity(vecs[names[i]], vecs[names[j]])
            cos_m[i, j] = sim["cosine"]
            js_m[i, j] = sim["js"]
    return cos_m, js_m


def _build_summary_numbers(store, task, lo, hi, family_threshold,
                           cluster_method, alpha, correction,
                           attractor_min_frac, attractor_max_k) -> dict[str, Any]:
    model_names = store.list_models(task)
    models: dict[str, dict] = {}
    dists: dict[str, np.ndarray] = {}

    for name in model_names:
        numbers: list[int] = []
        latencies: list[float] = []
        total_tokens = 0
        errors = 0
        source = ""
        model_id = name
        for r in store.iter_records(task, name):
            source = r.get("source") or source
            model_id = r.get("model_id") or model_id
            n = extract_number_v2(r.get("raw"), lo, hi)
            if n is not None:
                numbers.append(n)
                if r.get("latency"):
                    latencies.append(float(r["latency"]))
                tt = (r.get("usage") or {}).get("total_tokens")
                if tt:
                    total_tokens += int(tt)
            elif r.get("error"):
                errors += 1
        if not numbers:
            continue
        d = distribution(numbers, lo, hi)
        dists[name] = d
        models[name] = {
            "stats": stats(numbers),
            "errors": errors,
            "total_tokens": total_tokens,
            "mean_latency": float(np.mean(latencies)) if latencies else None,
            "distribution": d.tolist(),
            "numbers": numbers,
            "source": source,
            "model_id": model_id,
        }

    names = list(models.keys())
    cos_m, js_m = _sim_matrices(names, dists)
    # attractor mass = fraction on each integer value that actually occurred
    masses = {n: {lo + i: float(f) for i, f in enumerate(dists[n]) if f > 0}
              for n in names}
    attr_m, attractors = attractor_matrix(names, masses,
                                          attractor_min_frac, attractor_max_k)
    for n in names:
        models[n]["attractors"] = attractors[n]
    cluster = _cluster(
        names, cos_m, js_m, models, cluster_method, family_threshold, alpha, correction,
        pv_fn=lambda i, j: homogeneity_pvalue(models[names[i]]["numbers"],
                                              models[names[j]]["numbers"], lo, hi),
        attr_m=attr_m,
    )
    return {
        "range": [lo, hi],
        "task": task,
        "models": models,
        "similarity": {"cosine": cos_m.tolist(), "js": js_m.tolist(),
                       "attractor": attr_m, "labels": names},
        "cluster": cluster,
    }


def _build_summary_generic(store, task, family_threshold,
                           cluster_method, alpha, correction,
                           attractor_min_frac, attractor_max_k) -> dict[str, Any]:
    res = ANALYZERS[task](store, task)
    models = res["models"]
    support = res["support_labels"]
    names = list(models.keys())
    vecs = {n: np.asarray(models[n]["vector"], dtype=float) for n in names}
    cos_m, js_m = _sim_matrices(names, vecs)
    # attractor mass = fraction on each support label (from the shared-support counts)
    masses: dict[str, dict] = {}
    for n in names:
        c = np.asarray(models[n]["counts"], dtype=float)
        tot = c.sum()
        masses[n] = ({support[i]: float(c[i] / tot) for i in range(min(len(support), len(c))) if c[i] > 0}
                     if tot > 0 else {})
    attr_m, attractors = attractor_matrix(names, masses,
                                          attractor_min_frac, attractor_max_k)
    for n in names:
        models[n]["attractors"] = attractors[n]
    cluster = _cluster(
        names, cos_m, js_m, models, cluster_method, family_threshold, alpha, correction,
        pv_fn=lambda i, j: homogeneity_pvalue_counts(models[names[i]]["counts"],
                                                     models[names[j]]["counts"]),
        attr_m=attr_m,
    )
    return {
        "task": task,
        "support_labels": support,
        "models": models,
        "similarity": {"cosine": cos_m.tolist(), "js": js_m.tolist(),
                       "attractor": attr_m, "labels": names},
        "cluster": cluster,
    }


def build_summary(store: JsonlStore, task: str, lo: int, hi: int,
                  family_threshold: float = 0.90,
                  cluster_method: str = "cosine",
                  alpha: float = 0.05,
                  correction: str = "fdr",
                  attractor_min_frac: float = 0.05,
                  attractor_max_k: int = 8) -> dict[str, Any]:
    if task in ANALYZERS:
        return _build_summary_generic(store, task, family_threshold,
                                      cluster_method, alpha, correction,
                                      attractor_min_frac, attractor_max_k)
    return _build_summary_numbers(store, task, lo, hi, family_threshold,
                                  cluster_method, alpha, correction,
                                  attractor_min_frac, attractor_max_k)


def write_summary(summary: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
