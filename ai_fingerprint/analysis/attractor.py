"""Attractor-overlap fingerprint — a *coarse* similarity scale.

Motivation: cosine / chi² compare the full probability vector, so two models
that both collapse onto the same handful of "attractor" values are still split
apart when the *weights* on those values differ (e.g. one model puts 43% on 247,
another only 3%). At a coarser scale — "which small set of values does the model
gravitate to, out of the whole space?" — those two models are alike.

This module fingerprints each model by its *attractor set*: the labels that carry
non-trivial mass (freq ≥ min_frac, capped to the top-k). Similarity between two
models is the Jaccard overlap of their attractor sets, a [0,1] value that plugs
straight into cluster_from_cosine as a similarity matrix.

Works for any task: the caller supplies per-model mass dicts {label: fraction}
(integer values for random_number; support_labels for the generic tasks).
"""
from __future__ import annotations

from typing import Any, Hashable


def attractor_set(mass: dict[Hashable, float], min_frac: float = 0.05,
                  max_k: int = 8) -> list[tuple[Hashable, float]]:
    """Return the model's attractors as [(label, frac), ...] sorted by frac desc.

    An attractor is a label carrying frac ≥ min_frac. The set is capped to the
    top `max_k` by mass, and always contains at least the single top label (so a
    fully-diffuse model still has a non-empty, comparable signature)."""
    ranked = sorted(mass.items(), key=lambda kv: (-kv[1], str(kv[0])))
    picked = [(l, f) for l, f in ranked if f >= min_frac][:max_k]
    if not picked and ranked:
        picked = [ranked[0]]
    return picked


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def attractor_matrix(names: list[str], masses: dict[str, dict[Hashable, float]],
                     min_frac: float = 0.05, max_k: int = 8
                     ) -> tuple[list[list[float]], dict[str, list]]:
    """Build the n×n attractor-Jaccard similarity matrix.

    Returns (matrix, attractors) where attractors[name] = [[label, round(frac,4)]]
    — the per-model attractor list, kept for tooltips / display in the UI.
    """
    sets: dict[str, set] = {}
    attractors: dict[str, list] = {}
    for name in names:
        picked = attractor_set(masses.get(name, {}), min_frac, max_k)
        sets[name] = {l for l, _ in picked}
        attractors[name] = [[l, round(float(f), 4)] for l, f in picked]

    n = len(names)
    mat = [[1.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = jaccard(sets[names[i]], sets[names[j]])
            mat[i][j] = mat[j][i] = s
    return mat, attractors
