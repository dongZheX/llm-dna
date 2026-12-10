"""Hierarchical clustering of model fingerprints (distance = 1 - cosine).

Reveals model "families": tight clusters of models whose random-number
distributions are near-identical. Used by both the analyze step and the web UI.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix


def cluster_from_cosine(labels: list[str], cosine: list[list[float]],
                        family_threshold: float = 0.90,
                        method: str = "average") -> dict[str, Any]:
    """Cluster models from a cosine-similarity matrix.

    family_threshold: cosine ≥ this ⇒ merged into the same family (distance cut
    at 1 - threshold). Returns leaf order, linkage, flat families and dendrogram
    line segments (for SVG rendering).
    """
    n = len(labels)
    if n == 0:
        return {"order": [], "linkage": [], "families": [], "family_of": {},
                "dendro": None, "threshold": family_threshold}
    if n == 1:
        return {"order": labels[:], "linkage": [], "families": [[labels[0]]],
                "family_of": {labels[0]: 0}, "dendro": None,
                "threshold": family_threshold}

    cos = np.array(cosine, dtype=float)
    dist = 1.0 - cos
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)
    dist = 0.5 * (dist + dist.T)                       # enforce symmetry
    condensed = squareform(dist, checks=False)

    Z = linkage(condensed, method=method)
    order = [labels[i] for i in leaves_list(Z)]

    cut = 1.0 - family_threshold
    flat = fcluster(Z, t=cut, criterion="distance")
    groups: dict[int, list[str]] = {}
    for lbl, cid in zip(labels, flat):
        groups.setdefault(int(cid), []).append(lbl)
    families = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    family_of = {lbl: i for i, fam in enumerate(families) for lbl in fam}

    dnd = dendrogram(Z, labels=labels, no_plot=True, color_threshold=cut)
    dendro = {
        "icoord": dnd["icoord"],
        "dcoord": dnd["dcoord"],
        "ivl": dnd["ivl"],
        "color_list": dnd["color_list"],
    }

    return {
        "order": order,
        "linkage": Z.tolist(),
        "families": families,
        "family_of": family_of,
        "dendro": dendro,
        "threshold": family_threshold,
    }


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment for a 1-D array of p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    # enforce monotonicity from the largest p downwards
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m, dtype=float)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    return adj


def cluster_from_pvalues(labels: list[str], pvals: list[list[float]],
                         jsd: list[list[float]] | None = None,
                         alpha: float = 0.05,
                         correction: str = "fdr",
                         method: str = "average") -> dict[str, Any]:
    """Cluster models by a *statistical* same-distribution test.

    pvals[i][j]: p-value of a two-sample homogeneity test (small p ⇒ the two
    models' output distributions differ). Two models are joined when we *fail
    to reject* H0(same distribution) after multiple-comparison correction, i.e.
    adjusted p ≥ alpha ("statistically indistinguishable"). Families are the
    connected components of that graph.

    jsd: optional Jensen-Shannon *divergence* matrix used only for the visual
    leaf order / dendrogram (distance = sqrt(JS) is a proper metric). If None,
    (1 - reject) is used as a fallback distance.

    NB: connected components are transitive — A~B, B~C ⇒ A,B,C share a family
    even if A≁C directly. This is the standard single-linkage-on-significance
    behavior; tighten `alpha` if chaining over-merges.
    """
    n = len(labels)
    base = {"threshold": alpha, "method": f"{correction}@alpha={alpha}",
            "criterion": "homogeneity_test"}
    if n == 0:
        return {"order": [], "linkage": [], "families": [], "family_of": {},
                "dendro": None, **base}
    if n == 1:
        return {"order": labels[:], "linkage": [], "families": [[labels[0]]],
                "family_of": {labels[0]: 0}, "dendro": None, **base}

    P = np.array(pvals, dtype=float)
    P = 0.5 * (P + P.T)                       # enforce symmetry

    iu = np.triu_indices(n, k=1)
    raw = P[iu]
    if correction == "bonferroni":
        adj = np.clip(raw * len(raw), 0.0, 1.0)
    elif correction == "none":
        adj = raw
    else:
        adj = _bh_adjust(raw)

    # adjacency: edge when we cannot distinguish the two distributions
    A = np.zeros((n, n), dtype=int)
    same = adj >= alpha
    A[iu[0][same], iu[1][same]] = 1
    A[iu[1][same], iu[0][same]] = 1

    n_comp, comp = connected_components(csr_matrix(A), directed=False)
    groups: dict[int, list[str]] = {}
    for lbl, cid in zip(labels, comp):
        groups.setdefault(int(cid), []).append(lbl)
    families = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    family_of = {lbl: i for i, fam in enumerate(families) for lbl in fam}

    # visual layout from a proper distribution metric (JS distance)
    if jsd is not None:
        D = np.array(jsd, dtype=float)
        D = np.clip(0.5 * (D + D.T), 0.0, None)
        np.fill_diagonal(D, 0.0)
        D = np.sqrt(D)                        # JS distance = sqrt(JS divergence)
    else:
        D = 1.0 - P
        np.fill_diagonal(D, 0.0)
        D = np.clip(0.5 * (D + D.T), 0.0, None)

    Z = linkage(squareform(D, checks=False), method=method)
    order = [labels[i] for i in leaves_list(Z)]
    dnd = dendrogram(Z, labels=labels, no_plot=True)

    return {
        "order": order,
        "linkage": Z.tolist(),
        "families": families,
        "family_of": family_of,
        "dendro": {"icoord": dnd["icoord"], "dcoord": dnd["dcoord"],
                   "ivl": dnd["ivl"], "color_list": dnd["color_list"]},
        "adjusted_p": P.tolist(),
        **base,
    }


def reorder_matrix(matrix: list[list[float]], labels: list[str],
                   order: list[str]) -> tuple[list[list[float]], list[int]]:
    """Reorder a square matrix's rows/cols to `order`. Returns (matrix, index_perm)."""
    idx = [labels.index(l) for l in order]
    m = np.array(matrix, dtype=float)
    m = m[np.ix_(idx, idx)]
    return m.tolist(), idx
