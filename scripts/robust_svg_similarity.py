#!/usr/bin/env python3
"""Robust SVG fingerprint diagnostics for Pokémon SVG Bench snapshots.

The original dashboard reports absolute centroid cosine. This script keeps that
view, but adds background-adjusted diagnostics so high common SVG syntax does
not get mistaken for strong pair evidence:

* centered cosine: subtract global model centroid before cosine;
* pair percentile: rank each pair against all off-diagonal pairs in the view;
* three-view agreement: raw / sanitized / strict neighbor rank consistency;
* case bootstrap: resample Pokémon cases and recompute strict cosine CIs.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from ai_fingerprint.analysis.svg_features import vectorize_svg
from scripts.evaluate_svg_benchmark import family_for


VIEWS = ("raw", "sanitized", "strict")


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _model_centroids(vectors, models: np.ndarray, names: list[str]) -> np.ndarray:
    rows = []
    for name in names:
        idx = np.flatnonzero(models == name)
        centroid = np.asarray(vectors[idx].mean(axis=0)).ravel()
        centroid /= np.linalg.norm(centroid) or 1.0
        rows.append(centroid)
    return np.vstack(rows)


def _pair_percentile(scores: np.ndarray) -> np.ndarray:
    n = scores.shape[0]
    off = np.array([scores[i, j] for i in range(n) for j in range(i + 1, n)])
    return np.searchsorted(np.sort(off), scores, side="right") / max(len(off), 1)


def _rank_matrix(scores: np.ndarray) -> np.ndarray:
    n = scores.shape[0]
    ranks = np.zeros((n, n), dtype=int)
    for i in range(n):
        order = [j for j in np.argsort(-scores[i]) if j != i]
        for rank, j in enumerate(order, 1):
            ranks[i, j] = rank
    return ranks


def _bootstrap_pair_ci(
    rows: list[dict[str, Any]],
    left: str,
    right: str,
    variant: str,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    cases = sorted({
        str(row["pokemon_case_id"]) for row in rows
        if row["model"] in {left, right} and row.get("pokemon_case_id")
    })
    if not cases:
        return {"n_boot": 0, "cases": 0, "mean": None, "ci95": [None, None]}
    values = []
    for _ in range(n_boot):
        sampled = rng.choice(cases, size=len(cases), replace=True)
        sample_rows = []
        for case in sampled:
            sample_rows.extend(
                row for row in rows
                if row["model"] in {left, right} and row["pokemon_case_id"] == case
            )
        sources = [row["source"] for row in sample_rows]
        labels = np.array([row["model"] for row in sample_rows], dtype=object)
        x, _ = vectorize_svg(sources, variant=variant)
        centroids = _model_centroids(x, labels, [left, right])
        values.append(float(centroids[0] @ centroids[1]))
    arr = np.array(values, dtype=float)
    return {
        "n_boot": int(n_boot),
        "cases": len(cases),
        "mean": float(np.mean(arr)),
        "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
    }


def _summarize_distribution(scores: np.ndarray, families: dict[str, str], names: list[str]) -> dict[str, Any]:
    all_pairs, same, cross = [], [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = float(scores[i, j])
            all_pairs.append(value)
            if families[names[i]] == families[names[j]]:
                same.append(value)
            else:
                cross.append(value)

    def stats(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None, "min": None, "max": None}
        arr = np.array(values, dtype=float)
        return {
            "count": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p10": float(np.quantile(arr, 0.10)),
            "p90": float(np.quantile(arr, 0.90)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {"all": stats(all_pairs), "same_family": stats(same), "cross_family": stats(cross)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exclude-family", action="append", default=[])
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--bootstrap-pairs", type=int, default=20)
    ap.add_argument("--bootstrap-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    metadata = [json.loads(line) for line in (args.dataset_dir / "benchmark.jsonl").open() if line.strip()]
    excluded = set(args.exclude_family)
    if excluded:
        metadata = [row for row in metadata if family_for(row["model_display_name"]) not in excluded]
    rows = []
    for row in metadata:
        rows.append({
            "model": row["model_display_name"],
            "family": family_for(row["model_display_name"]),
            "pokemon_case_id": row["pokemon_case_id"],
            "source": (args.dataset_dir / row["svg_file_name"]).read_text(encoding="utf-8", errors="replace"),
        })

    names = sorted({row["model"] for row in rows})
    families = {name: family_for(name) for name in names}
    models = np.array([row["model"] for row in rows], dtype=object)
    sources = [row["source"] for row in rows]

    view_result: dict[str, Any] = {}
    pair_views: dict[tuple[str, str], dict[str, Any]] = collections.defaultdict(dict)
    for view in VIEWS:
        vectors, feature_labels = vectorize_svg(sources, variant=view)
        centroids = _model_centroids(vectors, models, names)
        raw_cos = centroids @ centroids.T
        centered = _normalize_rows(centroids - centroids.mean(axis=0, keepdims=True))
        centered_cos = centered @ centered.T
        pct = _pair_percentile(raw_cos)
        ranks = _rank_matrix(raw_cos)

        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                item = {
                    "models": [names[i], names[j]],
                    "families": [families[names[i]], families[names[j]]],
                    "same_family": families[names[i]] == families[names[j]],
                    "cosine": float(raw_cos[i, j]),
                    "centered_cosine": float(centered_cos[i, j]),
                    "pair_percentile": float(pct[i, j]),
                    "mutual_rank": int(max(ranks[i, j], ranks[j, i])),
                    "ranks": [int(ranks[i, j]), int(ranks[j, i])],
                }
                pairs.append(item)
                pair_views[(names[i], names[j])][view] = item
        pairs.sort(key=lambda x: (-x["pair_percentile"], x["mutual_rank"], -x["centered_cosine"]))
        view_result[view] = {
            "feature_dimensions": len(feature_labels),
            "absolute_cosine_distribution": _summarize_distribution(raw_cos, families, names),
            "centered_cosine_distribution": _summarize_distribution(centered_cos, families, names),
            "top_pairs": pairs[: args.top_k],
        }

    agreement = []
    for (left, right), per_view in pair_views.items():
        if set(per_view) != set(VIEWS):
            continue
        ranks = [per_view[v]["mutual_rank"] for v in VIEWS]
        percentiles = [per_view[v]["pair_percentile"] for v in VIEWS]
        centered = [per_view[v]["centered_cosine"] for v in VIEWS]
        agreement.append({
            "models": [left, right],
            "families": [families[left], families[right]],
            "same_family": families[left] == families[right],
            "max_mutual_rank": int(max(ranks)),
            "mean_percentile": float(np.mean(percentiles)),
            "min_percentile": float(np.min(percentiles)),
            "mean_centered_cosine": float(np.mean(centered)),
            "views": {view: per_view[view] for view in VIEWS},
        })
    agreement.sort(key=lambda x: (x["max_mutual_rank"], -x["min_percentile"], -x["mean_centered_cosine"]))

    rng = np.random.default_rng(args.seed)
    boot_targets = agreement[: args.bootstrap_pairs]
    bootstrap = []
    for item in boot_targets:
        left, right = item["models"]
        bootstrap.append({
            "models": [left, right],
            "strict": _bootstrap_pair_ci(rows, left, right, "strict", rng, args.bootstrap_samples),
        })

    out = {
        "dataset": {
            "rows": len(rows),
            "models": len(names),
            "pokemon_cases": len({row["pokemon_case_id"] for row in rows}),
            "excluded_families": sorted(excluded),
        },
        "notes": [
            "Absolute SVG centroid cosine has a high common-background baseline.",
            "Use centered_cosine, pair_percentile, mutual_rank, and three_view_agreement for stronger evidence.",
            "Bootstrap CIs resample Pokémon cases and recompute strict vectors.",
        ],
        "views": view_result,
        "three_view_agreement_top": agreement[: args.top_k],
        "bootstrap": bootstrap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(names)} models)")


if __name__ == "__main__":
    main()
