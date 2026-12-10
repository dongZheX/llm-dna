#!/usr/bin/env python3
"""Evaluate SVG model fingerprints on a Pokémon SVG Bench snapshot."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from ai_fingerprint.analysis.svg_features import vectorize_svg


FAMILY_PREFIXES = (
    "Arrow", "Claude", "Composer", "DeepSeek", "Doubao", "Gemini", "GLM",
    "GPT", "Grok", "Hy", "Inkling", "Kimi", "Laguna", "MiMo", "Qwen", "Step",
)


def family_for(model: str) -> str:
    for prefix in FAMILY_PREFIXES:
        if model.startswith(prefix):
            return prefix
    return model.split()[0]


def pokemon_grouped_cv(x, models: np.ndarray, pokemon: np.ndarray) -> dict:
    predictions = np.empty(len(models), dtype=object)
    folds = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(x, models, pokemon), 1):
        classifier = LinearSVC(C=1.0, class_weight="balanced", dual="auto")
        classifier.fit(x[train], models[train])
        predicted = classifier.predict(x[test])
        predictions[test] = predicted
        folds.append({
            "fold": fold,
            "test_pokemon": sorted(set(pokemon[test].tolist())),
            "accuracy": float(accuracy_score(models[test], predicted)),
            "macro_f1": float(f1_score(models[test], predicted, average="macro", zero_division=0)),
        })
    return {
        "accuracy": float(accuracy_score(models, predictions)),
        "macro_f1": float(f1_score(models, predictions, average="macro", zero_division=0)),
        "folds": folds,
    }


def centroid_evaluation(x, models: np.ndarray, families: np.ndarray) -> dict:
    names = sorted(set(models.tolist()))
    model_family = {}
    centroids = []
    for name in names:
        indices = np.flatnonzero(models == name)
        centroid = np.asarray(x[indices].mean(axis=0)).ravel()
        centroid /= np.linalg.norm(centroid) or 1.0
        centroids.append(centroid)
        model_family[name] = str(families[indices[0]])
    matrix = np.vstack(centroids)
    similarities = matrix @ matrix.T
    family_counts = collections.Counter(model_family.values())

    eligible = [name for name in names if family_counts[model_family[name]] >= 2]
    family_predictions = []
    model_rows = []
    for i, name in enumerate(names):
        ranking = np.argsort(-similarities[i])
        neighbors = [
            {
                "model": names[j],
                "family": model_family[names[j]],
                "cosine": float(similarities[i, j]),
            }
            for j in ranking if j != i
        ][:10]
        result = {"model": name, "family": model_family[name], "neighbors": neighbors}
        if name in eligible:
            scores = {}
            for family in sorted(set(model_family.values())):
                members = [j for j, other in enumerate(names) if model_family[other] == family and other != name]
                if members:
                    family_centroid = matrix[members].mean(axis=0)
                    family_centroid /= np.linalg.norm(family_centroid) or 1.0
                    scores[family] = float(matrix[i] @ family_centroid)
            predicted_family = max(scores, key=scores.get)
            correct = predicted_family == model_family[name]
            result.update({
                "held_model_out_family_prediction": predicted_family,
                "held_model_out_family_correct": correct,
                "family_scores": dict(sorted(scores.items(), key=lambda item: -item[1])[:5]),
            })
            family_predictions.append(correct)
        model_rows.append(result)

    pair_labels, pair_scores = [], []
    within, cross = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            same_family = model_family[names[i]] == model_family[names[j]]
            score = float(similarities[i, j])
            pair_labels.append(int(same_family))
            pair_scores.append(score)
            (within if same_family else cross).append(score)
    return {
        "model_count": len(names),
        "eligible_held_model_out_count": len(eligible),
        "held_model_out_family_accuracy": float(np.mean(family_predictions)),
        "same_family_pair_auc": float(roc_auc_score(pair_labels, pair_scores)),
        "within_family_similarity": {
            "count": len(within), "mean": float(np.mean(within)), "median": float(np.median(within)),
        },
        "cross_family_similarity": {
            "count": len(cross), "mean": float(np.mean(cross)), "median": float(np.median(cross)),
        },
        "models": model_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path, help="Directory containing benchmark.jsonl and svgs/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-family", action="append", default=[])
    args = parser.parse_args()

    metadata = [json.loads(line) for line in (args.dataset_dir / "benchmark.jsonl").open() if line.strip()]
    excluded = set(args.exclude_family)
    if excluded:
        metadata = [row for row in metadata if family_for(row["model_display_name"]) not in excluded]
    sources = [
        (args.dataset_dir / row["svg_file_name"]).read_text(encoding="utf-8", errors="replace")
        for row in metadata
    ]
    models = np.array([row["model_display_name"] for row in metadata], dtype=object)
    families = np.array([family_for(name) for name in models], dtype=object)
    pokemon = np.array([row["pokemon_case_id"] for row in metadata], dtype=object)
    summary_path = args.dataset_dir / "summary.json"
    snapshot = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    constrained = [row for row in metadata if "Output only the SVG tag code" in (row.get("prompt") or "")]

    result = {
        "dataset": {
            "source": "https://huggingface.co/datasets/haxfenx/pokemon-llm-svg-bench-results",
            "snapshot_generated_at": snapshot.get("generated_at"),
            "dataset_versions": sorted({str(row.get("dataset_version")) for row in metadata}),
            "score_versions": sorted({str(row.get("score_version")) for row in metadata}),
            "rows": len(metadata),
            "models": len(set(models)),
            "families": len(set(families)),
            "pokemon_cases": len(set(pokemon)),
            "excluded_families": sorted(excluded),
            "extra_output_constraint_rows": len(constrained),
            "extra_output_constraint_models": sorted({row["model_display_name"] for row in constrained}),
        },
        "protocol": {
            "views": ["raw", "sanitized", "strict"],
            "features": ["svg_structure", "source_char_tfidf_3_5gram"],
            "feature_weighting": "independent_l2_then_equal_concatenation",
            "vectorizer_fit_scope": "full_corpus_transductive",
            "model_cv": "5_fold_pokemon_grouped_linear_svc",
            "family_evaluation": "held_model_out_family_centroid_and_pair_auc",
            "family_labels": "model_display_name_prefix_weak_labels",
        },
        "variants": {},
    }
    for variant in ("raw", "sanitized", "strict"):
        vectors, labels = vectorize_svg(sources, variant=variant)
        result["variants"][variant] = {
            "feature_dimensions": len(labels),
            "model_cv": pokemon_grouped_cv(vectors, models, pokemon),
            "family_centroid": centroid_evaluation(vectors, models, families),
        }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
