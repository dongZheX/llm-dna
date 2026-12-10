#!/usr/bin/env python3
"""Tokenizer-probe report: which models share a tokenizer, from usage.prompt_tokens alone.

Writes docs/results/probe_tokenizer_20261021/{similarity.json,README.md}.
Run from the repo root:  python scripts/probe_tokenizer_report.py [--data-dir data]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

from ai_fingerprint.analysis.tokenizer_features import MIN_STRINGS, per_copy_counts, prompt_tokens
from ai_fingerprint.storage.jsonl_store import JsonlStore

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "probe_tokenizer_20261021"
TASK = "tokenizer_probe"
TOL = 0.15          # per-copy counts are multiples of 1/7; allow a 1-token wobble
CLUSTER_AT = 0.90   # identical-count fraction for the same-tokenizer link

VENDORS = [("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"), ("gemini", "google"),
           ("deepseek", "deepseek"), ("glm", "zhipu"), ("qwen", "qwen"), ("kimi", "moonshot"),
           ("doubao", "bytedance"), ("minimax", "minimax"), ("grok", "xai")]


def vendor(name: str) -> str:
    low = name.lower()
    return next((v for p, v in VENDORS if low.startswith(p)), "other")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    a = ap.parse_args()
    store = JsonlStore(a.data_dir)

    counts, diag, skipped = {}, {}, {}
    for m in store.list_models(TASK):
        c = per_copy_counts(store, TASK, m)
        n1 = {}
        for r in store.iter_records(TASK, m):
            pt = prompt_tokens(r)
            if r.get("error") is None and pt is not None and int(r["mult"]) == 1:
                n1[r["sid"]] = pt
        if len(c) < MIN_STRINGS:
            skipped[m] = len(c)
            continue
        counts[m] = c
        v = np.array(list(c.values()))
        diag[m] = {"strings": len(c), "mean_per_copy": round(float(v.mean()), 2),
                   "std_per_copy": round(float(v.std()), 2),
                   "x1_overhead_median": float(np.median(list(n1.values()))) if n1 else None,
                   "constant_usage": bool(v.std() < 1e-9)}

    names = sorted(counts)
    sids = sorted(set().union(*[set(c) for c in counts.values()]))
    mat = np.array([[counts[m].get(s, np.nan) for s in sids] for m in names], dtype=float)
    n = len(names)

    ident = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            ok = ~np.isnan(mat[i]) & ~np.isnan(mat[j])
            if ok.sum() >= 10:
                ident[i, j] = float((np.abs(mat[i][ok] - mat[j][ok]) <= TOL).mean())

    centered = np.nan_to_num(mat - np.nanmean(mat, axis=0), nan=0.0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    cos = (centered / np.maximum(norms, 1e-12)) @ (centered / np.maximum(norms, 1e-12)).T

    d = 1.0 - np.nan_to_num(ident, nan=0.0)
    np.fill_diagonal(d, 0.0)
    order = leaves_list(linkage(squareform(0.5 * (d + d.T), checks=False), "average")) if n > 2 else list(range(n))

    adj = np.nan_to_num(ident, nan=0.0) >= CLUSTER_AT
    ncomp, lab = connected_components(adj, directed=False)
    clusters = sorted(([names[i] for i in range(n) if lab[i] == k] for k in range(ncomp)),
                      key=lambda g: (-len(g), g[0]))

    # positive control: same-vendor pairs
    vend = [vendor(m) for m in names]
    same_vendor_apart = []
    for i in range(n):
        for j in range(i + 1, n):
            if vend[i] == vend[j] and lab[i] != lab[j]:
                same_vendor_apart.append((names[i], names[j], round(float(ident[i, j]), 3)))
    cross_vendor_together = [g for g in clusters if len({vendor(m) for m in g}) > 1]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "similarity.json").write_text(json.dumps({
        "task": TASK, "strings": sids, "models": names, "order": [names[i] for i in order],
        "identical_fraction": [[None if np.isnan(x) else round(float(x), 4) for x in row] for row in ident],
        "centered_cosine": cos.round(4).tolist(), "clusters": clusters, "diagnostics": diag,
        "skipped_low_coverage": skipped, "tolerance": TOL, "cluster_threshold": CLUSTER_AT,
    }, ensure_ascii=False, indent=1))

    L = ["# tokenizer_probe (20261021)", "",
         f"{n} models, {len(sids)} strings; per-copy token count = (n8 - n1) / 7 from `usage.prompt_tokens`.",
         f"Two models are linked when >= {CLUSTER_AT:.0%} of shared strings have per-copy counts within {TOL}.", "",
         "## Tokenizer clusters", ""]
    for g in clusters:
        L.append(f"- ({len(g)}) " + ", ".join(g))
    L += ["", "## Same-vendor pairs NOT in the same cluster (positive-control misses)", ""]
    L += [f"- {a} / {b}: identical fraction {f}" for a, b, f in same_vendor_apart] or ["- none"]
    L += ["", "## Clusters spanning more than one vendor", ""]
    L += [f"- " + ", ".join(f"{m} [{vendor(m)}]" for m in g) for g in cross_vendor_together] or ["- none"]
    L += ["", "## Per-model diagnostics", "", "| model | strings | mean tokens/copy | x1 overhead (median) | constant usage |", "|---|---:|---:|---:|---|"]
    for m in names:
        x = diag[m]
        L.append(f"| {m} | {x['strings']} | {x['mean_per_copy']} | {x['x1_overhead_median']} | {x['constant_usage']} |")
    if skipped:
        L += ["", "Skipped (too few complete strings): " + ", ".join(f"{m} ({k})" for m, k in skipped.items())]
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print(f"{n} models, {len(clusters)} clusters, {len(same_vendor_apart)} same-vendor misses -> {OUT}")


if __name__ == "__main__":
    main()
