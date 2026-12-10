"""Rendered-artifact similarity for the SVG task: render every valid SVG, embed the PNGs, compare models.

Per-Pokemon centering (remove the cross-model mean of each Pokemon), then model centroid and cosine, for
visual methods (hand / dino / clip). Compared against the code-level SVG fingerprint (strict view) on:
vendor positive control, replicate noise floor (same model collected twice: public snapshot vs our API run),
and rank agreement on cross-vendor pairs.

  python scripts/probe_svg_render.py [--methods hand dino clip] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ai_fingerprint.analysis.visual_features import image_embeddings
from ai_fingerprint.render import render_many
from ai_fingerprint.storage.jsonl_store import JsonlStore

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "docs" / "results" / "probe_svg_render_20261021"
VENDORS = ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi", "doubao", "minimax", "grok",
           "composer", "mimo", "step", "hy", "arrow", "inkling", "laguna")
# the same underlying model collected twice (public snapshot name -> our API run name)
REPLICATES = [("Gemini_3_Flash", "gemini-3-flash-preview"), ("Gemini_3.1_Flash-Lite", "gemini-3.1-flash-lite"),
              ("Gemini_3.1_Pro", "gemini-3.1-pro-preview"), ("Gemini_3.5_Flash", "gemini-3.5-flash"),
              ("Gemini_3.6_Flash", "gemini-3.6-flash"), ("GPT_6_Astra", "gpt-6-astra")]


def vendor(name: str) -> str:
    n = name.lower()
    if n.startswith(("o3", "o4")):
        return "gpt"
    for v in VENDORS:
        if n.startswith(v):
            return v
    return re.split(r"[-_ .0-9]", n)[0]


def load_rows(min_valid=20):
    store = JsonlStore(DATA)
    rows = {}
    for m in store.list_models("svg_style"):
        last = {}
        for r in store.iter_records("svg_style", m):
            svg = (r.get("parsed") or {}).get("svg")
            if r.get("valid") and svg:
                last[r.get("job_key")] = (r.get("pokemon_case_id") or str(r.get("job_key")).split("#")[0], svg)
        if len(last) >= min_valid:
            rows[m] = last
    return rows


def metrics(names, S):
    fam = np.array([vendor(n) for n in names])
    iu = np.triu_indices(len(names), 1)
    same = fam[iu[0]] == fam[iu[1]]
    v = S[iu]
    S2 = S.copy(); np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(1)
    peer = np.array([(fam == f).sum() > 1 for f in fam])
    return dict(nn_same_vendor=round(float(np.mean(fam[nn][peer] == fam[peer])), 3),
                pair_auc=round(float(roc_auc_score(same, v)), 3), within=round(float(v[same].mean()), 3),
                between=round(float(v[~same].mean()), 3))


def centroid_matrix(E, P, M, names, split=None):
    """per-prompt centering then model centroids; split in {None, 0, 1} selects half of each model's samples."""
    Ec = E.copy()
    for p in set(P):
        m = P == p
        mu = np.stack([E[m & (M == n)].mean(0) for n in names if (m & (M == n)).any()]).mean(0)
        Ec[m] -= mu
    C = np.stack([Ec[M == n].mean(0) for n in names])
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["hand", "dino", "clip"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    names = sorted(rows)
    print(len(names), "models")
    paths, P, M = [], [], []
    for n in names:
        items = [(k.replace("#", "_"), rows[n][k][1]) for k in sorted(rows[n])]
        res = render_many(items, kind="svg", out_dir=DATA / "svg_style" / "_render" / n, workers=16)
        bad = [k for k, s in res.items() if s != "ok"]
        for k in sorted(rows[n]):
            key = k.replace("#", "_")
            if key not in bad:
                paths.append(str(DATA / "svg_style" / "_render" / n / f"{key}.png")); P.append(rows[n][k][0]); M.append(n)
        if bad:
            print(f"  {n}: {len(bad)} render failures")
    P, M = np.array(P), np.array(M)

    # code-level matrix from the existing analyzer (strict SVG view, per-Pokemon centred)
    from ai_fingerprint.analysis.summary import build_summary
    s = build_summary(JsonlStore(DATA), "svg_style", 1, 355, family_threshold=0.7)
    lab = s["similarity"]["labels"]; Ccode = np.array(s["similarity"]["cosine"])
    idx = [lab.index(n) for n in names]
    S_code = Ccode[np.ix_(idx, idx)]

    result = dict(models=names, vendors=[vendor(n) for n in names], code=np.round(S_code, 4).tolist(), views={}, metrics={})
    result["metrics"]["code"] = metrics(names, S_code)
    iu = np.triu_indices(len(names), 1)
    cross = np.array([vendor(names[i]) != vendor(names[j]) for i, j in zip(*iu)])
    for method in a.methods:
        E = image_embeddings(paths, method=method, device=a.device)
        C = centroid_matrix(E, P, M, names)
        S = C @ C.T
        result["views"][method] = np.round(S, 4).tolist()
        mt = metrics(names, S)
        # replicate noise floor
        rep = [float(S[names.index(x), names.index(y)]) for x, y in REPLICATES if x in names and y in names]
        mt["replicate_pairs_mean"] = round(float(np.mean(rep)), 3) if rep else None
        mt["replicate_pairs_min"] = round(float(np.min(rep)), 3) if rep else None
        rho = spearmanr(S[iu][cross], S_code[iu][cross]).correlation
        mt["spearman_vs_code_crossvendor"] = round(float(rho), 3)
        result["metrics"][method] = mt
        print(method, mt, flush=True)

    result["replicates_code"] = {f"{x}~{y}": round(float(S_code[names.index(x), names.index(y)]), 3)
                                 for x, y in REPLICATES if x in names and y in names}
    # cross-vendor pairs: visual (dino) high vs code high
    def top_cross(S, k=15):
        pairs = sorted(((S[i, j], names[i], names[j]) for i, j in zip(*iu) if vendor(names[i]) != vendor(names[j])), reverse=True)
        return [(round(float(v), 3), x, y) for v, x, y in pairs[:k]]
    for method in ["code"] + a.methods:
        S = S_code if method == "code" else np.array(result["views"][method])
        result.setdefault("top_cross", {})[method] = top_cross(S)
    (OUT / "similarity.json").write_text(json.dumps(result, ensure_ascii=False))

    lines = ["# SVG rendered-artifact similarity (20261021)", "",
             f"{len(names)} models, {len(paths)} rendered SVGs (512x512, white background). Per-Pokemon centring, centroid cosine.", "",
             "| view | 1-NN same-vendor | pair AUC | within | between | replicate-pair cos (mean/min) | Spearman vs code (cross-vendor) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, m in result["metrics"].items():
        lines.append(f"| {k} | {m['nn_same_vendor']} | {m['pair_auc']} | {m['within']} | {m['between']} | "
                     f"{m.get('replicate_pairs_mean', '')}/{m.get('replicate_pairs_min', '')} | {m.get('spearman_vs_code_crossvendor', '')} |")
    lines += ["", f"code-level replicate pairs: {result['replicates_code']}", ""]
    for method, pairs in result["top_cross"].items():
        lines += [f"## Closest cross-vendor pairs ({method})", ""] + [f"- {v}: {x} ~ {y}" for v, x, y in pairs] + [""]
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
