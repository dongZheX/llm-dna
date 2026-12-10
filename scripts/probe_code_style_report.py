"""Report for code_style_probe: similarity matrix, neighbours, controls, split-half reliability.

python scripts/probe_code_style_report.py [--min-valid 12] [--out docs/results/probe_code_style_20261021]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai_fingerprint.analysis.code_style_features import model_matrix, sample_features
from ai_fingerprint.storage.jsonl_store import JsonlStore

ROOT = Path(__file__).resolve().parent.parent
TASK = "code_style_probe"
FAMILY_RULES = [("claude", "anthropic"), ("gpt", "openai"), ("o3", "openai"), ("gemini", "google"),
                ("deepseek", "deepseek"), ("glm", "zhipu"), ("qwen", "alibaba"), ("kimi", "moonshot"),
                ("doubao", "bytedance"), ("minimax", "minimax"), ("grok", "xai")]


def family(name: str) -> str:
    for p, f in FAMILY_RULES:
        if name.startswith(p):
            return f
    return name


def cosine(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    m = m / np.maximum(n, 1e-12)
    return m @ m.T


def load_samples(store: JsonlStore):
    out: dict[str, list[tuple[int, dict[str, float]]]] = {}
    for name in store.list_models(TASK):
        rows = []
        for r in store.iter_records(TASK, name):
            p = r.get("parsed") or {}
            if r.get("valid") and p.get("text"):
                rows.append((int(r.get("sample") or 0), sample_features(str(r.get("lang") or ""), p)))
        if rows:
            out[name] = rows
    return out


def f_ratios(samples, models, feats):
    """One-way ANOVA F per feature over samples (between-model vs within-model variance)."""
    res = []
    for k in feats:
        groups = [[row[k] for _, row in samples[m] if k in row] for m in models]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            res.append(0.0)
            continue
        allv = [v for g in groups for v in g]
        gm = statistics.fmean(allv)
        ssb = sum(len(g) * (statistics.fmean(g) - gm) ** 2 for g in groups)
        ssw = sum(sum((v - statistics.fmean(g)) ** 2 for v in g) for g in groups)
        dfb, dfw = len(groups) - 1, len(allv) - len(groups)
        res.append((ssb / dfb) / (ssw / dfw) if ssw > 1e-12 and dfw > 0 else 0.0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-valid", type=int, default=12)
    ap.add_argument("--out", default="docs/results/probe_code_style_20261021")
    a = ap.parse_args()
    store = JsonlStore(ROOT / "data")
    samples = load_samples(store)
    flat = {m: [f for _, f in rows] for m, rows in samples.items()}
    models, feats, raw, z = model_matrix(flat, min_valid=a.min_valid)
    S = cosine(z)
    n = len(models)
    fams = [family(m) for m in models]

    # neighbours
    neigh = {}
    for i, m in enumerate(models):
        order = [j for j in np.argsort(-S[i]) if j != i][:3]
        neigh[m] = [{"model": models[j], "cos": round(float(S[i, j]), 3), "family": fams[j]} for j in order]

    # cross-family closest pairs
    pairs = [(S[i, j], models[i], models[j]) for i in range(n) for j in range(i + 1, n) if fams[i] != fams[j]]
    pairs.sort(reverse=True)

    # positive control
    iu = np.triu_indices(n, 1)
    same = np.array([fams[i] == fams[j] for i, j in zip(*iu)])
    v = S[iu]
    fam_count = {f: fams.count(f) for f in set(fams)}
    elig = [i for i in range(n) if fam_count[fams[i]] >= 2]
    hit = 0
    for i in elig:
        j = max((j for j in range(n) if j != i), key=lambda j: S[i, j])
        hit += fams[j] == fams[i]
    ctrl = {
        "within_family_mean_cos": round(float(v[same].mean()), 3) if same.any() else None,
        "between_family_mean_cos": round(float(v[~same].mean()), 3),
        "n_within_pairs": int(same.sum()),
        "nn_same_family_rate": round(hit / len(elig), 3) if elig else None,
        "n_models_in_multi_member_families": len(elig),
        "chance_nn_rate_approx": round(float(np.mean([(fam_count[fams[i]] - 1) / (n - 1) for i in elig])), 3) if elig else None,
    }

    # split-half reliability: sample==0 vs the rest, z-scored jointly over the 2M half-profiles
    half = {}
    for m in models:
        half[m + "|A"] = [f for s, f in samples[m] if s == 0]
        half[m + "|B"] = [f for s, f in samples[m] if s != 0]
    hm, hf, _, hz = model_matrix(half, min_valid=4)
    sh = None
    if hm:
        HS = cosine(hz)
        idx = {m: i for i, m in enumerate(hm)}
        ok, own, other = 0, [], []
        cnt = 0
        for m in models:
            ia, ib = idx.get(m + "|A"), idx.get(m + "|B")
            if ia is None or ib is None:
                continue
            cnt += 1
            cands = [(HS[ia, idx[o + "|B"]], o) for o in models if o + "|B" in idx]
            best = max(cands)[1]
            ok += best == m
            own.append(HS[ia, ib])
            other.append(statistics.fmean(HS[ia, idx[o + "|B"]] for o in models if o != m and o + "|B" in idx))
        sh = {"n_models": cnt, "self_match_rate": round(ok / cnt, 3) if cnt else None,
              "mean_cos_same_model_halves": round(statistics.fmean(own), 3),
              "mean_cos_other_models": round(statistics.fmean(other), 3)}

    # discriminative features
    fr = f_ratios(samples, models, feats)
    top = sorted(zip(feats, fr), key=lambda t: -t[1])[:8]

    out = Path(a.out if Path(a.out).is_absolute() else ROOT / a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "similarity.json").write_text(json.dumps({
        "task": TASK, "models": models, "families": fams, "features": feats,
        "cosine_signed_z": np.round(S, 4).tolist(), "neighbors": neigh,
        "closest_cross_family": [{"a": a_, "b": b_, "cos": round(float(c), 3)} for c, a_, b_ in pairs[:15]],
        "positive_control": ctrl, "split_half": sh,
        "top_features_F": [{"feature": f, "F": round(x, 2)} for f, x in top],
    }, ensure_ascii=False, indent=1))

    md = [f"# code_style_probe ({len(models)} models, {len(feats)} features)", "",
          "Signed per-feature z-scores across models, cosine. 12 prompts x 3 samples, final answer only.", "",
          "## Controls", "", f"- {json.dumps(ctrl)}", f"- split-half: {json.dumps(sh)}", "",
          "## Closest cross-family pairs", ""]
    md += [f"- {a_} ~ {b_}: {c:.3f}" for c, a_, b_ in pairs[:12]]
    md += ["", "## Nearest neighbours", ""]
    md += [f"- {m}: " + ", ".join(f"{x['model']} ({x['cos']})" for x in neigh[m]) for m in models]
    md += ["", "## Most discriminative features (ANOVA F)", ""] + [f"- {f}: F={x:.1f}" for f, x in top]
    (out / "README.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"models": n, "features": len(feats), "control": ctrl, "split_half": sh,
                      "top_pairs": [(a_, b_, round(float(c), 3)) for c, a_, b_ in pairs[:8]],
                      "top_features": [(f, round(x, 1)) for f, x in top]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
