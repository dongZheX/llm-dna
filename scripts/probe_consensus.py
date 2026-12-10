"""Cross-probe consensus for the output-only fingerprints (no reasoning trace used).

Probes: answer-embedding (behavior text), hallucination (shared fabricated specifics), code_style, and
tokenizer (reported separately as a negative control: it only separates serving stacks / tokenizer families).
Each probe's pair scores are z-scored over all model pairs; the consensus is the mean z over probes where
the pair is observed. Reports pair AUC / 1-NN same-vendor rate per probe and for the consensus, and the
cross-vendor pairs that are high in several independent probes.

  python scripts/probe_consensus.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "docs" / "results"
VENDORS = ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi", "doubao", "minimax", "grok")


def vendor(name: str) -> str:
    n = name.lower()
    if n.startswith(("o3", "o4")):
        return "gpt"
    for v in VENDORS:
        if n.startswith(v):
            return v
    return n.split("-")[0]


def load():
    P = {}
    j = json.load(open(R / "probe_answer_embedding_behavior_boundary_profile_20261021" / "similarity.json"))
    P["answer_embedding"] = (j["models"], np.array(j["cosine"], float))
    j = json.load(open(R / "probe_hallucination_20261021" / "similarity.json"))
    P["hallucination"] = (j["models"], np.array([[np.nan if x is None else x for x in row] for row in j["similarity"]], float))
    j = json.load(open(R / "probe_code_style_20261021" / "similarity.json"))
    P["code_style"] = (j["models"], np.array(j["cosine_signed_z"], float))
    j = json.load(open(R / "probe_tokenizer_20261021" / "similarity.json"))
    P["tokenizer"] = (j["models"], np.array([[np.nan if x is None else x for x in row] for row in j["identical_fraction"]], float))
    return P


def pair_table(models, S):
    out = {}
    for i, j in combinations(range(len(models)), 2):
        v = S[i, j]
        if np.isfinite(v):
            out[frozenset((models[i], models[j]))] = float(v)
    return out


def zscore(tab):
    v = np.array(list(tab.values()))
    mu, sd = v.mean(), v.std() or 1.0
    return {k: (x - mu) / sd for k, x in tab.items()}


def metrics(tab):
    keys = list(tab)
    same = np.array([len({vendor(m) for m in k}) == 1 for k in keys])
    v = np.array([tab[k] for k in keys])
    auc = roc_auc_score(same, v) if 0 < same.sum() < len(same) else float("nan")
    # 1-NN same-vendor rate
    nbr = {}
    for k, x in tab.items():
        a, b = tuple(k)
        for u, w in ((a, b), (b, a)):
            if u not in nbr or x > nbr[u][0]:
                nbr[u] = (x, w)
    has_peer = [m for m in nbr if sum(vendor(m) == vendor(o) for o in nbr if o != m) > 0]
    nn = float(np.mean([vendor(nbr[m][1]) == vendor(m) for m in has_peer])) if has_peer else float("nan")
    return dict(pairs=len(keys), pair_auc=round(float(auc), 3), nn_same_vendor=round(nn, 3),
                within=round(float(v[same].mean()), 3), between=round(float(v[~same].mean()), 3))


def main():
    P = load()
    tabs = {k: pair_table(*P[k]) for k in P}
    z = {k: zscore(tabs[k]) for k in ("answer_embedding", "hallucination", "code_style")}
    common = set.intersection(*[set(P[k][0]) for k in z])
    keys = [k for k in z["answer_embedding"] if all(k in z[p] for p in z) and all(m in common for m in k)]
    cons = {k: float(np.mean([z[p][k] for p in z])) for k in keys}
    res = {p: metrics({k: v for k, v in tabs[p].items() if all(m in common for m in k)}) for p in tabs}
    res["consensus(3 probes)"] = metrics(cons)

    cross = sorted(((v, k) for k, v in cons.items() if len({vendor(m) for m in k}) > 1), reverse=True)[:20]
    lines = ["# Cross-probe consensus (output-only fingerprints, 2026-10-21)", "",
             f"Common models across embedding / hallucination / code_style: {len(common)}; pairs: {len(keys)}.", "",
             "## Positive control (vendor labels; weak ground truth)", "",
             "| probe | pair AUC | 1-NN same-vendor | within | between |", "|---|---:|---:|---:|---:|"]
    for p, m in res.items():
        lines.append(f"| {p} | {m['pair_auc']} | {m['nn_same_vendor']} | {m['within']} | {m['between']} |")
    lines += ["", "## Cross-vendor pairs with the highest consensus z (mean of per-probe z)", "",
              "| pair | consensus z | embed z | halluc z | code z | probes in top-5% cross-vendor |", "|---|---:|---:|---:|---:|---:|"]
    thr = {p: np.percentile([z[p][k] for k in keys if len({vendor(m) for m in k}) > 1], 95) for p in z}
    for v, k in cross:
        a, b = sorted(k)
        top = sum(z[p][k] >= thr[p] for p in z)
        lines.append(f"| {a} ~ {b} | {v:.2f} | {z['answer_embedding'][k]:.2f} | {z['hallucination'][k]:.2f} | {z['code_style'][k]:.2f} | {top}/3 |")
    tk = tabs["tokenizer"]
    cross_tok = [(v, k) for k, v in tk.items() if len({vendor(m) for m in k}) > 1]
    lines += ["", "## Tokenizer (negative control for cross-family)", "",
              f"max cross-vendor identical-count fraction: {max(v for v, _ in cross_tok):.2f} "
              f"({' ~ '.join(sorted(max(cross_tok)[1]))}); same-vendor mean {np.mean([v for k, v in tk.items() if len({vendor(m) for m in k}) == 1]):.2f}",
              ""]
    out = R / "probe_consensus_20261021"
    out.mkdir(exist_ok=True)
    (out / "README.md").write_text("\n".join(lines))
    (out / "consensus.json").write_text(json.dumps({"metrics": res, "top_cross": [[sorted(k), round(v, 3)] for v, k in cross]}))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
