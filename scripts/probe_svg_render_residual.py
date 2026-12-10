"""Does rendered-SVG cross-vendor similarity survive removing the shared "simplicity/complexity" axis?

Finding (2026-10-27): the first principal component of the per-model centred DINOv2 centroids explains ~38% of the
variance and the top cross-vendor pairs (Laguna / Hy3 / gemini-flash-lite ...) are simply the outliers on that axis.
Removing the top-2 PCs drops the best cross-vendor cosine 0.80 -> 0.52 and raises the vendor pair AUC 0.63 -> 0.79.

  python scripts/probe_svg_render_residual.py [--device cuda]
writes docs/results/probe_svg_render_20261021/residual.json  (views: dino_pc2, dino_instance)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "probe_svg_render_20261021" / "residual.json"


def _load_psr():
    spec = importlib.util.spec_from_file_location("psr", ROOT / "scripts" / "probe_svg_render.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cosm(X):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X @ X.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k", type=int, default=2, help="number of leading PCs to remove")
    a = ap.parse_args()
    psr = _load_psr()
    from ai_fingerprint.analysis.visual_features import image_embeddings

    rows = psr.load_rows()
    names = sorted(rows)
    paths, P, M = [], [], []
    for n in names:
        for k in sorted(rows[n]):
            p = ROOT / "data" / "svg_style" / "_render" / n / f"{k.replace('#', '_')}.png"
            if p.exists():
                paths.append(str(p)); P.append(rows[n][k][0]); M.append(n)
    P, M = np.array(P), np.array(M)
    E = image_embeddings(paths, method="dino", device=a.device)

    Ec = E.copy()
    for p in set(P):
        m = P == p
        mu = np.stack([E[m & (M == n)].mean(0) for n in names if (m & (M == n)).any()]).mean(0)
        Ec[m] -= mu
    C = np.stack([Ec[M == n].mean(0) for n in names])
    Cc = C - C.mean(0)
    _, sv, Vt = np.linalg.svd(Cc, full_matrices=False)
    Ck = Cc - (Cc @ Vt[:a.k].T) @ Vt[:a.k]
    S_pc = cosm(Ck)

    n = len(names)
    acc, cnt = np.zeros((n, n)), np.zeros((n, n))
    for p in sorted(set(P)):
        idx = [(names.index(m), np.where((P == p) & (M == m))[0]) for m in names if ((P == p) & (M == m)).any()]
        Sp = cosm(np.stack([Ec[ix].mean(0) for _, ix in idx]))
        ids = [i for i, _ in idx]
        for x, ix in enumerate(ids):
            for y, iy in enumerate(ids):
                acc[ix, iy] += Sp[x, y]; cnt[ix, iy] += 1
    S_inst = acc / np.maximum(cnt, 1)

    res = {"models": names, "explained_variance_top5": np.round((sv ** 2 / np.sum(sv ** 2))[:5], 4).tolist(),
           "removed_pcs": a.k,
           "views": {"dino_pc2": np.round(S_pc, 4).tolist(), "dino_instance": np.round(S_inst, 4).tolist()}}
    OUT.write_text(json.dumps(res))
    print("wrote", OUT, "explained var top5:", res["explained_variance_top5"])


if __name__ == "__main__":
    main()
