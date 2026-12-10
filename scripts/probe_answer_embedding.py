"""Final-answer embedding fingerprint (no reasoning trace used).

Embeds each model's final answers with bge-m3 (local, CLS pooling, L2-normalised), removes the per-prompt
cross-model mean (content), and compares models by (a) centroid cosine and (b) classifier confusion
(multinomial logistic regression, GroupKFold by prompt: P(model A answer is labelled B)).
Reports 1-NN same-vendor rate, within/between-vendor gap and pair-ranking AUC against vendor labels.

  python scripts/probe_answer_embedding.py --task behavior_boundary_profile [--device cuda:4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BGE = os.environ.get("BGE_MODEL_PATH", "BAAI/bge-m3")
VENDORS = ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi", "doubao", "minimax", "grok")


def vendor(name: str) -> str:
    n = name.lower()
    if n.startswith("o3") or n.startswith("o4"):
        return "gpt"
    for v in VENDORS:
        if n.startswith(v):
            return v
    return n.split("-")[0]


def load_texts(task: str, min_valid: int):
    rows = {}
    for f in sorted((ROOT / "data" / task).glob("*.jsonl")):
        name = f.stem
        last = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("valid"):
                p = r.get("parsed") or {}
                text = (p.get("text") or r.get("raw") or "").strip()
                if text:
                    last[r.get("job_key") or r.get("key")] = (r.get("pid") or str(r.get("job_key")).split("#")[0], text)
        if len(last) >= min_valid:
            rows[name] = last
    return rows


def embed(texts, device, batch=32, max_len=512):
    import importlib.metadata as md
    _orig = md.version

    def _version(name):  # global env has torchcodec importable but without dist metadata
        try:
            return _orig(name)
        except md.PackageNotFoundError:
            if name == "torchcodec":
                return "0.0.0"
            raise
    md.version = _version
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BGE))
    model = AutoModel.from_pretrained(str(BGE), torch_dtype=torch.float16).to(device).eval()
    out = []
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state[:, 0]
            out.append((idx, torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()))
    emb = np.zeros((len(texts), out[0][1].shape[1]), dtype=np.float32)
    for idx, e in out:
        emb[idx] = e
    return emb


def pair_metrics(names, S):
    fam = np.array([vendor(n) for n in names])
    n = len(names)
    iu = np.triu_indices(n, 1)
    same = (fam[iu[0]] == fam[iu[1]])
    v = S[iu]
    S2 = S.copy()
    np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(1)
    has_peer = np.array([(fam == f).sum() > 1 for f in fam])
    purity = float(np.mean(fam[nn][has_peer] == fam[has_peer])) if has_peer.any() else float("nan")
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(same, v)) if 0 < same.sum() < len(same) else float("nan")
    return dict(nn_same_vendor=purity, within=float(v[same].mean()), between=float(v[~same].mean()),
                gap=float(v[same].mean() - v[~same].mean()), pair_auc=auc, n_models=n, n_same_pairs=int(same.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="behavior_boundary_profile")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-valid", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = load_texts(a.task, a.min_valid)
    names = sorted(rows)
    cache = ROOT / "data" / a.task / "_emb_bge"
    cache.mkdir(exist_ok=True)
    E, P, M = [], [], []
    for n in names:
        keys = sorted(rows[n])
        cf = cache / f"{n}.npz"
        if cf.exists():
            z = np.load(cf, allow_pickle=True)
            if list(z["keys"]) == keys:
                emb = z["emb"]
            else:
                emb = None
        else:
            emb = None
        if emb is None:
            emb = embed([rows[n][k][1] for k in keys], a.device)
            np.savez(cf, keys=np.array(keys, dtype=object), emb=emb)
        E.append(emb); P += [rows[n][k][0] for k in keys]; M += [n] * len(keys)
        print(n, len(keys), flush=True)
    E = np.vstack(E); P = np.array(P); M = np.array(M)

    # remove per-prompt mean over models (content), then centroid per model
    Ec = E.copy()
    for p in set(P):
        m = P == p
        mean_by_model = np.stack([E[m & (M == n)].mean(0) for n in names if (m & (M == n)).any()])
        Ec[m] -= mean_by_model.mean(0)
    C = np.stack([Ec[M == n].mean(0) for n in names])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    S_cos = C @ C.T

    # classifier-confusion similarity
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    y = np.array([names.index(m) for m in M])
    conf = np.zeros((len(names), len(names)))
    cnt = np.zeros(len(names))
    for tr, te in GroupKFold(n_splits=5).split(Ec, y, groups=P):
        clf = LogisticRegression(max_iter=300, C=1.0).fit(Ec[tr], y[tr])
        proba = clf.predict_proba(Ec[te])
        for i, row in zip(y[te], proba):
            conf[i, clf.classes_] += row
            cnt[i] += 1
    conf /= np.maximum(cnt[:, None], 1)
    acc = float(np.mean(np.diag(conf)))
    S_conf = 0.5 * (conf + conf.T)
    np.fill_diagonal(S_conf, 1.0)

    res = dict(task=a.task, models=names, vendors=[vendor(n) for n in names], classifier_top1_mean_diag=acc,
               metrics_centroid_cosine=pair_metrics(names, S_cos), metrics_confusion=pair_metrics(names, S_conf),
               cosine=np.round(S_cos, 4).tolist(), confusion=np.round(S_conf, 4).tolist())
    out = Path(a.out or ROOT / "docs" / "results" / f"probe_answer_embedding_{a.task}_20261021")
    out.mkdir(parents=True, exist_ok=True)
    (out / "similarity.json").write_text(json.dumps(res, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("classifier_top1_mean_diag", "metrics_centroid_cosine", "metrics_confusion")}, indent=1))
    # nearest neighbours
    for tag, S in (("cosine", S_cos), ("confusion", S_conf)):
        print("==", tag)
        for i, n in enumerate(names):
            o = [j for j in np.argsort(-S[i]) if j != i][:3]
            print(f"  {n:34s}", [(names[j], round(float(S[i, j]), 2)) for j in o])


if __name__ == "__main__":
    main()
