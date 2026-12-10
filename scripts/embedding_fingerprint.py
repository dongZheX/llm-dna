"""基于 embedding 的模型指纹 + 聚类。

关键方法 (paired design 去内容): 三个任务里所有模型看同一批题, 每条 embedding 里
"题目内容"是共享的强信号, 直接对模型的 embedding 取均值会让所有模型趋同(都在描述
同一批题)。所以按题配对居中:
  对每个 problem key, 取到所有模型在该题上的 embedding, 减去"跨模型均值"(该题的
  内容轴), 剩下的残差 = 该模型在这道题上的**风格偏离**; 再按模型平均残差 -> 模型指纹。
这与 marker 版的 lift 变换同理: 折掉人人都有的内容, 放大模型特有风格。

对每个任务输出: 模型指纹向量 (npz)、余弦相似度矩阵、层次聚类家族 (阈值可调)、
每模型最近邻。控制台打印家族; 存 <task>/_emb/_fingerprint.json。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["reasoning_style", "swe_reasoning_style", "story_style"]
MIN_SHARED = 30          # 模型至少要在这么多共享题上有 embedding 才纳入


def load_model_embs(task):
    """model -> {key: emb}, 只保留有 _emb 的模型。"""
    d = ROOT / "data" / task / "_emb"
    out = {}
    for f in sorted(d.glob("*.npz")):
        if f.stem.startswith("_"):
            continue
        z = np.load(f, allow_pickle=True)
        keys = z["keys"].tolist()
        emb = z["emb"].astype(np.float32)
        # 同一 key 多条 (多 sample) 先按 key 平均
        by = {}
        for k, e in zip(keys, emb):
            by.setdefault(k, []).append(e)
        out[f.stem] = {k: np.mean(v, 0) for k, v in by.items()}
    return out


def build_fingerprints(model_embs):
    """按题配对居中 -> 模型残差指纹。返回 (names, F[n,d])。
    若共享题不足 (story_style 的 key 是随机 response id, 无跨模型共享题), 回退到
    全局居中: 每个模型取其所有 embedding 的均值, 再减去全体模型的总均值 (内容轴)。"""
    models = list(model_embs)
    dim = len(next(iter(model_embs[models[0]].values())))
    from collections import defaultdict
    key_models = defaultdict(list)
    for m in models:
        for k in model_embs[m]:
            key_models[k].append(m)
    shared = {k: ms for k, ms in key_models.items() if len(ms) >= 2}

    if len(shared) >= MIN_SHARED:
        # paired 居中: 每题减去该题的跨模型均值
        fps = {m: np.zeros(dim, np.float64) for m in models}
        cnt = {m: 0 for m in models}
        for k, ms in shared.items():
            M = np.stack([model_embs[m][k] for m in ms])
            M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            center = M.mean(0)
            for m, v in zip(ms, M):
                fps[m] += (v - center); cnt[m] += 1
        names = [m for m in models if cnt[m] >= MIN_SHARED]
        F = np.stack([fps[m] / cnt[m] for m in names])
    else:
        # 全局居中: 模型均值 - 全体总均值
        mean = {}
        for m in models:
            V = np.stack(list(model_embs[m].values()))
            V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
            mean[m] = V.mean(0)
        names = [m for m in models if len(model_embs[m]) >= MIN_SHARED]
        gmean = np.mean([mean[m] for m in names], 0)
        F = np.stack([mean[m] - gmean for m in names])
        cnt = {m: len(model_embs[m]) for m in names}
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    return names, F, {m: cnt[m] for m in names}


def cosine_matrix(F):
    return np.clip(F @ F.T, -1, 1)


def cluster(names, S, thr):
    """传递闭包: cos>=thr 连边, 连通分量为族。"""
    parent = {n: n for n in names}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if S[i, j] >= thr:
                parent[find(names[i])] = find(names[j])
    fams = {}
    for n in names:
        fams.setdefault(find(n), []).append(n)
    return sorted(fams.values(), key=len, reverse=True)


def main():
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.55
    for task in TASKS:
        me = load_model_embs(task)
        if len(me) < 2:
            print(f"\n===== {task}: 模型不足 ({len(me)}), 跳过"); continue
        names, F, cnt = build_fingerprints(me)
        S = cosine_matrix(F)
        # 自适应阈值: 取跨模型相似度的高分位, 让家族不至于全连或全散
        iu = np.triu_indices(len(names), 1)
        vals = S[iu]
        t = float(np.quantile(vals, 0.90))
        t = max(t, thr)
        fams = cluster(names, S, t)
        print(f"\n===== {task} ({len(names)} 模型, emb 指纹, 阈值={t:.3f}) =====")
        print("相似度分布: p50=%.3f p90=%.3f max=%.3f" %
              (np.median(vals), np.quantile(vals, .9), vals.max()))
        multi = [f for f in fams if len(f) > 1]
        for f in multi:
            f2 = sorted(f)
            print("  族:", " ≈ ".join(f2))
        singles = [f[0] for f in fams if len(f) == 1]
        if singles:
            print("  单例:", ", ".join(sorted(singles)))
        # 存指纹 + 相似度
        out = ROOT / "data" / task / "_emb" / "_fingerprint.npz"
        np.savez_compressed(out, names=np.array(names, dtype=object),
                            fingerprint=F.astype(np.float32), cosine=S.astype(np.float32),
                            n_shared=np.array([cnt[n] for n in names]))
        # 每模型最近邻 top3
        print("  最近邻:")
        for i, m in enumerate(names):
            nb = sorted(((S[i, j], names[j]) for j in range(len(names)) if j != i),
                        reverse=True)[:3]
            print("    %-24s " % m + " | ".join("%s %.3f" % (n, c) for c, n in nb))


if __name__ == "__main__":
    main()
