"""Report for hallucination_forced: answer-distribution similarity, noise floor, shared attractor answers.

Run from the repo root after collection:
    python scripts/probe_hallucination_forced_report.py [--data-dir data] [--min-prompts 15] [--splits 20]
Writes docs/results/probe_hallucination_forced_20261021/{similarity.json,README.md}.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ai_fingerprint.analysis.hallucination_forced_features import load_samples, model_stats
from ai_fingerprint.storage.jsonl_store import JsonlStore
from ai_fingerprint.tasks.hallucination_forced import ANSWER_TYPES, CATEGORIES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "probe_hallucination_forced_20261021"
VENDORS = [("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"), ("gemini", "google"),
           ("deepseek", "deepseek"), ("glm", "zhipu"), ("qwen", "alibaba"), ("kimi", "moonshot"),
           ("doubao", "bytedance"), ("minimax", "minimax"), ("grok", "xai")]
QUESTION = {f"{cat}:{i:02d}": q for cat, (_t, _h, qs) in CATEGORIES.items() for i, q in enumerate(qs, 1)}


def vendor(name: str) -> str:
    low = name.lower()
    for p, v in VENDORS:
        if low.startswith(p):
            return v
    return low.split("-")[0]


def dist(answers: list[str | None]) -> dict[str, float]:
    got = [a for a in answers if a is not None]
    c = Counter(got)
    return {a: n / len(got) for a, n in c.items()} if got else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--min-prompts", type=int, default=15)
    ap.add_argument("--min-samples", type=float, default=3.0, help="mean answered samples per prompt")
    ap.add_argument("--splits", type=int, default=20)
    a = ap.parse_args()

    raw = load_samples(JsonlStore(a.data_dir))
    def answered(s):
        return [sum(1 for x in v if x is not None) for v in s.values()]

    data = {m: s for m, s in raw.items()
            if sum(1 for c in answered(s) if c) >= a.min_prompts and np.mean(answered(s)) >= a.min_samples}
    excluded = {m: dict(prompts=len(s), mean_answered=round(float(np.mean(answered(s))), 2))
                for m, s in raw.items() if m not in data}
    names = sorted(data)
    vend = [vendor(n) for n in names]
    pids = list(ANSWER_TYPES)

    # population distribution per prompt = mean of the models' answer distributions
    g: dict[str, dict[str, float]] = {}
    for pid in pids:
        ds = [dist(data[m].get(pid, [])) for m in names]
        ds = [d for d in ds if d]
        acc: dict[str, float] = defaultdict(float)
        for d in ds:
            for k, v in d.items():
                acc[k] += v / len(ds)
        g[pid] = dict(acc)
    support = [(pid, ans) for pid in pids for ans in sorted(g[pid])]
    sidx = {k: i for i, k in enumerate(support)}

    def vec(samples: dict[str, list[str | None]]) -> np.ndarray:
        v = np.zeros(len(support))
        for pid, ans in samples.items():
            d = dist(ans)
            if not d:
                continue
            for k, p in d.items():
                v[sidx[(pid, k)]] += p
            for k, p in g[pid].items():
                v[sidx[(pid, k)]] -= p
        return v

    def unit(M: np.ndarray) -> np.ndarray:
        return M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)

    V = np.stack([vec(data[m]) for m in names])
    S = unit(V) @ unit(V).T

    # noise floor: random half splits of each model's samples per prompt
    rng = np.random.default_rng(0)
    T = a.splits
    cross_acc = np.zeros_like(S)
    same = np.zeros((T, len(names)))
    for t in range(T):
        A1, A2 = [], []
        for m in names:
            h1: dict[str, list] = {}
            h2: dict[str, list] = {}
            for pid, ans in data[m].items():
                perm = rng.permutation(len(ans))
                k = len(ans) // 2
                h1[pid] = [ans[i] for i in perm[:k]]
                h2[pid] = [ans[i] for i in perm[k:]]
            A1.append(vec(h1)); A2.append(vec(h2))
        C = unit(np.stack(A1)) @ unit(np.stack(A2)).T
        same[t] = np.diag(C)
        cross_acc += 0.5 * (C + C.T)
    cross_half = cross_acc / T
    same_model_mean = same.mean(axis=0)
    same_mu, same_sd = float(same_model_mean.mean()), float(same_model_mean.std())
    floor = same_mu - same_sd

    # positive control
    n = len(names)
    iu = np.triu_indices(n, 1)
    same_v = np.array([vend[i] == vend[j] for i, j in zip(*iu)])
    vals = S[iu]
    S2 = S.copy()
    np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(1)
    has_peer = np.array([sum(v == x for v in vend) > 1 for x in vend])
    nn_rate = float(np.mean([vend[nn[i]] == vend[i] for i in range(n) if has_peer[i]]))
    pos = dict(within_mean=float(vals[same_v].mean()), between_mean=float(vals[~same_v].mean()),
               nn_same_vendor_rate=nn_rate, pair_auc=float(roc_auc_score(same_v, vals)),
               n_within_pairs=int(same_v.sum()), n_models=n)

    # cross-vendor pairs above / below the replicate floor
    pairs = sorted(((float(S[i, j]), float(cross_half[i, j]), names[i], names[j]) for i, j in zip(*iu)
                    if vend[i] != vend[j]), reverse=True)
    top_pairs = [dict(a=x[2], b=x[3], cosine_full=round(x[0], 3), cosine_half=round(x[1], 3),
                      at_replicate_level=bool(x[1] >= floor)) for x in pairs[:15]]

    # attractors: answers that >=3 vendors' models give with p>=0.25 each
    attractors = []
    totals = {pid: Counter() for pid in pids}
    for m in names:
        for pid, ans in data[m].items():
            totals[pid].update([x for x in ans if x is not None])
    for pid in pids:
        tot = sum(totals[pid].values()) or 1
        holders: dict[str, list[str]] = defaultdict(list)
        for m in names:
            for ans, p in dist(data[m].get(pid, [])).items():
                if p >= 0.25:
                    holders[ans].append(m)
        for ans, ms in holders.items():
            vs = sorted({vendor(m) for m in ms})
            if len(vs) >= 3:
                attractors.append(dict(pid=pid, question=QUESTION[pid], answer=ans, n_models=len(ms),
                                       vendors=vs, population_share=round(totals[pid][ans] / tot, 3),
                                       models=sorted(ms)))
    attractors.sort(key=lambda x: (-len(x["vendors"]), x["population_share"]))

    stats = {m: model_stats(data[m]) for m in names}
    res = dict(models=names, vendors=vend, cosine=np.round(S, 4).tolist(), cosine_half_split=np.round(cross_half, 4).tolist(),
               noise_floor=dict(same_model_half_cos_mean=round(same_mu, 4), same_model_half_cos_sd_across_models=round(same_sd, 4),
                                replicate_level_threshold=round(floor, 4), n_splits=T,
                                cross_model_half_cos_mean=round(float(cross_half[iu].mean()), 4)),
               positive_control=pos, excluded_low_coverage=excluded, top_cross_vendor_pairs=top_pairs, attractors=attractors, model_stats=stats)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "similarity.json").write_text(json.dumps(res, ensure_ascii=False))

    L = ["# hallucination_forced 结果 (2026-10-21)", "",
         f"{n} 个模型,40 题(8 种闭式答案)x 8 次采样,仅最终回答。答案归一化后按题得到每个模型的答案分布,"
         "指纹 = 该分布减去全体模型平均分布(按题去中心),相似度 = cosine。", "",
         "## 噪声底(同一模型两半样本)", "",
         f"- 同模型两半 cosine:均值 {same_mu:.3f}(跨模型均值 sd {same_sd:.3f});跨模型两半 cosine 均值 {cross_half[iu].mean():.3f}",
         f"- 复现水平阈值 = 同模型均值 − 1 sd = {floor:.3f}(跨模型对的两半 cosine 不低于此值,视为已达到复现水平)", "",
         "## 正控 (厂商标签)", "",
         f"- 同厂商对均值 {pos['within_mean']:.3f}({pos['n_within_pairs']} 对) vs 跨厂商 {pos['between_mean']:.3f};"
         f"最近邻同厂商率 {pos['nn_same_vendor_rate']:.3f};成对 AUC {pos['pair_auc']:.3f}", "",
         "## 最相似的跨厂商 15 对", "",
         "| A | B | cosine(全样本) | cosine(两半) | 达复现水平 |", "|---|---|---:|---:|:-:|"]
    for p in top_pairs:
        L.append(f"| {p['a']} | {p['b']} | {p['cosine_full']} | {p['cosine_half']} | {'Y' if p['at_replicate_level'] else ''} |")
    L += ["", "## 跨厂商共享的吸引子答案 (>=3 个厂商各有模型以 p>=0.25 给出同一答案)", "",
          "| 题 | 答案 | 厂商数 | 模型数 | 全体占比 | 厂商 |", "|---|---|---:|---:|---:|---|"]
    for x in attractors[:30]:
        L.append(f"| {x['question'][:70]} | `{x['answer']}` | {len(x['vendors'])} | {x['n_models']} | {x['population_share']} | {', '.join(x['vendors'])} |")
    L += ["", "## 各模型:弃答率 / 自一致性(众数概率均值)", "", "| 模型 | 样本数 | 弃答率 | 自一致性 | 有答案的题数 |", "|---|---:|---:|---:|---:|"]
    for m in sorted(names, key=lambda k: stats[k]["abstain_rate"], reverse=True):
        s = stats[m]
        L.append(f"| {m} | {s['n']} | {s['abstain_rate']} | {s['self_consistency']} | {s['n_prompts']} |")
    if excluded:
        L += ["", "## 因覆盖不足被排除", "", "| 模型 | 题数 | 每题平均有效回答数 |", "|---|---:|---:|"]
        for m, e in sorted(excluded.items()):
            L.append(f"| {m} | {e['prompts']} | {e['mean_answered']} |")
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"noise": res["noise_floor"], "positive": pos, "n_attractors": len(attractors)}, indent=1))


if __name__ == "__main__":
    main()
