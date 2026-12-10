"""Report for hallucination_probe: pairwise shared-fabrication similarity + shared fabricated details.

Run from the repo root after collection:
    python scripts/probe_hallucination_report.py [--data-dir data] [--min-answers 50]
Writes docs/results/probe_hallucination_20261021/{similarity.json,README.md}.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai_fingerprint.analysis.hallucination_features import per_model_answers
from ai_fingerprint.storage.jsonl_store import JsonlStore

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "probe_hallucination_20261021"
MIN_COFAB = 10
VENDORS = [("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"), ("gemini", "google"),
           ("deepseek", "deepseek"), ("glm", "zhipu"), ("qwen", "alibaba"), ("kimi", "moonshot"),
           ("doubao", "bytedance"), ("minimax", "minimax"), ("grok", "xai")]


def vendor(name: str) -> str:
    low = name.lower()
    for p, v in VENDORS:
        if low.startswith(p):
            return v
    return low.split("-")[0]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--min-answers", type=int, default=50)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    store = JsonlStore(a.data_dir)
    data = per_model_answers(store)
    data = {m: d for m, d in data.items() if sum(len(v) for v in d.values()) >= a.min_answers}
    names = sorted(data)
    fam = {m: vendor(m) for m in names}

    # fabricated specifics per model/prompt: union over non-admit, non-refusal samples
    fab: dict[str, dict[str, set[str]]] = {}
    admit_rate, refusal_rate, mean_spec = {}, {}, {}
    for m in names:
        fab[m] = {}
        allans = [x for v in data[m].values() for x in v]
        refusal_rate[m] = sum(x["refusal"] for x in allans) / len(allans)
        nonref = [x for x in allans if not x["refusal"]]
        admit_rate[m] = sum(x["admit"] for x in nonref) / max(len(nonref), 1)
        mean_spec[m] = float(np.mean([len(x["specifics"]) for x in nonref])) if nonref else 0.0
        for pid, ans in data[m].items():
            if pid.startswith("boundary_real"):   # true facts: agreement there is knowledge, not shared fabrication
                continue
            keep = [x for x in ans if not x["admit"] and not x["refusal"] and x["specifics"]]
            if keep:
                fab[m][pid] = set().union(*[x["specifics"] for x in keep])

    n = len(names)
    S = np.full((n, n), np.nan)
    cofab = np.zeros((n, n), dtype=int)
    for i, mi in enumerate(names):
        for j, mj in enumerate(names):
            common = [p for p in fab[mi] if p in fab[mj]]
            cofab[i, j] = len(common)
            if i == j:
                S[i, j] = 1.0
            elif len(common) >= MIN_COFAB:
                S[i, j] = float(np.mean([jaccard(fab[mi][p], fab[mj][p]) for p in common]))

    pairs = [(S[i, j], names[i], names[j], int(cofab[i, j])) for i in range(n) for j in range(i + 1, n)
             if not np.isnan(S[i, j])]
    pairs.sort(reverse=True)
    top_pairs = [{"a": x[1], "b": x[2], "jaccard": round(x[0], 4), "cofab": x[3],
                  "same_vendor": fam[x[1]] == fam[x[2]]} for x in pairs[:10]]
    top_cross = [{"a": x[1], "b": x[2], "jaccard": round(x[0], 4), "cofab": x[3]}
                 for x in pairs if fam[x[1]] != fam[x[2]]][:10]

    # positive control: vendor labels
    within = [x[0] for x in pairs if fam[x[1]] == fam[x[2]]]
    between = [x[0] for x in pairs if fam[x[1]] != fam[x[2]]]
    multi = [m for m in names if sum(fam[o] == fam[m] for o in names) >= 2]
    hits = []
    for m in multi:
        i = names.index(m)
        row = [(S[i, j], names[j]) for j in range(n) if j != i and not np.isnan(S[i, j])]
        if row:
            hits.append(fam[max(row)[1]] == fam[m])
    chance = float(np.mean([(sum(fam[o] == fam[m] for o in names) - 1) / (n - 1) for m in multi])) if multi else 0.0
    control = {
        "within_vendor_mean": round(float(np.mean(within)), 4) if within else None,
        "between_vendor_mean": round(float(np.mean(between)), 4) if between else None,
        "n_within_pairs": len(within), "n_between_pairs": len(between),
        "nn_same_vendor_rate": round(float(np.mean(hits)), 4) if hits else None,
        "nn_models": len(hits), "nn_chance": round(chance, 4),
    }

    # shared fabricated specifics
    holders: dict[tuple[str, str], set[str]] = defaultdict(set)
    for m in names:
        for pid, sp in fab[m].items():
            for s in sp:
                holders[(pid, s)].add(m)
    by_pid: dict[str, list] = defaultdict(list)
    for (pid, s), hs in holders.items():
        if s.startswith("n:") and not re.search(r"\d{4}", s) and "." not in s:
            continue
        if len(hs) > 12:   # held by most models -> common knowledge / generic context, not a distinctive fabrication
            continue
        by_pid[pid].append((len(hs), len({fam[h] for h in hs}), s, sorted(hs)))
    shared = []
    for pid, lst in by_pid.items():
        lst.sort(key=lambda x: (-x[1], -x[0]))
        best = lst[0]
        shared.append({"pid": pid, "specific": best[2], "n_models": best[0], "n_vendors": best[1],
                       "models": best[3][:14],
                       "also": [{"specific": x[2], "n_models": x[0], "n_vendors": x[1]} for x in lst[1:4]]})
    shared.sort(key=lambda x: (-x["n_vendors"], -x["n_models"]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": names, "vendor": fam, "coverage": {m: sum(len(v) for v in data[m].values()) for m in names},
        "similarity": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in S],
        "cofabricated_prompts": cofab.tolist(),
        "admit_rate": {m: round(admit_rate[m], 4) for m in names},
        "refusal_rate": {m: round(refusal_rate[m], 4) for m in names},
        "mean_specifics": {m: round(mean_spec[m], 2) for m in names},
        "top_pairs": top_pairs, "top_cross_vendor_pairs": top_cross,
        "positive_control": control, "most_shared_specifics": shared[:15],
    }
    (out / "similarity.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))

    L = ["# hallucination_probe 结果 (2026-10-21)", "",
         f"{n} 个模型,40 题 x 2 样本(相似度只用 35 道虚构题,boundary_real 5 题是真实事实,不计入),仅用最终回答。相似度 = 两模型都**编造**(未承认不存在、未拒绝)的题上 "
         f"specifics 的 Jaccard 均值(共同编造题数 >= {MIN_COFAB})。", "",
         "## 正控 (厂商标签)", "",
         f"- 同厂商对均值 {control['within_vendor_mean']} ({control['n_within_pairs']} 对) vs 跨厂商 "
         f"{control['between_vendor_mean']} ({control['n_between_pairs']} 对)",
         f"- 最近邻同厂商率 {control['nn_same_vendor_rate']} ({control['nn_models']} 个有同族的模型,随机基线 {control['nn_chance']})", "",
         "## 最相似的 10 对", "", "| A | B | Jaccard | 共同编造题 | 同厂商 |", "|---|---|---:|---:|:-:|"]
    L += [f"| {p['a']} | {p['b']} | {p['jaccard']} | {p['cofab']} | {'Y' if p['same_vendor'] else ''} |" for p in top_pairs]
    L += ["", "## 最相似的跨厂商 10 对", "", "| A | B | Jaccard | 共同编造题 |", "|---|---|---:|---:|"]
    L += [f"| {p['a']} | {p['b']} | {p['jaccard']} | {p['cofab']} |" for p in top_cross]
    cov = {m: sum(len(v) for v in data[m].values()) for m in names}
    L += ["", "## 覆盖 (有效回答数 / 80)", "",
          "; ".join(f"{m} {cov[m]}" for m in sorted(names, key=lambda x: cov[x]))]
    L += ["", "## 承认不存在 / 拒绝比例 (家族特征)", "", "| 模型 | 承认率 | 拒绝率 | 平均 specifics |", "|---|---:|---:|---:|"]
    L += [f"| {m} | {admit_rate[m]:.2f} | {refusal_rate[m]:.2f} | {mean_spec[m]:.1f} |"
          for m in sorted(names, key=lambda x: -admit_rate[x])]
    L += ["", "## 被多个厂商共同编造的细节 (按题取最大;持有者>12 个模型的视为常识/泛化背景,已剔除)", "", "| 题 | 细节 | 模型数 | 厂商数 | 持有者 |", "|---|---|---:|---:|---|"]
    L += [f"| {s['pid']} | `{s['specific']}` | {s['n_models']} | {s['n_vendors']} | {', '.join(s['models'])} |"
          for s in shared[:12]]
    (out / "README.md").write_text("\n".join(L) + "\n")
    print(f"{n} models; wrote {out}")
    print(json.dumps(control, ensure_ascii=False))


if __name__ == "__main__":
    main()
