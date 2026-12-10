"""Visualization: one function per figure. Inputs are summary dicts + output paths."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC", "Noto Sans CJK SC", "DejaVu Sans", "Droid Sans Fallback"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402

K_BINS = 36


def _range(summary) -> tuple[int, int]:
    r = summary.get("range") or [1, 355]
    return int(r[0]), int(r[1])


def _edges(summary):
    lo, hi = _range(summary)
    return np.linspace(lo, hi + 1, K_BINS + 1)


def _cmap():
    return plt.get_cmap("tab20")


# ---- primary plots ported from analyze.py ----

def dist_overlay(summary, path: Path):
    names = list(summary["models"].keys())
    edges = _edges(summary)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cmap = _cmap()
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, name in enumerate(names):
        hist, _ = np.histogram(summary["models"][name]["numbers"], bins=edges)
        s = hist.sum()
        if s:
            hist = hist / s
        ax.plot(centers, hist, drawstyle="steps-mid", label=name, color=cmap(i % 20))
    ax.set_xlabel("数字 (分箱)"); ax.set_ylabel("频率")
    ax.set_title("各模型随机数字分布叠加 (temperature=1.0)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def dist_grid(summary, path: Path):
    names = list(summary["models"].keys())
    edges = _edges(summary)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cmap = _cmap()
    lo, hi = _range(summary)
    ncol = min(3, max(1, len(names)))
    nrow = math.ceil(len(names) / ncol) if names else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow), squeeze=False)
    for idx, name in enumerate(names):
        r, c = divmod(idx, ncol)
        ax = axes[r][c]
        ax.bar(centers, np.histogram(summary["models"][name]["numbers"], bins=edges)[0],
               width=centers[1] - centers[0], color=cmap(idx % 20))
        s = summary["models"][name]["stats"]
        ax.set_title(f"{name}\nmean={s['mean']:.1f} std={s['std']:.1f}", fontsize=9)
        ax.set_xlim(lo, hi)
    for idx in range(len(names), nrow * ncol):
        axes[divmod(idx, ncol)].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def stats_bars(summary, path: Path):
    names = list(summary["models"].keys())
    cmap = _cmap()
    metric_names = ["mean", "median", "std", "unique"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for k, met in enumerate(metric_names):
        ax = axes[k // 2][k % 2]
        vals = [summary["models"][n]["stats"][met] for n in names]
        ax.bar(range(len(names)), vals, color=[cmap(i % 20) for i in range(len(names))])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_title(met)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def similarity_heatmap(summary, path: Path, matrix: str = "cosine",
                       title: str | None = None, cmap: str = "viridis"):
    names = summary["similarity"]["labels"]
    mat = np.array(summary["similarity"][matrix])
    n = len(names)
    # Scale the canvas with model count; a fixed 7x6 crams 40+ labels into an
    # unreadable smear (looked like only ~25 models rendered).
    fig, ax = plt.subplots(figsize=(max(7, 0.5 * n + 4), max(6, 0.5 * n + 3)))
    im = ax.imshow(mat, cmap=cmap, aspect="equal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white")
    ax.set_title(title or f"{matrix} similarity")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def boxplot(summary, path: Path):
    names = list(summary["models"].keys())
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot([summary["models"][n]["numbers"] for n in names], tick_labels=names, showmeans=True)
    ax.set_ylabel("数字"); ax.set_title("各模型分布箱线图")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def topk(summary, path: Path, K: int = 15):
    names = list(summary["models"].keys())
    cmap = _cmap()
    global_cnt: dict[int, int] = {}
    for name in names:
        for n in summary["models"][name]["numbers"]:
            global_cnt[n] = global_cnt.get(n, 0) + 1
    topk_nums = sorted(global_cnt, key=lambda x: -global_cnt[x])[:K]
    x = np.arange(len(topk_nums))
    width = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, name in enumerate(names):
        cnt = {n: 0 for n in topk_nums}
        for n in summary["models"][name]["numbers"]:
            if n in cnt:
                cnt[n] += 1
        n_valid = summary["models"][name]["stats"]["n"] or 1
        freq = [cnt[n] / n_valid for n in topk_nums]
        ax.bar(x + i * width, freq, width, label=name, color=cmap(i % 20))
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels([str(n) for n in topk_nums])
    ax.set_xlabel("高频数字 (全局 Top-15)"); ax.set_ylabel("该模型内频率")
    ax.set_title("各模型高频数字对比")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ---- ported from plot_overview.py ----

def overview(summary, path: Path, families: list[list[tuple[str, str]]] | None = None):
    """4-panel overview.

    families: optional list of (model_key, color) pairs for the top-left panel
    (defaults to opus 4.6/4.7/4.8 if present).
    """
    models = summary["models"]
    labels = summary["similarity"]["labels"]
    cos = np.array(summary["similarity"]["cosine"])

    def nums(m): return np.array(models[m]["numbers"])

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Panel A: distributions of a small family
    lo, hi = _range(summary)
    edges = _edges(summary)
    cent = 0.5 * (edges[:-1] + edges[1:])
    ax = axes[0, 0]
    if families is None:
        cand = [("anthropic_claude-opus-4.6", "#2ca02c"),
                ("anthropic_claude-opus-4.7", "#1f77b4"),
                ("anthropic_claude-opus-4.8", "#d62728")]
        family = [(m, c) for m, c in cand if m in models]
    else:
        family = families
    for m, c in family:
        h, _ = np.histogram(nums(m), bins=edges)
        s = models[m]["stats"]
        ax.plot(cent, h / max(1, h.sum()), drawstyle="steps-mid", color=c, lw=2,
                label=f"{m.split('_')[-1]}  (unique={s['unique']}, std={s['std']:.1f}, mean={s['mean']:.0f})")
    ax.set_title("① 家族分布对比", fontsize=11)
    ax.set_xlabel("数字"); ax.set_ylabel("频率"); ax.legend(fontsize=9); ax.set_xlim(lo, hi)

    # Panel B: cosine heatmap
    ax = axes[0, 1]
    short = [l.split("_", 1)[-1] for l in labels]
    im = ax.imshow(cos, cmap="viridis", aspect="equal", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, rotation=75, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(short, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cos[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if cos[i, j] < 0.7 else "black")
    ax.set_title("② 两两余弦相似度", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: family boxplots (pick up to 5 present models)
    ax = axes[1, 0]
    pairs_cand = [("moonshotai_kimi-k2.6", "kimi-k2.6"),
                  ("moonshotai_kimi-k2.7-code", "kimi-k2.7-code"),
                  ("deepseek_deepseek-v3.2", "ds-v3.2"),
                  ("deepseek_deepseek-v4-flash", "ds-v4-flash"),
                  ("deepseek_deepseek-v4-pro", "ds-v4-pro")]
    pairs = [(f, s) for f, s in pairs_cand if f in models]
    if pairs:
        data = [nums(full) for full, _ in pairs]
        ticks = [s_ for _, s_ in pairs]
        bp = ax.boxplot(data, vert=True, patch_artist=True, showmeans=True)
        palette = ["#9467bd", "#8c564b", "#1f77b4", "#ff7f0e", "#2ca02c"]
        for patch, c in zip(bp["boxes"], palette):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax.set_xticklabels(ticks, fontsize=9)
        ax.set_ylabel("数字")
    ax.set_title("③ 同栈对照 (箱线图)", fontsize=11)

    # Panel D: mean & unique
    ax = axes[1, 1]
    order = sorted(models.keys(), key=lambda m: models[m]["stats"]["mean"])
    names = [m.split("_", 1)[-1] for m in order]
    means = [models[m]["stats"]["mean"] for m in order]
    uniques = [models[m]["stats"]["unique"] for m in order]
    x = np.arange(len(order))
    ax.bar(x - 0.2, means, 0.4, label="均值 mean", color="#4c72b0")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, uniques, 0.4, label="多样性 unique", color="#dd8452")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=75, fontsize=7)
    ax.set_ylabel("均值", color="#4c72b0"); ax2.set_ylabel("不同数字数 unique", color="#dd8452")
    ax.set_title("④ 各模型均值 & 输出多样性", fontsize=11)
    ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"{len(labels)} 个 AI 模型随机数指纹分析 (temperature=1.0)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150); plt.close(fig)


# ---- ported from plot_similarity.py ----

def similarity_full(summary, path: Path):
    labels = summary["similarity"]["labels"]
    cos = np.array(summary["similarity"]["cosine"])
    def short_name(l):
        return l.split("_", 1)[-1]
    short = [short_name(l) for l in labels]
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cos, cmap="viridis", aspect="equal", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, rotation=75, fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(short, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cos[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cos[i, j] < 0.7 else "black")
    ax.set_title(f"{len(labels)} 个模型两两余弦相似度 (对角线=1, 越亮越像)", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---- ported/parameterised from plot_attractor*.py ----

def attractor(summary, path: Path, group: list[tuple[str, str, str]], target_number: int,
              title: str | None = None):
    """Bar chart of top-K numbers for a hand-picked group, highlighting `target_number`.

    group: list of (model_key, short_label, color).
    """
    models = summary["models"]
    agg: Counter = Counter()
    for full, _, _ in group:
        for n in models[full]["numbers"]:
            agg[n] += 1
    top = sorted([n for n, _ in agg.most_common(15)])
    x = np.arange(len(top))
    w = 0.8 / max(1, len(group))
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (full, name, c) in enumerate(group):
        nums = models[full]["numbers"]
        n_valid = len(nums) or 1
        freq = [nums.count(n) / n_valid for n in top]
        f_target = nums.count(target_number) / n_valid
        ax.bar(x + i * w - 0.4 + w / 2, freq, w,
               label=f"{name}  ({target_number}={f_target:.0%}, unique={models[full]['stats']['unique']})",
               color=c, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in top], fontsize=10)
    ax.set_xlabel("数字 (群内合计 top-15)"); ax.set_ylabel("频率")
    ax.set_title(title or f"{target_number} 吸引子群", fontsize=12)
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---- 4-panel forgery-detection overview ----

def forgery_overview(summary, path: Path, suspect: str, official: str,
                     references: list[str] | None = None,
                     title: str | None = None):
    """4-panel forgery-detection overview (suspect vs official vs reference models)."""
    models = summary["models"]
    labels = summary["similarity"]["labels"]
    cos = np.array(summary["similarity"]["cosine"])
    references = references or []
    edges = _edges(summary)
    cent = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = _range(summary)

    def nums(m): return np.array(models[m]["numbers"])

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    ax = axes[0, 0]
    for m, c, lab in [(suspect, "#d62728", f"{suspect} (可疑)"),
                      (official, "#1f77b4", f"{official} (官方)")]:
        h, _ = np.histogram(nums(m), bins=edges)
        s = models[m]["stats"]
        ax.plot(cent, h / max(1, h.sum()), drawstyle="steps-mid", color=c, lw=2.5,
                label=f"{lab}  mode={s['mode']}")
    ax.set_title("① 可疑 vs 官方 分布", fontsize=12)
    ax.set_xlabel("数字"); ax.set_ylabel("频率"); ax.legend(fontsize=10); ax.set_xlim(lo, hi)

    ax = axes[0, 1]
    i = labels.index(suspect)
    pairs = sorted([(cos[i][k], labels[k]) for k in range(len(labels)) if k != i], reverse=True)
    names = [p[1].split("_", 1)[1] if "_" in p[1] else p[1] for p in pairs]
    vals = [p[0] for p in pairs]
    def color(n):
        if n == official.split("_", 1)[-1]:
            return "#d62728"
        for r in references:
            if r.split("_", 1)[-1] in n:
                return "#2ca02c"
        return "#999999"
    ax.barh(range(len(names)), vals, color=[color(n) for n in names])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis(); ax.set_xlabel("余弦相似度")
    ax.set_title("② 与各模型相似度 (红=官方, 绿=参考)", fontsize=12)
    ax.axvline(0.95, color="red", ls="--", lw=1.5, alpha=0.6, label="真品阈值~0.95")
    ax.legend(loc="lower right", fontsize=10)

    ax = axes[1, 0]
    keys = [suspect, official] + list(references)
    box_data = [nums(k) for k in keys if k in models]
    box_names = [k.split("_", 1)[-1] for k in keys if k in models]
    bp = ax.boxplot(box_data, tick_labels=box_names, patch_artist=True, showmeans=True)
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#2ca02c", "#8c564b"]
    for patch, c in zip(bp["boxes"], palette):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_ylabel("数字"); ax.set_title("③ 箱线图对比", fontsize=12)
    plt.setp(ax.get_xticklabels(), fontsize=10)

    ax = axes[1, 1]
    agg: Counter = Counter()
    for m in [suspect, official]:
        for n in nums(m):
            agg[n] += 1
    top = sorted([n for n, _ in agg.most_common(12)])
    x = np.arange(len(top)); w = 0.4
    for k, (m, c, lab) in enumerate([(suspect, "#d62728", "可疑"), (official, "#1f77b4", "官方")]):
        ns = nums(m); n_v = len(ns) or 1
        freq = [int(np.sum(ns == n)) / n_v for n in top]
        ax.bar(x + (k - 0.5) * w, freq, w, label=lab, color=c, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in top], fontsize=11)
    ax.set_xlabel("数字"); ax.set_ylabel("频率")
    ax.set_title("④ 高频数字对比", fontsize=12); ax.legend(fontsize=10)

    fig.suptitle(title or f"{suspect} 掺假验证 (vs {official})", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150); plt.close(fig)


# ---- convenience: render every default figure ----

def render_default_set(summary, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for fn, name in [
        (dist_overlay, "dist_overlay.png"),
        (dist_grid, "dist_grid.png"),
        (stats_bars, "stats.png"),
        (boxplot, "boxplot.png"),
        (topk, "topk.png"),
        (overview, "overview.png"),
        (similarity_full, "similarity_full.png"),
    ]:
        p = fig_dir / name
        fn(summary, p); outs.append(p)
    similarity_heatmap(summary, fig_dir / "similarity_cosine.png",
                       matrix="cosine", title="余弦相似度 (越高越像)", cmap="viridis")
    outs.append(fig_dir / "similarity_cosine.png")
    similarity_heatmap(summary, fig_dir / "similarity_js.png",
                       matrix="js", title="JS 散度 (越低越像)", cmap="magma")
    outs.append(fig_dir / "similarity_js.png")
    return outs
