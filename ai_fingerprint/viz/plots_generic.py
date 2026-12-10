"""Generic fingerprint plots for the non-random_number tasks.

Consumes the summary produced by summary._build_summary_generic (models carry
vector/counts/stats/extra). Dispatches task-specific panels for word_list
(lexical), plus shared similarity heatmaps and the clustering dendrogram.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC", "Noto Sans CJK SC", "DejaVu Sans", "Droid Sans Fallback"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402


def _short(l: str) -> str:
    return l.split("_", 1)[-1] if "_" in l else l


def _ordered(summary):
    labels = summary["similarity"]["labels"]
    order = summary.get("cluster", {}).get("order") or labels
    order = [o for o in order if o in labels]
    idx = [labels.index(o) for o in order]
    return order, idx


def _heatmap(summary, path: Path, matrix: str, title: str, cmap: str, hi_is_similar=True):
    order, idx = _ordered(summary)
    mat = np.array(summary["similarity"][matrix], dtype=float)[np.ix_(idx, idx)]
    short = [_short(o) for o in order]
    fam_of = summary.get("cluster", {}).get("family_of", {})
    n = len(order)
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * n + 4), max(7, 0.5 * n + 3)))
    im = ax.imshow(mat, cmap=cmap, aspect="equal")
    ax.set_xticks(range(n)); ax.set_xticklabels(short, rotation=75, fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{s} [{fam_of.get(o, '-')}]" for s, o in zip(short, order)], fontsize=7)
    thr = mat.mean()
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if (mat[i, j] < thr) == hi_is_similar else "black")
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _dendrogram(summary, path: Path):
    d = summary.get("cluster", {}).get("dendro")
    if not d or not d.get("icoord"):
        return None
    fig, ax = plt.subplots(figsize=(max(8, 0.4 * len(d["ivl"]) + 3), 6))
    for xs, ys in zip(d["icoord"], d["dcoord"]):
        ax.plot(xs, ys, color="#4c72b0", lw=1.3)
    ax.set_xticks([5 + 10 * i for i in range(len(d["ivl"]))])
    ax.set_xticklabels([_short(v) for v in d["ivl"]], rotation=75, fontsize=8)
    ax.set_ylabel("距离")
    crit = summary.get("cluster", {}).get("method", "")
    ax.set_title(f"层次聚类 ({summary['task']}, {crit})", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def _nearest_neighbors(summary, path: Path, K: int = 5):
    """Per-model top-K nearest neighbors, one small barh panel per model.
    Neighbors in the same family are highlighted; bar length = cosine."""
    labels = summary["similarity"]["labels"]
    if len(labels) < 2:
        return None
    cos = np.array(summary["similarity"]["cosine"], dtype=float)
    fam_of = summary.get("cluster", {}).get("family_of", {})
    order, _ = _ordered(summary)
    k = min(K, len(labels) - 1)
    ncol = 4
    nrow = (len(order) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 4.8, nrow * 2.1))
    axes = np.atleast_1d(axes).ravel()
    for pi, m in enumerate(order):
        ax = axes[pi]
        i = labels.index(m)
        sims = sorted(((cos[i][labels.index(o)], o) for o in labels if o != m),
                      reverse=True)[:k]
        vals = [s for s, _ in sims][::-1]
        names = [_short(o) for _, o in sims][::-1]
        same = [fam_of.get(o) == fam_of.get(m) for _, o in sims][::-1]
        colors = ["#4c72b0" if sf else "#c0c4cc" for sf in same]
        ax.barh(range(k), vals, color=colors, height=0.72)
        for y, (v, nm) in enumerate(zip(vals, names)):
            ax.text(0.01, y, f" {nm}", va="center", ha="left", fontsize=7.5)
            ax.text(v, y, f" {v:.2f}", va="center", ha="left", fontsize=7)
        ax.set_xlim(0, 1.12)
        ax.set_yticks([])
        ax.set_title(_short(m), fontsize=9.5, fontweight="bold", loc="left")
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[len(order):]:
        ax.axis("off")
    fig.suptitle(f"{summary['task']} — nearest neighbors per model (top-{k}; "
                 f"blue = same family, gray = cross-family; bar = cosine)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# word_list panels
# --------------------------------------------------------------------------- #

def lexical_stats(summary, path: Path):
    models = summary["models"]
    order, _ = _ordered(summary)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(order))]
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    for ax, met, title in [
        (axes[0], "vocab_size", "① 词汇量 (distinct words)"),
        (axes[1], "ttr", "② 类符/形符比 TTR (越高越多样)"),
        (axes[2], "entropy", "③ 用词分布熵 (bits)"),
    ]:
        vals = [models[m]["stats"][met] for m in order]
        ax.barh(range(len(order)), vals, color=colors)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([_short(m) for m in order], fontsize=7)
        ax.invert_yaxis(); ax.set_title(title, fontsize=11)
    fig.suptitle(f"word_list 词汇统计 ({len(order)} 模型)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(path, dpi=150); plt.close(fig)


def lexical_topwords(summary, path: Path, K: int = 30):
    """Heatmap: models × global top-K words, cell = within-model frequency."""
    models = summary["models"]
    order, _ = _ordered(summary)
    vocab = summary.get("support_labels", [])[:K]
    if not vocab:
        return None
    M = np.zeros((len(order), len(vocab)))
    for i, m in enumerate(order):
        vec = models[m]["vector"]
        M[i, :] = vec[:len(vocab)]
    fig, ax = plt.subplots(figsize=(max(10, 0.4 * len(vocab) + 3), max(6, 0.4 * len(order) + 2)))
    im = ax.imshow(M, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(vocab))); ax.set_xticklabels(vocab, rotation=75, fontsize=7)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([_short(m) for m in order], fontsize=7)
    ax.set_title(f"高频词偏好 (全局 top-{len(vocab)}, 亮=该模型高频)", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def render_set(summary, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    task = summary["task"]
    outs: list[Path] = []

    p = out_dir / "similarity_cosine.png"
    _heatmap(summary, p, "cosine", f"{task} 余弦相似度 (按聚类排序, [n]=家族)", "viridis", True)
    outs.append(p)
    p = out_dir / "similarity_js.png"
    _heatmap(summary, p, "js", f"{task} JS 散度 (越低越像)", "magma", False)
    outs.append(p)
    p = out_dir / "dendrogram.png"
    if _dendrogram(summary, p):
        outs.append(p)
    p = out_dir / "nearest_neighbors.png"
    if _nearest_neighbors(summary, p):
        outs.append(p)

    if task == "word_list":
        p = out_dir / "lexical_stats.png"; lexical_stats(summary, p); outs.append(p)
        p = out_dir / "topwords.png"
        if lexical_topwords(summary, p):
            outs.append(p)
    return outs
