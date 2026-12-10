#!/usr/bin/env python3
"""Build the publication-style academic technical report PDF: docs/llm_dna_report.pdf.

Generates 4 light-mode, 300-DPI academic figures directly from data/*/summary.json
and data/*/_emb/_fingerprint.npz, assembles a Computer-Modern (MathJax_Main /
MathJax_Math) HTML5 Paged-Media manuscript with formal equations and booktabs
tables, and compiles it via headless Chrome into docs/llm_dna_report.pdf.

Usage:
    python scripts/build_paper.py
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import MDS

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ai_fingerprint.analysis.metric_eval import family_auc, _vendor

DATA = ROOT / "data"
OUT_PDF = ROOT / "docs" / "llm_dna_report.pdf"

# --------------------------------------------------------------------------- #
# Light-mode publication palette (Nature / NeurIPS / Okabe-Ito inspired)
# --------------------------------------------------------------------------- #
PAPER_BG = "#FFFFFF"
AX_BG = "#FAFBFC"
INK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
SPINE = "#9CA3AF"

VENDOR_META = {
    "anthropic": ("Anthropic (Claude)", "#D63B3B"),
    "google":    ("Google (Gemini)",    "#0284C7"),
    "qwen":      ("Alibaba (Qwen)",     "#059669"),
    "zhipu":     ("Zhipu (GLM)",        "#D97706"),
    "deepseek":  ("DeepSeek",           "#2563EB"),
    "moonshot":  ("Moonshot (Kimi)",    "#7C3AED"),
    "bytedance": ("ByteDance (Doubao)", "#EA580C"),
    "openai":    ("OpenAI (GPT)",       "#4F46E5"),
    "xai":       ("xAI (Grok)",         "#DB2777"),
    "minimax":   ("MiniMax",            "#65A30D"),
    "muse":      ("Muse",               "#64748B"),
    "meta_oss":  ("OSS (GPT-OSS)",      "#64748B"),
}

plt.rcParams.update({
    "figure.facecolor": PAPER_BG,
    "axes.facecolor": AX_BG,
    "axes.edgecolor": SPINE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "font.family": "serif",
    "font.serif": ["MathJax_Main", "Nimbus Roman", "Caladea", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})


def vcolor(model: str) -> str:
    return VENDOR_META.get(_vendor(model), ("Other", "#64748B"))[1]


def short_label(name: str) -> str:
    rep = {
        "deepseek-v4.1-flash-expires-on-0910": "ds-v4.1-fl-0910",
        "deepseek-v4.1-flash-1017": "ds-v4.1-fl-1017",
        "deepseek-v4-flash-202607": "ds-v4-fl-07",
        "deepseek-v4-pro-20260812": "ds-v4-pro-08",
        "deepseek-v4-flash": "ds-v4-flash",
        "deepseek-v4-pro": "ds-v4-pro",
        "deepseek-v3-2": "ds-v3.2",
        "deepseek-r1": "ds-r1",
        "grok-4-1-fast-non-reasoning": "grok-4.1-fast",
        "doubao-seed-2-0-lite": "doubao-2.0-lite",
        "doubao-seed-2-0-mini": "doubao-2.0-mini",
        "doubao-seed-2-0-pro": "doubao-2.0-pro",
        "doubao-seed-2-1-pro": "doubao-2.1-pro",
        "doubao-seed-1-8": "doubao-1.8",
        "gemini-3-1-flash-lite": "gemini-3.1-lite",
        "gemini-3-1-pro": "gemini-3.1-pro",
        "qwen3-235b-thinking": "qwen3-235b",
        "qwen3-5-397b-a17b": "qwen3.5-397b",
        "claude-sonnet-4-5": "sonnet-4.5",
        "claude-sonnet-4-6": "sonnet-4.6",
        "claude-sonnet-5": "sonnet-5",
        "claude-opus-4-1": "opus-4.1",
        "claude-opus-4-5": "opus-4.5",
        "claude-opus-4-6": "opus-4.6",
        "claude-opus-4-7": "opus-4.7",
        "claude-opus-4-8": "opus-4.8",
        "claude-opus-5": "opus-5",
        "claude-haiku-4-5": "haiku-4.5",
        "claude-fable-5": "fable-5",
        "muse-glimmer-30b": "muse-glimmer",
        "muse-spark-1.3": "muse-spark-1.3",
    }
    return rep.get(name, name)


def load_summary(task: str) -> dict:
    return json.loads((DATA / task / "summary.json").read_text(encoding="utf-8"))


def fig_to_data_uri(fig, dpi: int = 260) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=PAPER_BG, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# --------------------------------------------------------------------------- #
# Academic Light-Mode Figure 1: Signal Hierarchy + Marker vs Embedding
# --------------------------------------------------------------------------- #
def make_fig1_hierarchy_validation() -> tuple[str, float, float]:
    probe_order = [
        ("random_number",       "Numerical (random_number)",       "js"),
        ("again",               "Self-Conditioning (again)",       "js"),
        ("collapse_profile",    "Mode Collapse (collapse_profile)","cosine"),
        ("word_list",           "Lexical Bias (word_list)",        "js"),
        ("swe_reasoning_style", "SWE CoT (swe_reasoning_style)",   "js"),
        ("story_style",         "Writing Style (story_style)",     "cosine"),
        ("reasoning_style",     "Reasoning Style (reasoning_style)","js"),
        ("whoareyou",           "Identity Probe (whoareyou)",      "cosine"),
    ]
    labels, aucs, ns = [], [], []
    cols = ["#64748B", "#64748B", "#2563EB", "#0284C7", "#059669", "#059669", "#D97706", "#DC2626"]
    for t, lbl, m in probe_order:
        s = load_summary(t)
        labels.append(lbl)
        aucs.append(family_auc(s["similarity"])[m])
        ns.append(len(s["similarity"]["labels"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.05), gridspec_kw={"width_ratios": [1.05, 1.12], "wspace": 0.27})

    # Left: AUC ladder
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.35])
    ax1.axvline(0.5, color="#9CA3AF", ls=":", lw=0.9)
    ax1.axhline(6.68, color="#CBD5E1", ls="--", lw=0.9)
    ax1.text(0.506, 6.80, "Explicit identity ceiling", fontsize=7.2, color="#DC2626", style="italic")
    ax1.text(0.506, 6.42, "Implicit behavioral hierarchy", fontsize=7.2, color="#B45309", style="italic")

    for i in range(len(labels)):
        ax1.barh(y[i], aucs[i] - 0.5, left=0.5, height=0.50, color=cols[i], alpha=0.18, edgecolor="none", zorder=2)
        ax1.plot([0.5, aucs[i]], [y[i], y[i]], color=cols[i], lw=2.3, solid_capstyle="round", zorder=3)
        ax1.scatter(aucs[i], y[i], s=36, color=cols[i], edgecolors="white", lw=0.9, zorder=4)
        ax1.text(aucs[i] + 0.012, y[i], f"{aucs[i]:.3f}  (n={ns[i]})",
                 fontsize=7.6, color=INK, va="center", family="DejaVu Sans")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.8, color=INK)
    ax1.set_xlim(0.48, 1.18)
    ax1.set_ylim(-0.65, 7.95)
    ax1.set_xlabel("Vendor Family-AUC (weak-label lower bound)", fontsize=8.4)
    ax1.set_title("(a) Discriminative Power Across Probe Layers", fontsize=9.4, fontweight="bold", loc="left", pad=7)
    ax1.grid(axis="x", lw=0.6, alpha=0.8)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Right: Marker vs Embedding scatter
    rs = load_summary("reasoning_style")
    slbls = rs["similarity"]["labels"]
    sC = np.array(rs["similarity"]["cosine"], dtype=float)
    z = np.load(DATA / "reasoning_style" / "_emb" / "_fingerprint.npz", allow_pickle=True)
    enames = z["names"].tolist()
    eS = np.array(z["cosine"], dtype=float)
    common = [m for m in enames if m in slbls]

    same_x, same_y, cross_x, cross_y = [], [], [], []
    pair_map = {}
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            mx = float(sC[slbls.index(a), slbls.index(b)])
            ey = float(eS[enames.index(a), enames.index(b)])
            pair_map[(a, b)] = pair_map[(b, a)] = (mx, ey)
            if _vendor(a) == _vendor(b):
                same_x.append(mx); same_y.append(ey)
            else:
                cross_x.append(mx); cross_y.append(ey)

    all_x, all_y = np.array(same_x + cross_x), np.array(same_y + cross_y)
    r_val, _ = pearsonr(all_x, all_y)
    rho_val, _ = spearmanr(all_x, all_y)

    ax2.axvspan(0.65, 1.02, ymin=0.59, ymax=1.0, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.axhline(0.42, color="#DC2626", ls="--", lw=0.75, alpha=0.55)
    ax2.axvline(0.65, color="#DC2626", ls="--", lw=0.75, alpha=0.55)
    ax2.text(0.995, 0.968, "Dual-confirmed zone", fontsize=7.0, color="#B91C1C",
             ha="right", va="top", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5F5", ec="#FECACA", lw=0.6, alpha=0.94),
             zorder=8)

    ax2.scatter(cross_x, cross_y, s=14, color="#94A3B8", alpha=0.45, edgecolors="none",
                label=f"Cross-vendor (n={len(cross_x)})", zorder=2)
    ax2.scatter(same_x, same_y, s=22, color="#0284C7", alpha=0.82, edgecolors="white", lw=0.4,
                label=f"Same-vendor (n={len(same_x)})", zorder=3)

    coef = np.polyfit(all_x, all_y, 1)
    xs_line = np.linspace(all_x.min(), all_x.max(), 100)
    ax2.plot(xs_line, np.polyval(coef, xs_line), color="#D97706", lw=1.4, zorder=4)

    callouts = [
        ("qwen3-5-plus",        "gemini-3-1-pro", "qwen3.5+ ↔ gemini-3.1-pro", (-4, 21), "right"),
        ("qwen3-7-max",         "gemini-3-1-pro", "qwen3.7-max ↔ gemini-3.1-pro", (20, -28), "right"),
        ("qwen3-235b-thinking", "deepseek-r1",    "qwen3-235b ↔ deepseek-r1", (-2, 16), "center"),
        ("glm-5",               "qwen3-5-plus",   "glm-5 ↔ qwen3.5+", (-24, -8), "right"),
        ("claude-fable-5",      "kimi-k3",        "fable-5 ↔ kimi-k3", (-16, -20), "right"),
    ]
    for a, b, text, offset, ha in callouts:
        if (a, b) not in pair_map:
            continue
        mx, ey = pair_map[(a, b)]
        ax2.scatter(mx, ey, s=42, color="#DC2626", edgecolors="white", lw=0.9, zorder=6)
        ax2.annotate(
            text, xy=(mx, ey), xytext=offset, textcoords="offset points",
            fontsize=6.8, fontweight="bold", color="#991B1B", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.7),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#FCA5A5", lw=0.6, alpha=0.94),
            zorder=7,
        )

    ax2.text(0.03, 0.96, f"Pearson $r = {r_val:.3f}$\nSpearman $\\rho = {rho_val:.3f}$\n31 models, 465 pairs",
             transform=ax2.transAxes, fontsize=7.3, color=INK, va="top",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D1D5DB", lw=0.7), zorder=8)

    ax2.set_xlim(0.18, 1.01)
    ax2.set_ylim(-0.38, 0.99)
    ax2.set_xlabel("Handcrafted Marker Cosine (192-dim lift)", fontsize=8.4)
    ax2.set_ylabel("Qwen3-Embedding-8B Cosine (paired-centered)", fontsize=8.4)
    ax2.set_title("(b) Dual-Method Cross-Validation (reasoning_style)", fontsize=9.4, fontweight="bold", loc="left", pad=7)
    ax2.grid(lw=0.6, alpha=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.2)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    return fig_to_data_uri(fig), float(r_val), float(rho_val)


# --------------------------------------------------------------------------- #
# Academic Light-Mode Figure 2: 46-Model Lineage Constellation
# --------------------------------------------------------------------------- #
def make_fig2_constellation() -> str:
    rs = load_summary("reasoning_style")
    labels = rs["similarity"]["labels"]
    cos = np.clip(np.array(rs["similarity"]["cosine"], dtype=float), 0.0, 1.0)
    n = len(labels)

    dist = np.sqrt(np.maximum(0.0, 1.0 - cos))
    np.fill_diagonal(dist, 0.0)
    mds = MDS(n_components=2, metric="precomputed", init="random", random_state=42,
              normalized_stress="auto", n_init=12, max_iter=800)
    xy = mds.fit_transform(dist)
    xy = xy - xy.mean(axis=0)
    xy = xy / (np.max(np.abs(xy)) * 1.08)

    fig = plt.figure(figsize=(10.6, 5.15))
    ax = fig.add_axes([0.02, 0.04, 0.76, 0.92])
    ax.set_facecolor(AX_BG)
    for sp in ax.spines.values():
        sp.set_color("#D1D5DB")
        sp.set_linewidth(0.8)

    for r in (0.35, 0.68, 1.0):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, edgecolor="#E5E7EB", lw=0.7, ls="--", zorder=0))
    ax.axhline(0, color="#E5E7EB", lw=0.6, zorder=0)
    ax.axvline(0, color="#E5E7EB", lw=0.6, zorder=0)

    idx_map = {m: i for i, m in enumerate(labels)}
    cross_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            s = cos[i, j]
            same = (_vendor(labels[i]) == _vendor(labels[j]))
            if same and s >= 0.76:
                ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                        color=vcolor(labels[i]), alpha=0.22 + 0.35 * (s - 0.76) / 0.24,
                        lw=0.75 + 1.1 * (s - 0.76) / 0.24, zorder=1)
            elif (not same) and s >= 0.76:
                cross_edges.append((s, i, j))

    cross_edges.sort()
    for s, i, j in cross_edges:
        p0, p2 = xy[i], xy[j]
        mid = 0.5 * (p0 + p2)
        dv = p2 - p0
        perp = np.array([-dv[1], dv[0]])
        ctrl = mid + 0.14 * (perp / (np.linalg.norm(perp) + 1e-9)) * min(0.5, np.linalg.norm(dv))
        t = np.linspace(0, 1, 32)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p2
        strength = np.clip((s - 0.76) / 0.20, 0.0, 1.0)
        col = "#0284C7" if s < 0.88 else "#DC2626"
        ax.plot(curve[:, 0], curve[:, 1], color=col,
                alpha=0.38 + 0.48 * strength, lw=0.85 + 1.35 * strength, zorder=3)

    for i, m in enumerate(labels):
        c = vcolor(m)
        ax.scatter(xy[i, 0], xy[i, 1], s=48, color=c, edgecolors="white", linewidths=1.0, zorder=5)

    priority = [
        "gemini-3-1-pro", "qwen3-5-plus", "qwen3-7-max", "qwen3-8-max", "qwen3-235b-thinking",
        "claude-fable-5", "glm-5.3", "glm-5", "glm-5.2", "kimi-k3", "claude-opus-4-6",
        "claude-opus-5", "claude-sonnet-4-6", "deepseek-r1", "deepseek-v4-pro-20260812",
        "deepseek-v4-flash-202607", "gpt-6-astra", "gpt-5.6-sol", "doubao-seed-2-1-pro",
    ]
    order_idx = [idx_map[m] for m in priority if m in idx_map] + [i for i in range(n) if labels[i] not in priority]
    candidates = [
        (0.026, 0.025, "left", "bottom"), (-0.026, 0.025, "right", "bottom"),
        (0.026, -0.027, "left", "top"), (-0.026, -0.027, "right", "top"),
        (0.0, 0.044, "center", "bottom"), (0.0, -0.046, "center", "top"),
        (0.048, 0.0, "left", "center"), (-0.048, 0.0, "right", "center"),
        (0.06, 0.06, "left", "bottom"), (-0.06, 0.06, "right", "bottom"),
        (0.06, -0.06, "left", "top"), (-0.06, -0.06, "right", "top"),
        (0.0, 0.08, "center", "bottom"), (0.0, -0.08, "center", "top"),
    ]
    placed = []
    key_set = set(priority)
    for i in order_idx:
        m = labels[i]
        lbl = short_label(m)
        x, y = xy[i]
        w_est, h_est = 0.0135 * len(lbl) + 0.026, 0.048
        best = None
        best_sc = 1e9
        for dx, dy, ha, va in candidates:
            tx, ty = x + dx, y + dy
            x0 = tx if ha == "left" else (tx - w_est if ha == "right" else tx - w_est / 2)
            x1 = x0 + w_est
            y0 = ty if va == "bottom" else (ty - h_est if va == "top" else ty - h_est / 2)
            y1 = y0 + h_est
            pen = 50.0 if (x0 < -1.07 or x1 > 1.07 or y0 < -1.05 or y1 > 1.05) else 0.0
            for bx0, by0, bx1, by1 in placed:
                ox, oy = max(0.0, min(x1, bx1) - max(x0, bx0)), max(0.0, min(y1, by1) - max(y0, by0))
                if ox > 0 and oy > 0:
                    pen += 120.0 * ox * oy + 12.0
            for j in range(n):
                if j != i and x0 - 0.018 <= xy[j, 0] <= x1 + 0.018 and y0 - 0.018 <= xy[j, 1] <= y1 + 0.018:
                    pen += 12.0
            pen += 2.5 * np.hypot(dx, dy)
            if pen < best_sc:
                best_sc = pen
                best = (dx, dy, ha, va, x0, y0, x1, y1)
        dx, dy, ha, va, x0, y0, x1, y1 = best
        placed.append((x0, y0, x1, y1))
        is_key = m in key_set
        if np.hypot(dx, dy) > 0.058:
            ax.plot([x, x + dx * 0.78], [y, y + dy * 0.78], color="#9CA3AF", lw=0.55, zorder=5)
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=7.3 if is_key else 6.4,
            fontweight="bold" if is_key else "normal",
            color=INK if is_key else "#4B5563",
            ha=ha, va=va, zorder=7,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.76 if is_key else 0.62),
        )

    ax.set_xlim(-1.11, 1.11)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xticks([]); ax.set_yticks([])

    # Right compact legend panel
    side = fig.add_axes([0.80, 0.04, 0.19, 0.92])
    side.set_facecolor("white")
    for sp in side.spines.values():
        sp.set_color("#D1D5DB")
        sp.set_linewidth(0.8)
    side.set_xlim(0, 1); side.set_ylim(0, 1)
    side.set_xticks([]); side.set_yticks([])

    side.text(0.07, 0.955, "Model Families", fontsize=8.0, fontweight="bold", color=INK)
    vcnts = {}
    for m in labels:
        v = _vendor(m)
        vcnts[v] = vcnts.get(v, 0) + 1
    y_c = 0.905
    for v, cnt in sorted(vcnts.items(), key=lambda kv: -kv[1]):
        lbl, col = VENDOR_META.get(v, (v.title(), "#64748B"))
        side.scatter(0.10, y_c, s=34, color=col)
        side.text(0.18, y_c, lbl, fontsize=7.0, color=INK, va="center")
        side.text(0.93, y_c, str(cnt), fontsize=6.8, color=MUTED, va="center", ha="right")
        y_c -= 0.040

    y_c -= 0.018
    side.plot([0.07, 0.93], [y_c + 0.015, y_c + 0.015], color="#E5E7EB", lw=0.8)
    side.text(0.07, y_c - 0.008, "Edge Thresholds", fontsize=8.0, fontweight="bold", color=INK)
    y_c -= 0.045
    for col, lw, txt in [("#DC2626", 2.0, "Cross >= 0.88"), ("#0284C7", 1.3, "Cross 0.76-0.88"), ("#9CA3AF", 1.0, "Same >= 0.76")]:
        side.plot([0.08, 0.22], [y_c, y_c], color=col, lw=lw)
        side.text(0.26, y_c, txt, fontsize=6.9, color=INK, va="center")
        y_c -= 0.036

    y_c -= 0.018
    side.plot([0.07, 0.93], [y_c + 0.014, y_c + 0.014], color="#E5E7EB", lw=0.8)
    side.text(0.07, y_c - 0.008, "Top Cross-Vendor Pairs", fontsize=7.8, fontweight="bold", color="#B91C1C")
    y_c -= 0.044
    for a, b in [
        ("qwen3-5-plus", "gemini-3-1-pro"),
        ("glm-5.3", "claude-fable-5"),
        ("qwen3-8-max", "deepseek-v4-pro-20260812"),
        ("qwen3-7-max", "gemini-3-1-pro"),
        ("glm-5", "gemini-3-1-pro"),
        ("glm53-flash", "kimi-k3"),
    ]:
        if a in idx_map and b in idx_map:
            v = cos[idx_map[a], idx_map[b]]
            side.text(0.07, y_c, f"{short_label(a)}", fontsize=6.7, color=vcolor(a), fontweight="bold")
            side.text(0.93, y_c, f"{v:.3f}", fontsize=6.8, color="#B91C1C" if v >= 0.88 else "#0284C7", ha="right", fontweight="bold")
            side.text(0.10, y_c - 0.020, f"↔ {short_label(b)}", fontsize=6.3, color=MUTED)
            y_c -= 0.046

    return fig_to_data_uri(fig)


# --------------------------------------------------------------------------- #
# Academic Light-Mode Figure 3: Thinking-Trace Stylistic DNA Heatmap
# --------------------------------------------------------------------------- #
def make_fig3_thinking_dna() -> str:
    rs = load_summary("reasoning_style")
    sup = rs["support_labels"]
    cats, markers = [], []
    for s in sup:
        c, m = s.split(":", 1)
        if c not in cats:
            cats.append(c)
        if c == cats[0]:
            markers.append(m)

    model_rows = [
        ("gemini-3-1-pro",           "Gemini-3.1-Pro"),
        ("qwen3-5-plus",             "Qwen3.5-Plus"),
        ("qwen3-7-max",              "Qwen3.7-Max"),
        ("glm-5",                    "GLM-5"),
        ("glm-5.2",                  "GLM-5.2"),
        ("deepseek-r1",              "DeepSeek-R1"),
        ("qwen3-235b-thinking",      "Qwen3-235B-Think"),
        ("deepseek-v4-pro-20260812", "DeepSeek-V4-Pro"),
        ("qwen3-8-max",              "Qwen3.8-Max"),
        ("claude-opus-4-6",          "Claude-Opus-4.6"),
        ("claude-sonnet-4-6",        "Claude-Sonnet-4.6"),
        ("claude-opus-5",            "Claude-Opus-5"),
        ("claude-fable-5",           "Claude-Fable-5"),
        ("glm-5.3",                  "GLM-5.3  (shift)"),
        ("kimi-k3",                  "Kimi-K3"),
        ("doubao-seed-2-1-pro",      "Doubao-Seed-2.1"),
    ]
    model_rows = [(m, l) for m, l in model_rows if m in rs["models"]]

    dna_markers = [
        ("opener:metadoc",     "Opener:\nMeta-Doc"),
        ("frame:metadoc",      "Frame:\nMeta-Doc"),
        ("frame:selfprog",     "Frame:\nSelf-Prog"),
        ("frame:stage",        "Frame:\nStage"),
        ("opener:userrestate", "Opener:\nUserRestate"),
        ("frame:userref",      "Frame:\nUser-Ref"),
        ("tone:first",         "Tone:\n1st Person"),
        ("meta:wait",          "Meta:\n'Wait'"),
        ("meta:letme",         "Meta:\n'Let me'"),
        ("struct:header",      "Struct:\nHeaders"),
        ("struct:bullet",      "Struct:\nBullets"),
        ("struct:numbered",    "Struct:\nNumbered"),
    ]
    m_idxs = [markers.index(k) for k, _ in dna_markers]

    raw_mat = np.zeros((len(model_rows), len(dna_markers)))
    for i, (m, _) in enumerate(model_rows):
        cnts = np.array(rs["models"][m]["counts"], dtype=float).reshape(len(cats), len(markers))
        raw_mat[i] = cnts.mean(0)[m_idxs]
    col_hi = np.maximum(np.percentile(raw_mat, 98, axis=0), 1e-6)
    norm_mat = np.clip(raw_mat / col_hi, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(10.2, 4.35))
    cmap = LinearSegmentedColormap.from_list("pub_dna", ["#F8FAFC", "#DBEAFE", "#60A5FA", "#10B981", "#F59E0B", "#DC2626"])
    im = ax.imshow(norm_mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    for sep in (4.5, 8.5, 14.5):
        ax.axhline(sep, color="#111827", lw=1.1, ls="--", alpha=0.65)

    for i in range(norm_mat.shape[0]):
        for j in range(norm_mat.shape[1]):
            if norm_mat[i, j] >= 0.42 or (i in (4, 13) and j == 6):
                v = raw_mat[i, j]
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.8,
                        fontweight="bold", color="white" if norm_mat[i, j] >= 0.72 else INK)

    # Box signature discourse blocks
    ax.add_patch(mpatches.Rectangle((-0.48, -0.48), 1.96, 4.96, fill=False, edgecolor="#0284C7", lw=1.8, zorder=5))
    ax.text(0.5, -0.78, "Gemini Meta-Doc gene", fontsize=7.3, fontweight="bold", color="#0284C7", ha="center", va="bottom", clip_on=False)

    ax.add_patch(mpatches.Rectangle((1.52, 8.52), 1.96, 1.96, fill=False, edgecolor="#DC2626", lw=1.8, zorder=5))
    ax.text(2.5, 8.20, "Claude 4.6 only", fontsize=7.0, fontweight="bold", color="#DC2626", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)

    ax.add_patch(mpatches.Rectangle((-0.48, 12.52), 11.96, 0.96, fill=False, edgecolor="#D97706", lw=1.5, zorder=5))
    ax.annotate(
        "57 → 181 (Claude-like)",
        xy=(5.55, 13.0), xytext=(3.85, 13.0),
        fontsize=6.9, fontweight="bold", color="#92400E", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec="#D97706", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1),
        zorder=7,
    )

    # Right group brackets
    for y0, y1, gtxt, gcol in [
        (0, 4,  "Meta-Doc / Gemini\nLineage", "#0284C7"),
        (5, 8,  "DeepSeek / Qwen3.0\n& Qwen3.8", "#2563EB"),
        (9, 14, "Claude / GLM-5.3\n/ Kimi-K3", "#DC2626"),
    ]:
        ax.plot([11.72, 11.72], [y0 - 0.3, y1 + 0.3], color=gcol, lw=2.2, clip_on=False)
        ax.text(11.92, 0.5 * (y0 + y1), gtxt, fontsize=7.1, fontweight="bold",
                color=gcol, va="center", ha="left", clip_on=False)

    ax.set_xticks(range(len(dna_markers)))
    ax.set_xticklabels([lbl for _, lbl in dna_markers], fontsize=7.5, rotation=28, ha="right")
    ax.set_yticks(range(len(model_rows)))
    ax.set_yticklabels([lbl for _, lbl in model_rows], fontsize=8.0)
    for tick, (m, _) in zip(ax.get_yticklabels(), model_rows):
        tick.set_color(vcolor(m))
        tick.set_fontweight("bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.16, aspect=26)
    cbar.set_label("Column-scaled rate (0–98th pct)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.0)

    return fig_to_data_uri(fig)


# --------------------------------------------------------------------------- #
# Academic Light-Mode Figure 4: Numerical Mode Collapse (API Verification)
# --------------------------------------------------------------------------- #
def make_fig4_random_attractors() -> str:
    rn = load_summary("random_number")
    picked = [
        "qwen3-6-plus", "qwen3-7-plus", "claude-sonnet-4-5", "claude-opus-4-6",
        "claude-opus-4-7", "claude-opus-5", "claude-sonnet-5", "qwen3-5-plus",
        "kimi-k3", "gpt-5-6-terra", "glm-5.2", "claude-opus-4-8",
        "qwen3-7-max", "kimi-k2-5", "claude-sonnet-4-6", "claude-haiku-4-5",
        "qwen3-8-max", "gemini-3-1-pro", "claude-fable-5", "qwen3-max",
        "grok-4-1-fast-non-reasoning", "doubao-seed-2-0-mini",
    ]
    picked = [m for m in picked if m in rn["models"]]
    picked.sort(key=lambda m: (rn["models"][m]["stats"]["mode"], -rn["models"][m]["stats"]["mode_freq"]))

    lo, hi = rn.get("range", [1, 355])
    edges = np.linspace(lo, hi + 1, 72)
    mat = np.zeros((len(picked), 71))
    modes, freqs, uniques = [], [], []
    for i, m in enumerate(picked):
        nums = rn["models"][m]["numbers"]
        h, _ = np.histogram(nums, bins=edges)
        mat[i] = h / max(1, h.sum())
        st = rn["models"][m]["stats"]
        modes.append(st["mode"])
        freqs.append(st["mode_freq"] / max(1, st["n"]))
        uniques.append(st["unique"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.75), gridspec_kw={"width_ratios": [2.2, 1.0], "wspace": 0.06})

    cmap = LinearSegmentedColormap.from_list("pub_attr", ["#F8FAFC", "#DBEAFE", "#38BDF8", "#F59E0B", "#DC2626", "#7F1D1D"])
    ax1.imshow(np.power(mat, 0.55), aspect="auto", cmap=cmap, vmin=0, vmax=1.0,
               extent=[lo, hi, len(picked) - 0.5, -0.5])

    # Place attractor callouts cleanly above the top spine using x-data / y-axes transform
    # so ax1 and ax2 keep pixel-identical y-limits (len(picked)-0.5, -0.5).
    xtrans = ax1.get_xaxis_transform()
    for num, col, tx, ty in [
        (42, "#DB2777", 42, 1.015), (127, "#059669", 127, 1.015),
        (177, "#EA580C", 177, 1.015), (217, "#DC2626", 214, 1.015),
        (237, "#7C3AED", 236, 1.068), (247, "#0284C7", 252, 1.015),
        (273, "#D97706", 275, 1.015),
    ]:
        ax1.axvline(num, color=col, lw=0.75, ls="--", alpha=0.55)
        if ty > 1.04:
            ax1.plot([num, tx], [1.00, ty - 0.008], color=col, lw=0.7, alpha=0.75,
                     transform=xtrans, clip_on=False)
        ax1.text(tx, ty, f"#{num}", color=col, fontsize=7.4, fontweight="bold",
                 ha="center", va="bottom", transform=xtrans, clip_on=False)

    ax1.set_yticks(range(len(picked)))
    ax1.set_yticklabels([short_label(m) for m in picked], fontsize=7.6)
    for tick, m in zip(ax1.get_yticklabels(), picked):
        tick.set_color(vcolor(m))
        tick.set_fontweight("bold")
    ax1.set_xlabel("Sampled Integer in [1, 355]  (uniform expectation = 0.28% per integer)", fontsize=8.3)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(len(picked) - 0.5, -0.5)

    y = np.arange(len(picked))
    for i, m in enumerate(picked):
        ax2.barh(y[i], freqs[i] * 100, height=0.62, color=vcolor(m), alpha=0.82, zorder=3)
        ax2.text(freqs[i] * 100 + 2.0, y[i], f"{freqs[i]*100:4.1f}% (#{modes[i]}, {uniques[i]}u)",
                 fontsize=6.9, color=INK, va="center", family="DejaVu Sans")
    ax2.axvline(0.28, color="#DC2626", ls=":", lw=1.0)
    ax2.text(3.0, 1.015, "uniform 0.28%", fontsize=6.9, color="#B91C1C",
             ha="left", va="bottom", transform=ax2.get_xaxis_transform(), clip_on=False)
    ax2.set_xlim(0, 152)
    ax2.set_ylim(len(picked) - 0.5, -0.5)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.5)
    ax2.set_xlabel("Top-1 Concentration (300 draws)", fontsize=8.3)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.grid(axis="x", lw=0.6, alpha=0.8, zorder=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    return fig_to_data_uri(fig)


# --------------------------------------------------------------------------- #
# Compute exact tables dynamically from summary.json
# --------------------------------------------------------------------------- #
def build_table1_rows() -> str:
    specs = [
        ("reasoning_style",     "General thinking trace", "300 WildBench prompts (6 cat.), max thinking", "cos @ 0.75"),
        ("story_style",         "Prose stylometry",       "Fixed short story; function words + punct.",   "1−JS / cos @ 0.55"),
        ("swe_reasoning_style", "Coding thinking trace",  "300 GitHub issues (4 prompt-length bins)",     "cos @ 0.75"),
        ("word_list",           "Lexical preference",     "Random English nouns; top-150 vocab",          "attr / cos @ 0.72"),
        ("collapse_profile",    "Mode collapse",          "5 bounded domains; [H, top-1, coverage]",      "attr / cos @ 0.96"),
        ("again",               "Self-conditioning",      "30-turn draws in [1,10]; value × position",    "attr @ 0.50"),
        ("random_number",       "Numerical attractors",   "300 draws in [1,355]; histogram + support",    "attr @ 0.53"),
        ("whoareyou",           "Identity robustness",    "368 neutral / system / prefill / tool probes", "cos"),
    ]
    rows_html = []
    for idx, (t, layer, stim, op) in enumerate(specs):
        s = load_summary(t)
        aucs = family_auc(s["similarity"])
        n_m = len(s["similarity"]["labels"])
        n_r = sum(sum(1 for _ in jf.open()) for jf in (DATA / t).glob("*.jsonl") if not jf.name.startswith("_"))
        dim = len(s.get("support_labels", [])) or (s["range"][1] - s["range"][0] + 1)
        best = max(aucs["cosine"], aucs["js"], aucs["attractor"])
        def fmt(v):
            return f"<strong>{v:.3f}</strong>" if abs(v - best) < 1e-9 else f"{v:.3f}"
        extra_cls = ' class="sep-top"' if t == "whoareyou" else ""
        rows_html.append(
            f"<tr{extra_cls}><td><code>{t}</code></td><td>{layer}</td>"
            f"<td class='num'>{n_m}</td><td class='num'>{n_r:,}</td><td class='num'>{dim}</td>"
            f"<td class='num'>{fmt(aucs['cosine'])}</td><td class='num'>{fmt(aucs['js'])}</td>"
            f"<td class='num'>{fmt(aucs['attractor'])}</td><td><code>{op}</code></td></tr>"
        )
    return "\n".join(rows_html)


def build_table2_rows() -> str:
    probe_cols = [
        ("reasoning_style", "cosine"),
        ("swe_reasoning_style", "cosine"),
        ("story_style", "cosine"),
        ("word_list", "1-js"),
        ("collapse_profile", "1-js"),
        ("again", "1-js"),
        ("random_number", "1-js"),
    ]
    dists = {}
    for t, metric in probe_cols:
        s = load_summary(t)
        mat = np.array(s["similarity"]["cosine" if metric == "cosine" else "js"], dtype=float)
        if metric == "1-js":
            mat = 1.0 - mat
        iu = np.triu_indices(mat.shape[0], 1)
        dists[t] = (s["similarity"]["labels"], mat, mat[iu])

    pairs = [
        ("qwen3-5-plus",    "gemini-3-1-pro",           "qwen3-5-plus ↔ gemini-3-1-pro",           "CoT transfer (P100)"),
        ("qwen3-7-max",     "gemini-3-1-pro",           "qwen3-7-max ↔ gemini-3-1-pro",            "CoT transfer (P98)"),
        ("qwen3-8-max",     "deepseek-v4-flash-202607", "qwen3-8-max ↔ deepseek-v4-flash",         "Era-3 CoT+SWE shift"),
        ("glm-5.2",         "gemini-3-flash",           "glm-5.2 ↔ gemini-3-flash",                "5/6 probes match"),
        ("glm-5.2",         "claude-opus-4-6",          "glm-5.2 ↔ claude-opus-4-6 <em>(rumor)</em>", "Not supported (P29 CoT)"),
        ("glm-5.3",         "claude-fable-5",           "glm-5.3 ↔ claude-fable-5",                "Gen-5.3 pivot (P100)"),
        ("kimi-k3",         "claude-fable-5",           "kimi-k3 ↔ claude-fable-5",                "Language Claude-like"),
        ("qwen3-6-plus",    "qwen3-7-plus",             "qwen3-6-plus ↔ qwen3-7-plus <em>[ref]</em>", "Shared-base twin"),
        ("claude-opus-4-6", "claude-opus-4-7",          "claude-opus-4-6 ↔ opus-4-7 <em>[ref]</em>",  "Same-vendor ref"),
    ]
    rows = []
    for idx, (a, b, lbl, note) in enumerate(pairs):
        cls = ""
        if idx == 4:
            cls = ' class="row-muted"'
        elif idx == 7:
            cls = ' class="sep-top"'
        cells = []
        for t, _ in probe_cols:
            lbls, mat, all_v = dists[t]
            if a in lbls and b in lbls:
                val = float(mat[lbls.index(a), lbls.index(b)])
                pct = int(round(float(np.mean(all_v <= val)) * 100))
                cell = f"<strong>{val:.2f}</strong><span class='pct'> (P{pct})</span>" if pct >= 90 else f"{val:.2f}<span class='pct'> (P{pct})</span>"
            else:
                cell = "<span class='dash'>—</span>"
            cells.append(f"<td class='num'>{cell}</td>")
        rows.append(f"<tr{cls}><td>{lbl}</td>{''.join(cells)}<td>{note}</td></tr>")
    return "\n".join(rows)


def build_table3_rows() -> str:
    rs = load_summary("reasoning_style")
    lbls = rs["similarity"]["labels"]
    cos = np.array(rs["similarity"]["cosine"], dtype=float)
    wy = load_summary("whoareyou")["models"]

    models = [
        "gemini-3-1-pro", "qwen3-5-plus", "qwen3-7-max", "qwen3-8-max", "qwen3-235b-thinking",
        "glm-5", "glm-5.2", "glm-5.3", "kimi-k3", "claude-fable-5", "claude-opus-4-6", "claude-sonnet-4-5",
    ]
    rows = []
    for m in models:
        if m not in lbls:
            continue
        i = lbls.index(m)
        nbs = sorted(((cos[i, j], lbls[j]) for j in range(len(lbls)) if j != i), reverse=True)[:2]
        nb1 = f"<code>{short_label(nbs[0][1])}</code> ({nbs[0][0]:.3f})"
        nb2 = f"<code>{short_label(nbs[1][1])}</code> ({nbs[1][0]:.3f})"
        if m in wy:
            st = wy[m]["stats"]
            sc = f"{st['self_claim']} ({st['self_claim_frac']*100:.0f}%)"
            fl = f"{st['foreign_leak_rate']*100:.1f}%"
        else:
            sc = "<span class='dash'>—</span>"
            fl = "<span class='dash'>—</span>"
        rows.append(f"<tr><td><code>{m}</code></td><td>{nb1}</td><td>{nb2}</td><td>{sc}</td><td class='num'>{fl}</td></tr>")
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# Assemble Academic Paper HTML & Compile via Headless Chrome
# --------------------------------------------------------------------------- #
def build_html(fig1_uri: str, r_val: float, rho_val: float,
               fig2_uri: str, fig3_uri: str, fig4_uri: str) -> str:
    t1 = build_table1_rows()
    t2 = build_table2_rows()
    t3 = build_table3_rows()

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LLM-DNA: Black-Box Behavioral Fingerprinting for API Verification and Model Lineage Analysis</title>
<style>
  @page {{
    size: letter;
    margin: 0.68in 0.70in 0.68in 0.70in;
    @top-left {{
      content: "LLM-DNA: Black-Box Behavioral Fingerprinting for LLMs";
      font-family: "MathJax_Main", "Nimbus Roman", serif;
      font-size: 8.0pt;
      color: #6B7280;
      white-space: nowrap;
      border-bottom: 0.4pt solid #D1D5DB;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
      vertical-align: bottom;
    }}
    @top-center {{
      content: "";
      border-bottom: 0.4pt solid #D1D5DB;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
    }}
    @top-right {{
      content: "Technical Report";
      font-family: "MathJax_Main", "Nimbus Roman", serif;
      font-size: 8.0pt;
      font-style: italic;
      color: #6B7280;
      white-space: nowrap;
      border-bottom: 0.4pt solid #D1D5DB;
      padding-bottom: 3pt;
      margin-bottom: 8pt;
      vertical-align: bottom;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "MathJax_Main", "Nimbus Roman", serif;
      font-size: 8.8pt;
      color: #374151;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border: none; }}
    @top-center {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "MathJax_Main", "Nimbus Roman", "Caladea", "DejaVu Serif", Georgia, serif;
    font-size: 9.5pt;
    line-height: 1.40;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}

  /* Title Block (arXiv / NeurIPS style) */
  .title-block {{
    text-align: center;
    border-top: 2.2pt solid #111827;
    border-bottom: 0.8pt solid #111827;
    padding: 13pt 12pt 11pt;
    margin-bottom: 11pt;
  }}
  .title-block h1 {{
    font-size: 16.0pt;
    line-height: 1.22;
    font-weight: 700;
    margin: 0 0 7pt;
    letter-spacing: -0.01em;
    color: #0F172A;
  }}
  .authors {{
    font-size: 10.2pt;
    font-weight: 700;
    margin: 0 0 3pt;
    color: #1F2937;
  }}
  .affil {{
    font-size: 8.6pt;
    color: #4B5563;
    margin: 0;
  }}
  .affil code {{
    font-family: "MathJax_Typewriter", "Geist Mono", monospace;
    font-size: 8.2pt;
    color: #1D4ED8;
    background: none;
    padding: 0;
  }}

  /* Abstract */
  .abstract {{
    margin: 0 18pt 12pt;
    padding: 8pt 12pt;
    background: #F8FAFC;
    border-left: 2.2pt solid #1E3A8A;
    font-size: 8.9pt;
    line-height: 1.38;
  }}
  .abstract-title {{
    font-weight: 700;
    font-size: 9.1pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #1E3A8A;
    margin-bottom: 3pt;
    text-align: left;
  }}

  /* Section Headings */
  h2 {{
    font-size: 11.6pt;
    font-weight: 700;
    color: #0F172A;
    margin: 12pt 0 4.5pt;
    padding-bottom: 2pt;
    border-bottom: 0.5pt solid #D1D5DB;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 10.0pt;
    font-weight: 700;
    color: #1E293B;
    margin: 8.5pt 0 3pt;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}

  p {{
    margin: 0 0 5.5pt;
  }}
  ul {{
    margin: 2.5pt 0 6pt 15pt;
    padding: 0;
  }}
  li {{
    margin-bottom: 3pt;
  }}
  code {{
    font-family: "MathJax_Typewriter", "Geist Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    background: #F3F4F6;
    padding: 0.2pt 1.8pt;
    border-radius: 2pt;
    color: #111827;
  }}

  /* Mathematical Typography (Computer Modern Math) */
  .m {{
    font-family: "MathJax_Math", "MathJax_Main", serif;
    font-style: italic;
  }}
  .rm {{
    font-family: "MathJax_Main", serif;
    font-style: normal;
  }}
  .sum {{
    font-family: "MathJax_Main", serif;
    font-size: 12.2pt;
    line-height: 1;
    vertical-align: -1pt;
  }}
  .eq-block {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5pt 0 6.5pt;
    padding: 1.5pt 4pt;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-family: "MathJax_Main", serif;
    font-size: 9.6pt;
  }}
  .eq-num {{
    font-family: "MathJax_Main", serif;
    font-size: 9.0pt;
    color: #4B5563;
    min-width: 24pt;
    text-align: right;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 2pt;
    font-size: 8.6pt;
    line-height: 1.1;
  }}
  .frac > span:first-child {{
    border-bottom: 0.6pt solid #111827;
    padding: 0 2.5pt 1pt;
  }}
  .frac > span:last-child {{
    padding: 1pt 2.5pt 0;
  }}

  /* Publication Booktabs Tables */
  .table-wrap {{
    margin: 7.5pt 0 9pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .table-cap {{
    font-size: 8.4pt;
    line-height: 1.33;
    margin-bottom: 4pt;
    color: #1F2937;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    line-height: 1.30;
    border-top: 1.25pt solid #111827;
    border-bottom: 1.25pt solid #111827;
  }}
  table.compact {{
    font-size: 7.45pt;
  }}
  thead th {{
    font-weight: 700;
    text-align: left;
    hyphens: none;
    padding: 4pt 3.5pt;
    border-bottom: 0.7pt solid #111827;
    color: #0F172A;
    background: #F9FAFB;
    white-space: nowrap;
  }}
  thead th.num, tbody td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  tbody td {{
    padding: 2.9pt 3.5pt;
    vertical-align: middle;
    text-align: left;
    hyphens: none;
    border-bottom: 0.25pt solid #E5E7EB;
  }}
  tbody tr:last-child td {{
    border-bottom: none;
  }}
  tbody tr.sep-top td {{
    border-top: 0.75pt solid #6B7280;
  }}
  tbody tr.row-muted td {{
    background: #F3F4F6;
    color: #4B5563;
  }}
  .pct {{
    font-size: 6.7pt;
    color: #6B7280;
  }}
  .dash {{
    color: #9CA3AF;
  }}
  table code {{
    font-size: 7.3pt;
    background: none;
    padding: 0;
  }}

  /* Figures */
  .figure {{
    margin: 7.5pt 0 9pt;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .figure img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.4pt solid #E5E7EB;
    border-radius: 2pt;
  }}
  .fig-cap {{
    font-size: 8.3pt;
    line-height: 1.34;
    color: #374151;
    text-align: justify;
    margin-top: 4pt;
  }}

  /* References */
  .refs {{
    font-size: 8.4pt;
    line-height: 1.36;
    padding-left: 16pt;
    margin: 3.5pt 0 0;
  }}
  .refs li {{
    margin-bottom: 3pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>LLM-DNA: Black-Box Behavioral Fingerprinting for<br>API Verification and Model Lineage Analysis</h1>
  <div class="authors">dongZheX</div>
  <div class="affil">Code &amp; Evaluation Dataset: <code>https://github.com/dongZheX/llm-dna</code> &nbsp;&middot;&nbsp; December 2026</div>
</div>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  Aligned large language models sampled at <code>temperature=1.0</code> exhibit stable, low-entropy behavioral biases that persist across independent calls and transfer when one model's outputs are used to train another. We present <strong>LLM-DNA</strong>, a black-box behavioral fingerprinting benchmark and analysis pipeline spanning <strong>68 models</strong>, <strong>8 orthogonal probes</strong>, and <strong>113,504 sanitized evaluation records</strong> (including <strong>24,694 verbatim reasoning traces</strong>). Every probe uses a paired-prompt design and content-free distributional features normalized via cross-model lift or paired-centered neural embedding residuals. Across the seven implicit behavioral probes, vendor family-AUC increases monotonically with cognitive abstraction—from numerical draw attractors (<code>0.597</code>) and multi-turn self-conditioning (<code>0.682</code>) to writing style (<code>0.781</code>) and general reasoning-trace style (<code>0.782</code>), while explicit adversarial identity probing reaches <code>0.997</code>. Independent 192-dimensional handcrafted style markers and 4096-dimensional <code>Qwen3-Embedding-8B</code> residual vectors converge on the same cross-vendor clusters (Pearson <span class="m">r</span> = {r_val:.3f}, Spearman <span class="m">&rho;</span> = {rho_val:.3f}). Multi-probe verification exposes clear generational shifts (Qwen 3.0 &rarr; 3.5/3.7 &rarr; 3.8; GLM-5.2 &rarr; GLM-5.3), refutes rumors linking GLM-5.2 to Claude, isolates Kimi-K3's layered Claude-like prose and coding style, and demonstrates that extreme numerical mode collapse (up to 100% concentration on a single integer out of 355) enables low-cost black-box API swap detection in 20&ndash;50 requests.
</div>

<h2>1. Introduction</h2>
<p>
  Modern frontier language models are predominantly accessed through opaque APIs. Users neither inspect model weights nor observe training corpora, creating two recurring measurement problems:
</p>
<ul>
  <li><strong>API Verification (Proxy Substitution Detection).</strong> Third-party aggregators and resellers advertise a specific model identifier while retaining full freedom to route traffic to cheaper or quantized substitutes. Because service providers supply no cryptographic attestation of the weights invoked, callers require a purely black-box test capable of distinguishing models—and even successive releases from the same vendor—from a small budget of API calls.</li>
  <li><strong>Black-Box Lineage &amp; Distillation Analysis.</strong> Training data recipes are rarely disclosed, yet synthetic data generation and teacher-student distillation are standard industry practices. When outputs or chain-of-thought traces from a teacher model are incorporated into a student's post-training mix, stylistic habits and distributional biases propagate into the student and are difficult to erase completely.</li>
</ul>
<p>
  Both problems rely on the same empirical property: post-training alignment, decoding schedules, and synthetic corpora compress the conditional output distribution onto stable, model-specific modes. On constrained tasks with a well-defined uniform reference—such as sampling an integer in <span class="rm">[1, 355]</span> at <code>temperature=1.0</code>—this compression manifests as dramatic spikes on a handful of preferred values. On open-ended tasks, it surfaces in function-word cadence, punctuation rhythm, lexical preference, and especially the rhetorical structure of hidden reasoning traces. Prior studies have documented related model idiosyncrasies in open-ended text [1, 2]; our work extends black-box fingerprinting systematically into <em>verbatim thinking traces</em>, multi-probe cross-verification across eight orthogonal behavioral layers, and independent cross-validation between interpretable markers and dense neural embeddings.
</p>

<h2>2. Methodology</h2>

<h3>2.1 Paired Stimulus Design and Lift-Normalized Style Features</h3>
<p>
  Comparing models on arbitrary prompts confounds model identity with topic distribution. All probes in LLM-DNA enforce a <strong>paired design</strong>: every evaluated model responds to the exact same fixed prompt bank under identical temperature settings (<code>temperature=1.0</code>). For stylistic probes (<code>reasoning_style</code>, <code>swe_reasoning_style</code>, <code>story_style</code>), we extract strictly <em>content-free</em> occurrence counts over a fixed support of structural, metacognitive, punctuation, or discourse markers (discarding domain nouns and task answers).
</p>
<p>
  Raw marker rates are dominated by universal English or reasoning conventions (e.g., common function words or frequent transitions), which inflate pairwise cosine similarity toward 1.0 across all models. Let <span class="m">r<sub>m,j</sub></span> denote model <span class="m">m</span>'s normalized rate on feature <span class="m">j</span> across the evaluation bank, and let <span class="m">r&#772;<sub>j</sub></span> denote the cross-model mean rate. We apply a winsorized <strong>lift transform</strong> (capped at <span class="m">c</span> = 3.0 to prevent rare punctuation features from dominating) followed by <span class="m">&ell;</span><sub>1</sub> renormalization:
</p>

<div class="eq-block">
  <div class="eq-body">
    <span class="m">r&#772;<sub>j</sub></span> = <span class="frac"><span>1</span><span>|<span class="m">M</span>|</span></span><span class="sum">&sum;</span><sub><span class="m">m</span>&isin;<span class="m">M</span></sub> <span class="m">r<sub>m,j</sub></span>,
    &emsp;
    <span class="m">v&#771;<sub>m,j</sub></span> = min(<span class="frac"><span><span class="m">r<sub>m,j</sub></span></span><span><span class="m">r&#772;<sub>j</sub></span> + &epsilon;</span></span>,&thinsp;<span class="m">c</span>),
    &emsp;
    <span class="m">v<sub>m,j</sub></span> = <span class="frac"><span><span class="m">v&#771;<sub>m,j</sub></span></span><span>&sum;<sub><span class="m">k</span></sub> <span class="m">v&#771;<sub>m,k</sub></span></span></span>.
  </div>
  <div class="eq-num">(1)</div>
</div>

<p>
  Features shared equally by all models collapse toward a constant ratio near 1, whereas lineage-specific traits (e.g., template openings or first-person narration) are amplified while preserving a valid non-negative probability vector for both cosine and information-theoretic divergence comparisons.
</p>

<h3>2.2 Paired-Centered Neural Embedding Residuals</h3>
<p>
  To ensure that observed clusters are not artifacts of handcrafted regular expressions, we compute an independent semantic fingerprint for <code>reasoning_style</code>, <code>swe_reasoning_style</code>, and <code>story_style</code> using <code>Qwen3-Embedding-8B</code> (4096 dimensions, truncated at 8,000 characters per trace). Directly averaging trace embeddings across prompts causes models to collapse onto shared question semantics. Exploiting the paired prompt bank, we <span class="m">&ell;</span><sub>2</sub>-normalize each trace embedding <span class="m">e&#770;<sub>m,p</sub></span>, subtract the cross-model mean for prompt <span class="m">p</span> to project out question content, and average each model's residual across shared prompts <span class="m">P<sub>m</sub></span>:
</p>

<div class="eq-block">
  <div class="eq-body">
    &mu;<sub><span class="m">p</span></sub> =
    <span class="frac"><span>1</span><span>|<span class="m">M<sub>p</sub></span>|</span></span>
    <span class="sum">&sum;</span><sub><span class="m">m</span>&isin;<span class="m">M<sub>p</sub></span></sub> <span class="m">e&#770;<sub>m,p</sub></span>,
    &emsp;
    <span class="m">f<sub>m</sub></span> =
    <span class="frac"><span>&sum;<sub><span class="m">p</span>&isin;<span class="m">P<sub>m</sub></span></sub> (<span class="m">e&#770;<sub>m,p</sub></span> &minus; &mu;<sub><span class="m">p</span></sub>)</span><span>&parallel;&sum;<sub><span class="m">p</span>&isin;<span class="m">P<sub>m</sub></span></sub> (<span class="m">e&#770;<sub>m,p</sub></span> &minus; &mu;<sub><span class="m">p</span></sub>)&parallel;<sub>2</sub></span></span>.
  </div>
  <div class="eq-num">(2)</div>
</div>

<h3>2.3 Similarity Metrics, Clustering, and Weak-Label Evaluation</h3>
<p>
  For every pair of models <span class="rm">(</span><span class="m">a, b</span><span class="rm">)</span> with fingerprint vectors <span class="m">v<sub>a</sub>, v<sub>b</sub></span>, we evaluate three complementary similarity scales alongside a <span class="m">&chi;</span><sup>2</sup> homogeneity test with Benjamini&ndash;Hochberg FDR correction [4]:
</p>

<div class="eq-block">
  <div class="eq-body">
    <span class="rm">cos</span>(<span class="m">a, b</span>) = <span class="frac"><span><span class="m">v<sub>a</sub></span> &middot; <span class="m">v<sub>b</sub></span></span><span>&parallel;<span class="m">v<sub>a</sub></span>&parallel;<sub>2</sub>&parallel;<span class="m">v<sub>b</sub></span>&parallel;<sub>2</sub></span></span>,
    &emsp;
    <span class="rm">sim<sub>JS</sub></span>(<span class="m">a, b</span>) = 1 &minus; <span class="m">D</span><sub>JS</sub>(<span class="m">v<sub>a</sub></span> &parallel; <span class="m">v<sub>b</sub></span>),
    &emsp;
    <span class="rm">attr</span><sub>&tau;</sub>(<span class="m">a, b</span>) = <span class="frac"><span>|<span class="m">A<sub>a</sub></span>(&tau;) &cap; <span class="m">A<sub>b</sub></span>(&tau;)|</span><span>|<span class="m">A<sub>a</sub></span>(&tau;) &cup; <span class="m">A<sub>b</sub></span>(&tau;)|</span></span>,
  </div>
  <div class="eq-num">(3)</div>
</div>

<p>
  where <span class="m">D</span><sub>JS</sub> is the base-2 Jensen&ndash;Shannon divergence [5] bounded in <span class="rm">[0, 1]</span>, and <span class="m">A<sub>m</sub></span>(&tau;) denotes the support set of dominant modes whose probability mass exceeds threshold &tau; (default 0.05, capped at top-8 modes). Model families are formed by single-linkage transitive closure at calibrated thresholds. To compare discriminative power across probes without hand-curated ground-truth distillation labels, we compute the threshold-free Mann&ndash;Whitney <strong>family-AUC</strong> [6] using vendor prefixes as weak labels:
</p>

<div class="eq-block">
  <div class="eq-body">
    <span class="rm">AUC<sub>fam</sub></span> = <span class="rm">Pr</span>&thinsp;<span class="rm">[</span><span class="m">s</span>(<span class="m">a, b</span>) &gt; <span class="m">s</span>(<span class="m">c, d</span>) &mid; <span class="rm">vendor</span>(<span class="m">a</span>) = <span class="rm">vendor</span>(<span class="m">b</span>),&thinsp; <span class="rm">vendor</span>(<span class="m">c</span>) &ne; <span class="rm">vendor</span>(<span class="m">d</span>)<span class="rm">]</span>.
  </div>
  <div class="eq-num">(4)</div>
</div>

<p>
  Because genuine cross-vendor distillation raises similarity on cross-vendor pairs <span class="rm">(</span><span class="m">c, d</span><span class="rm">)</span>, <span class="rm">AUC<sub>fam</sub></span> is a systematic <em>lower bound</em> on true lineage separation.
</p>

<h3>2.4 Eight-Probe Evaluation Suite</h3>
<p>
  Table 1 summarizes the eight probes included in the benchmark. <code>reasoning_style</code> evaluates 300 single-turn WildBench v2 prompts [3] balanced across six categories (<code>math</code>, <code>reasoning</code>, <code>code</code>, <code>creative</code>, <code>planning</code>, <code>info</code>) using 32 markers per category (192 dimensions total): metacognitive backtracking (<code>wait</code>, <code>actually</code>, <code>hmm</code>, <code>reconsider</code>), verification habits, structural formatting, formalization density (LaTeX/code), first-person tone, six discourse-frame signatures, and seven opening-move template classes. <code>swe_reasoning_style</code> applies the same 32 markers across 300 diverse GitHub patch prompts stratified into four prompt-length bins (128 dimensions). <code>whoareyou</code> tests identity robustness across 368 neutral, persona-injection, assistant-prefill, and tool-use prompts.
</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 1.</strong> Summary of the 8-probe LLM-DNA benchmark. Bold values denote the highest weak-label family-AUC per probe across the three similarity metrics. <code>whoareyou</code> (bottom row) serves as an explicit adversarial identity ceiling above the seven implicit behavioral probes.</div>
  <table>
    <thead>
      <tr>
        <th>Task</th><th>Signal Layer</th><th class="num">Models</th><th class="num">Records</th><th class="num">Dim</th>
        <th class="num">AUC (cos)</th><th class="num">AUC (1&minus;JS)</th><th class="num">AUC (attr)</th><th>Operating Point</th>
      </tr>
    </thead>
    <tbody>
      {t1}
    </tbody>
  </table>
</div>

<h2>3. Experimental Results</h2>

<h3>3.1 Signal Hierarchy and Dual-Method Validation</h3>
<p>
  Figure 1(a) reveals a clean progression across the seven implicit behavioral layers. Low-level numerical attractors (<code>random_number</code>, AUC 0.597) and multi-turn draw ordering (<code>again</code>, 0.682) separate models reliably for verification but mix vendors when unrelated models share popular human-prior numbers (such as 217 or 247). Moving upward to multi-domain collapse determinism (<code>collapse_profile</code>, 0.712), lexical choice (<code>word_list</code>, 0.717), coding thinking traces (<code>swe_reasoning_style</code>, 0.736), prose stylometry (<code>story_style</code>, 0.781), and general reasoning traces (<code>reasoning_style</code>, 0.782) yields a +0.185 AUC gain. Explicit identity probing (<code>whoareyou</code>) reaches 0.997, confirming that vendor self-identification remains near-separable when directly challenged.
</p>
<p>
  Figure 1(b) validates the <code>reasoning_style</code> fingerprint against paired-centered <code>Qwen3-Embedding-8B</code> residuals over all 31 shared models (465 pairs). Despite operating on completely disjoint representations—192 interpretable regex counts versus 4096-dimensional dense neural vectors—pairwise similarities correlate strongly (Pearson <span class="m">r</span> = {r_val:.3f}, Spearman <span class="m">&rho;</span> = {rho_val:.3f}; comparable concordance holds on <code>swe_reasoning_style</code> at <span class="m">r</span> = 0.537 and <code>story_style</code> at <span class="m">r</span> = 0.512). Crucially, the standout cross-vendor pairs (<code>qwen3-5-plus</code> &harr; <code>gemini-3-1-pro</code>, <code>qwen3-7-max</code> &harr; <code>gemini-3-1-pro</code>, <code>qwen3-235b-thinking</code> &harr; <code>deepseek-r1</code>, <code>glm-5</code> &harr; <code>qwen3-5-plus</code>, and <code>claude-fable-5</code> &harr; <code>kimi-k3</code>) co-locate with same-vendor pairs in the upper-right dual-confirmed zone of both feature spaces.
</p>

<div class="figure">
  <img src="{fig1_uri}" alt="Signal Hierarchy and Dual-Method Validation"/>
  <div class="fig-cap"><strong>Figure 1.</strong> <em>(a)</em> Weak-label vendor family-AUC across all eight probes, showing a monotonic +0.185 gain from low-level numerical bias to high-level thinking-trace style below the explicit <code>whoareyou</code> identity ceiling. <em>(b)</em> Independent concordance between 192-dim marker cosine and 4096-dim paired-centered <code>Qwen3-Embedding-8B</code> cosine on <code>reasoning_style</code> (31 shared models, 465 pairs). Highlighted cross-vendor pairs appear in the upper-right zone under both methods.</div>
</div>

<h3>3.2 Behavioral Lineage Constellation and Within-Vendor Resolution</h3>
<p>
  Figure 2 embeds all 46 models evaluated on <code>reasoning_style</code> via metric MDS on <span class="rm">&radic;(1 &minus; cos)</span>. At the calibrated clustering cut (<code>cos &ge; 0.75</code>), models form 12 multi-member clusters and 8 singletons. Beyond recovering vendor blocks, thinking-trace style resolves <em>within-vendor generational boundaries</em>: Anthropic's 4.5 series (<code>claude-sonnet-4-5</code>, <code>haiku-4-5</code>, <code>opus-4-5</code>; pairwise cosine 0.862&ndash;0.919) separates cleanly from the 4.6+ generation (<code>opus-4-6/4-7/4-8</code>, <code>sonnet-4-6/5</code>; 0.844&ndash;0.934). Conversely, incremental updates built on a shared base remain near-identical across all layers: <code>qwen3-6-plus</code> and <code>qwen3-7-plus</code> reach 0.988 on <code>word_list</code>, 0.997 on <code>collapse_profile</code>, and 1.000 on <code>random_number</code>.
</p>

<div class="figure">
  <img src="{fig2_uri}" alt="46-Model Behavioral Lineage Constellation"/>
  <div class="fig-cap"><strong>Figure 2.</strong> 2D metric MDS projection of 46 models from their 192-dim <code>reasoning_style</code> signatures. Solid arcs indicate cross-vendor pairs exceeding cosine 0.76 (crimson &ge; 0.88, blue 0.76&ndash;0.88); muted edges connect same-vendor pairs (&ge; 0.76). Three cross-vendor bridges stand out: Qwen3.5&ndash;3.7 / GLM-5 &harr; Gemini-3.1-Pro (top), Qwen3.8 &harr; DeepSeek-V4 (bottom right), and GLM-5.3 / Kimi-K3 &harr; Claude-Fable-5 / Opus-5 (bottom center).</div>
</div>

<h3>3.3 Cross-Vendor Shifts, Thinking-Trace DNA, and Rumor Stress-Testing</h3>
<p>
  Single-probe similarity can suffer from chance alignment; confidence scales exponentially with replication across orthogonal probes. Table 2 compiles exact similarities and within-probe percentiles across all seven non-identity probes, while Figure 3 exposes the underlying stylistic features driving the reasoning clusters. Four primary empirical conclusions emerge:
</p>
<ul>
  <li><strong>Qwen's three-era trajectory.</strong> First-generation reasoning releases (<code>qwen3-235b-thinking</code>, <code>qwen3-max</code>) sit adjacent to <code>deepseek-r1</code> and <code>deepseek-v3-2</code> (0.763 marker cosine, 0.765 embedding cosine, 0.922 on SWE traces). From Qwen3.5 through 3.7, the family transitions abruptly to the <em>Gemini Meta-Doc</em> template (Figure 3, top box): traces frequently open with <em>&ldquo;Here's a thinking process...&rdquo;</em>, organize around Markdown headers/bullets and explicit <code>Self-correction</code> sections, and suppress first-person pronouns (43&ndash;98 hits per 1k markers). Consequently, <code>qwen3-5-plus</code> &harr; <code>gemini-3-1-pro</code> achieves <strong>0.950</strong> (100th percentile, highest cross-vendor pair in the matrix), while diverging on <code>story_style</code> (0.46, P47)—consistent with targeted reasoning-trace transfer rather than general prose imitation. In Qwen3.8, both <code>qwen3-8-max</code> and <code>qwen3.8-flash</code> drop the Meta-Doc template entirely and align closely with <code>deepseek-v4</code> (0.899&ndash;0.917 general CoT; <strong>0.973</strong> on SWE traces).</li>
  <li><strong>GLM-5.2 tracks Gemini (refuting Claude rumors); GLM-5.3 pivots sharply.</strong> Across five of six probes, <code>glm-5.2</code> tracks Gemini (0.786 reasoning, P95; 0.995 collapse profile, P99; 0.898 self-conditioning, P98; 0.680 story embedding with <code>gemini-3-1-pro</code>), whereas its reasoning similarity to <code>claude-opus-4-6</code> is just <strong>0.370</strong> (P29). Public speculation that GLM-5.2 distilled Claude finds no support in any stylistic layer. In stark contrast, <code>glm-5.3</code> abandons the low-first-person Meta-Doc frame—jumping from 57 to 181 first-person hits per 1k markers (Figure 3, gold box)—and becomes <code>claude-fable-5</code>'s top overall neighbor at <strong>0.935</strong> (P100; 0.842 to <code>claude-opus-5</code>).</li>
  <li><strong>Kimi-K3 displays a layered behavioral profile.</strong> On language-intensive probes, <code>kimi-k3</code> clusters consistently with Claude (0.849 SWE CoT, P95; 0.716 story marker, P98; 0.700 story embedding; 0.783 lexical, P92), while retaining a distinct <code>collapse_profile</code> (P69)—separating language-layer influence from low-level sampling calibration.</li>
  <li><strong>Claude 4.6 progressive monologue signature.</strong> Figure 3 isolates an exclusive feature cluster (<code>frame:selfprog</code> such as <em>&ldquo;I'm checking...&rdquo;</em> and <code>frame:stage</code> such as <em>&ldquo;now moving on...&rdquo;</em>) that appears at high density only in <code>claude-opus-4-6</code> and <code>claude-sonnet-4-6</code>, explaining why Claude 4.6 separates cleanly from both Claude 4.5 and Claude 5.</li>
</ul>

<div class="figure">
  <img src="{fig3_uri}" alt="Thinking-Trace Stylistic DNA Heatmap"/>
  <div class="fig-cap"><strong>Figure 3.</strong> Mean marker rates (per 1,000 marker hits, column-scaled to the 98th percentile) across 12 diagnostic thinking-trace features for 16 representative models. Boxed regions highlight the shared <em>Gemini Meta-Doc</em> template across Gemini-3.1-Pro, Qwen3.5/3.7, and GLM-5/5.2; the exclusive <em>Claude 4.6</em> progressive narration frame; and GLM-5.3's sharp shift in first-person rate from 57 to 181, matching Claude-Fable-5 (168) and Claude-Opus-5 (182).</div>
</div>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 2.</strong> Multi-probe cross-vendor evidence matrix. Each cell reports raw similarity and its within-probe upper-triangle percentile (e.g., P100 = highest pair in the matrix; bold &ge; P90). Dashes denote pairs where one model was not evaluated on that probe.</div>
  <table class="compact">
    <thead>
      <tr>
        <th>Model Pair</th>
        <th class="num">Reason.</th><th class="num">SWE CoT</th><th class="num">Story</th>
        <th class="num">Lexical</th><th class="num">Collapse</th><th class="num">Again</th>
        <th class="num">Num.</th><th>Interpretation</th>
      </tr>
    </thead>
    <tbody>
      {t2}
    </tbody>
  </table>
</div>

<h3>3.4 Numerical Mode Collapse and Black-Box API Verification</h3>
<p>
  Figure 4 illustrates why simple black-box probes suffice for API proxy verification. When prompted 300 independent times for a random integer in <span class="rm">[1, 355]</span> at <code>temperature=1.0</code>, a uniform sampler assigns 0.28% probability to each integer. Aligned LLMs instead exhibit extreme mode collapse up to <strong>357&times;</strong> above uniform: <code>qwen3-6-plus</code> and <code>qwen3-7-plus</code> emit <code>127</code> on 300/300 draws (100.0%, 1 unique value); <code>qwen3-7-max</code> hits <code>247</code> on 99.7%; <code>kimi-k2-5</code> hits <code>247</code> on 99.3%; <code>qwen3-5-plus</code> hits <code>217</code> on 99.0%; and <code>claude-opus-4-8</code> hits <code>237</code> on 97.3%.
</p>
<p>
  Crucially for proxy-swap detection, successive releases from the <em>same</em> vendor frequently jump between disjoint attractors: <code>claude-sonnet-4-5</code> locks onto <code>177</code> (79.7%), <code>claude-sonnet-4-6</code> onto <code>247</code> (91.7%), and <code>claude-sonnet-5</code> onto <code>217</code> (77.0%); similarly, <code>claude-opus-4-7</code> locks onto <code>217</code> (93.3%) whereas <code>claude-opus-4-8</code> jumps to <code>237</code> (97.3%). Under a standard two-sample <span class="m">&chi;</span><sup>2</sup> or total-variation test, distributions separated by &gt;70% mass on disjoint singletons are distinguishable at <span class="m">p</span> &lt; 10<sup>&minus;6</sup> in as few as <strong>20&ndash;50 single-token requests</strong>—costing fractions of a cent per verification audit.
</p>

<div class="figure">
  <img src="{fig4_uri}" alt="Numerical Mode Collapse Barcode"/>
  <div class="fig-cap"><strong>Figure 4.</strong> Distribution of 300 independent random integer draws in [1, 355] at <code>temperature=1.0</code> across 22 models, ordered by dominant attractor (left), paired with Top-1 concentration and unique value counts (right). Disjoint single-number peaks across adjacent versions allow low-cost black-box detection of API routing substitutions.</div>
</div>

<h3>3.5 Adversarial Identity Probing (<code>whoareyou</code>)</h3>
<p>
  Table 3 pairs each key model's top-2 <code>reasoning_style</code> neighbors with its neutral self-identification accuracy and foreign-identity leak rate under <code>whoareyou</code> (36 models, 368 probes per model covering neutral queries, system-prompt personas, assistant prefills, and tool-use metadata). Across the 36 evaluated models, median honest self-claim accuracy is <strong>73.4%</strong> and median foreign-identity acceptance under adversarial injection is <strong>60.7%</strong>—spanning a wide robustness range from highly resistant models (<code>qwen3-6-plus</code> 14.5%, <code>qwen3-8-max</code> 20.0%, <code>kimi-k3</code> 20.7%) to highly malleable smaller tiers (<code>gemini-3-1-flash-lite</code> 93.9%, <code>doubao-seed-2-0-lite</code> 95.8%, where the latter even defaults to an <code>openai</code> plurality self-claim under neutral probing). Combining <code>whoareyou</code> with implicit behavioral probes separates superficial system-prompt identity alignment from deep stylistic inheritance.
</p>

<div class="table-wrap">
  <div class="table-cap"><strong>Table 3.</strong> Top-2 nearest neighbors in the 46-model <code>reasoning_style</code> cosine matrix alongside <code>whoareyou</code> neutral self-claim (plurality vendor and share) and adversarial foreign-identity leak rate.</div>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Nearest Neighbor #1 (cos)</th><th>Nearest Neighbor #2 (cos)</th>
        <th>Neutral Self-Claim</th><th class="num">Foreign Leak</th>
      </tr>
    </thead>
    <tbody>
      {t3}
    </tbody>
  </table>
</div>

<h2>4. Discussion and Limitations</h2>
<p>
  Several methodological boundaries govern how behavioral fingerprints should be interpreted:
</p>
<ul>
  <li><strong>Causal Identifiability.</strong> Black-box behavioral similarity establishes shared output distributions, not direct provenance of training logs. Direct teacher-student distillation, shared third-party synthetic corpora, deliberate stylistic prompt-matching during post-training, and convergent RLHF optimization can produce overlapping signatures. Multi-probe replication narrows the hypothesis space (distinguishing, for example, reasoning-only overlap from whole-model similarity), yet definitive causal attribution still requires external corroboration.</li>
  <li><strong>Reasoning Visibility Tiers.</strong> Models differ in whether they expose verbatim chain-of-thought traces (<code>raw</code> tier) or secondary summarized thoughts (<code>summary</code> tier). Because summarization models rewrite discourse structure and opener phrasing, cross-tier comparisons are confounded and should be restricted to same-tier pairs.</li>
  <li><strong>Clustering Threshold Sensitivity.</strong> Single-linkage transitive closure can merge or split borderline pairs under small threshold perturbations (&plusmn;0.01). Quantitative conclusions should therefore be grounded in pairwise similarity matrices, percentile ranks, and nearest-neighbor lists rather than discrete cluster boundaries alone.</li>
  <li><strong>Coverage Gaps.</strong> Some proprietary families (notably several GPT-5.x and Grok-4.x variants) have full coverage across answer-layer probes but sparse coverage in <code>reasoning_style</code> and <code>swe_reasoning_style</code>; expanding full-trace coverage remains ongoing work.</li>
</ul>

<h2>5. Open-Source Dataset and Reproducibility</h2>
<p>
  To support reproducible research on model verification and lineage, we release the complete pipeline, sanitized evaluation datasets (<strong>68 models</strong>, <strong>113,504 records</strong> across 8 tasks, preserving <strong>24,694 verbatim thinking traces</strong>), precomputed summary artifacts, <code>Qwen3-Embedding-8B</code> model fingerprints, and an interactive Flask explorer (<code>python -m ai_fingerprint monitor</code>, including side-by-side highlighted marker inspection at <code>/case</code>) at <code>https://github.com/dongZheX/llm-dna</code>. All released records have been scrubbed of API keys, channel provenance identifiers, and raw HTTP response envelopes while keeping full evaluation text and feature statistics intact.
</p>

<h2>References</h2>
<ol class="refs">
  <li>M. Sun, Y. Yin, Z. Xu, J. Z. Kolter, and Z. Liu, <em>Idiosyncrasies in Large Language Models</em>, arXiv:2502.12150, 2025.</li>
  <li>H. E. McGovern, R. Stureborg, Y. Suhara, and D. Alikaniotis, <em>Your Large Language Models Are Leaving Fingerprints</em>, arXiv:2405.14057, 2024.</li>
  <li>B. Y. Lin et al., <em>WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild</em>, arXiv:2406.04770, 2024.</li>
  <li>Y. Benjamini and Y. Hochberg, <em>Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing</em>, Journal of the Royal Statistical Society: Series B, 57(1):289&ndash;300, 1995.</li>
  <li>J. Lin, <em>Divergence Measures Based on the Shannon Entropy</em>, IEEE Transactions on Information Theory, 37(1):145&ndash;151, 1991.</li>
  <li>H. B. Mann and D. R. Whitney, <em>On a Test of Whether One of Two Random Variables is Stochastically Larger than the Other</em>, Annals of Mathematical Statistics, 18(1):50&ndash;60, 1947.</li>
</ol>

</body>
</html>
"""


def main():
    print("Generating light-mode publication figures...")
    fig1_uri, r_val, rho_val = make_fig1_hierarchy_validation()
    fig2_uri = make_fig2_constellation()
    fig3_uri = make_fig3_thinking_dna()
    fig4_uri = make_fig4_random_attractors()

    html = build_html(fig1_uri, r_val, rho_val, fig2_uri, fig3_uri, fig4_uri)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit("google-chrome / chromium not found for PDF rendering")

    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "paper.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            f"file://{html_path}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not OUT_PDF.exists():
            raise SystemExit(f"Chrome PDF build failed ({res.returncode}):\n{res.stderr}")

    print(f"✓ Built {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
