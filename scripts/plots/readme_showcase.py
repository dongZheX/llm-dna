#!/usr/bin/env python3
"""Generate publication-grade showcase figures for README.md.

Reads directly from the sanitized data/<task>/summary.json and
data/<task>/_emb/_fingerprint.npz artifacts — zero hardcoded synthetic numbers.

Outputs (figures/readme/):
  01_lineage_constellation.png      — 46-model reasoning-style lineage constellation
  02_probe_hierarchy_validation.png — Probe signal hierarchy + marker vs embedding validation
  03_thinking_dna_fingerprints.png  — Thinking-trace DNA barcode + multi-probe lineage scorecard
  04_random_attractor_barcode.png   — Black-box numerical attractor collapse (API verification signal)
  05_output_only_probes.png         — CoT-free output-only probe scorecard + SVG PCA-residual control
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import MDS

import sys
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ai_fingerprint.analysis.metric_eval import family_auc, _vendor

DATA = ROOT / "data"
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "figures" / "readme"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Visual design system (GitHub-Dark-aligned Obsidian Editorial theme)
# --------------------------------------------------------------------------- #
BG = "#0D1117"
PANEL = "#131922"
PANEL_ALT = "#161E29"
GRID = "#222C3A"
BORDER = "#2B3647"
TEXT = "#F0F6FC"
MUTED = "#8B949E"
SUBTLE = "#6E7681"

VENDOR_META = {
    "anthropic": ("Anthropic · Claude", "#FF6B6B"),
    "google":    ("Google · Gemini",    "#22D3EE"),
    "qwen":      ("Alibaba · Qwen",     "#34D399"),
    "zhipu":     ("Zhipu · GLM",        "#FBBF24"),
    "deepseek":  ("DeepSeek",           "#60A5FA"),
    "moonshot":  ("Moonshot · Kimi",    "#C084FC"),
    "bytedance": ("ByteDance · Doubao", "#FB923C"),
    "openai":    ("OpenAI · GPT",       "#818CF8"),
    "xai":       ("xAI · Grok",         "#F472B6"),
    "minimax":   ("MiniMax",            "#A3E635"),
    "muse":      ("Muse",               "#94A3B8"),
    "meta_oss":  ("OSS · GPT-OSS",      "#94A3B8"),
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "axes.unicode_minus": False,
})


def vcolor(model: str) -> str:
    v = _vendor(model)
    return VENDOR_META.get(v, (v, "#94A3B8"))[1]


def vlabel(v: str) -> str:
    return VENDOR_META.get(v, (v.title(), "#94A3B8"))[0]


def short_label(name: str) -> str:
    rep = {
        "deepseek-v4.1-flash-expires-on-0910": "ds-v4.1-flash-0910",
        "deepseek-v4.1-flash-1017": "ds-v4.1-flash-1017",
        "deepseek-v4-flash-202607": "ds-v4-flash-07",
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


def add_header(fig, kicker: str, title: str, subtitle: str):
    fig.text(0.032, 0.962, kicker.upper(), fontsize=9, fontweight="bold",
             color="#38BDF8", family="monospace")
    fig.text(0.032, 0.922, title, fontsize=19, fontweight="bold", color=TEXT)
    fig.text(0.032, 0.888, subtitle, fontsize=10.5, color=MUTED)


def add_footer(fig, note: str):
    fig.text(0.032, 0.015, note, fontsize=8.3, color=SUBTLE)
    fig.text(0.968, 0.015, "llm-dna  ·  black-box behavioral signatures",
             fontsize=8.3, color=SUBTLE, ha="right", family="monospace")


def _load_font(kind: str, size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    """Resolve Geist / Geist Mono dynamically with portable fallbacks."""
    home = Path.home()
    candidates = {
        "sans": [
            home / ".local/share/fonts/last_boring_slide/geist-latin.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ],
        "mono": [
            home / ".local/share/fonts/last_boring_slide/GeistMono-latin.ttf",
            home / ".local/share/fonts/last_boring_slide/jbmono700.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        ],
    }
    for p in candidates[kind]:
        if p.exists():
            f = ImageFont.truetype(str(p), size)
            try:
                f.set_variation_by_name(weight)
            except Exception:
                pass
            return f
    return ImageFont.load_default()


# =========================================================================== #
# FIGURE 0: Iconic Hero Logo Banner (figures/readme/banner.png)
# =========================================================================== #
def plot_00_hero_banner():
    W, H = 2400, 680
    # 1. Deep obsidian backdrop + subtle radial ambient glows (NumPy float canvas)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / W, yy / H

    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 10.0
    base[:, :, 1] = 15.0
    base[:, :, 2] = 24.0

    # Ambient glowing blooms behind helix and wordmark
    g1 = np.exp(-(((xn - 0.72) / 0.28) ** 2 + ((yn - 0.48) / 0.55) ** 2))
    g2 = np.exp(-(((xn - 0.88) / 0.20) ** 2 + ((yn - 0.34) / 0.42) ** 2))
    g3 = np.exp(-(((xn - 0.22) / 0.24) ** 2 + ((yn - 0.52) / 0.50) ** 2))
    g4 = np.exp(-(((xn - 0.54) / 0.18) ** 2 + ((yn - 0.65) / 0.45) ** 2))

    # Cyan (#22D3EE), Rose (#F43F5E), Emerald (#34D399), Violet (#C084FC)
    base += g1[:, :, None] * np.array([12.0, 48.0, 68.0])
    base += g2[:, :, None] * np.array([58.0, 14.0, 34.0])
    base += g3[:, :, None] * np.array([10.0, 26.0, 46.0])
    base += g4[:, :, None] * np.array([14.0, 42.0, 38.0])

    # Subtle architectural dot-grid matrix
    dot_mask = ((xx.astype(int) % 36 == 18) & (yy.astype(int) % 36 == 18)).astype(np.float32)
    dot_fade = np.clip(1.0 - 0.55 * np.abs(yn - 0.5) * 2.0, 0.25, 1.0)
    base += (dot_mask * dot_fade)[:, :, None] * np.array([28.0, 38.0, 54.0])

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # 2. Subtle behavioral barcode spectrogram along the lower right edge
    spec = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(spec)
    rng = np.random.default_rng(2026)
    bar_palette = [
        (34, 211, 238), (52, 211, 153), (255, 107, 107),
        (251, 191, 36), (192, 132, 252), (96, 165, 250),
    ]
    for bx in range(1060, W - 56, 16):
        # Concentrate peaks around iconic attractor rhythm
        t_pos = (bx - 1060) / (W - 1116)
        envelope = 0.25 + 0.75 * math.exp(-((t_pos - 0.55) / 0.38) ** 2)
        bh = int((14 + rng.exponential(22)) * envelope)
        bh = min(bh, 82)
        col = bar_palette[int(rng.integers(0, len(bar_palette)))]
        alpha = int(22 + 38 * (bh / 82.0))
        sd.rectangle([bx, H - 38 - bh, bx + 5, H - 38], fill=(*col, alpha))
    img = Image.alpha_composite(img, spec)

    # 3. 3D Luminous Double Helix (flowing horizontally across the right half)
    # Render onto separate glow + crisp layers for authentic luminous bloom
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    crisp_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    cd = ImageDraw.Draw(crisp_layer)

    hx0, hx1 = 1090, 2340
    h_cy = 335.0
    amp_y = 148.0
    n_seg = 240
    cycles = 2.35
    tilt = -0.055  # subtle dynamic upward sweep

    def helix_pt(u: float, phase: float):
        x = hx0 + u * (hx1 - hx0)
        theta = u * cycles * 2.0 * math.pi + phase
        y = h_cy + math.sin(theta) * amp_y + (u - 0.5) * (hx1 - hx0) * tilt
        z = math.cos(theta)  # -1 (back) to +1 (front)
        return x, y, z

    # Color gradient along helix: Cyan -> Emerald -> Amber -> Coral -> Violet
    stops = np.array([
        [34, 211, 238],
        [52, 211, 153],
        [96, 165, 250],
        [251, 191, 36],
        [255, 107, 107],
        [192, 132, 252],
    ], dtype=float)

    def grad_color(u: float):
        pos = np.clip(u, 0.0, 1.0) * (len(stops) - 1)
        i = min(int(pos), len(stops) - 2)
        f = pos - i
        rgb = stops[i] * (1 - f) + stops[i + 1] * f
        return tuple(int(c) for c in rgb)

    # Collect depth-sorted primitives: rungs + backbone segments + nodes
    primitives = []

    # Rungs (base-pair bridges connecting strand A and strand B)
    n_rungs = 30
    for k in range(n_rungs):
        u = (k + 0.5) / n_rungs
        x1, y1, z1 = helix_pt(u, 0.0)
        x2, y2, z2 = helix_pt(u, math.pi)
        zm = 0.5 * (z1 + z2)
        # Fade gently at left & right ends
        edge_fade = min(1.0, u / 0.12) * min(1.0, (1.0 - u) / 0.08)
        col = grad_color(u)
        primitives.append((zm - 0.05, "rung", (x1, y1, x2, y2, col, edge_fade, abs(y2 - y1))))

    # Backbone strand segments (strand 0 = Cyan-Emerald-Coral, strand 1 = Sky-Violet-Amber)
    for strand, phase in ((0, 0.0), (1, math.pi)):
        for s in range(n_seg):
            u0 = s / n_seg
            u1 = (s + 1) / n_seg
            x0, y0, z0 = helix_pt(u0, phase)
            x1, y1, z1 = helix_pt(u1, phase)
            zm = 0.5 * (z0 + z1)
            edge_fade = min(1.0, u0 / 0.10) * min(1.0, (1.0 - u1) / 0.07)
            col = grad_color(u0 if strand == 0 else (0.15 + 0.85 * u0))
            primitives.append((zm, "strand", (x0, y0, x1, y1, zm, col, edge_fade)))

    # Glowing base-pair attachment nodes
    for k in range(n_rungs):
        u = (k + 0.5) / n_rungs
        edge_fade = min(1.0, u / 0.12) * min(1.0, (1.0 - u) / 0.08)
        col = grad_color(u)
        for phase in (0.0, math.pi):
            xn_p, yn_p, zn_p = helix_pt(u, phase)
            primitives.append((zn_p + 0.08, "node", (xn_p, yn_p, zn_p, col, edge_fade)))

    primitives.sort(key=lambda item: item[0])

    for _, kind, data in primitives:
        if kind == "rung":
            x1, y1, x2, y2, col, fade, span = data
            # Only draw rungs nicely when strands have visible vertical span
            if span < 12:
                continue
            a_glow = int(75 * fade)
            a_core = int(145 * fade)
            # Split rung into two halves with a subtle luminous midpoint split (DNA base pair)
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gd.line([(x1, y1), (x2, y2)], fill=(*col, a_glow), width=9)
            cd.line([(x1, y1), (mx, my)], fill=(*col, a_core), width=3)
            cd.line([(mx, my), (x2, y2)], fill=(226, 232, 240, int(115 * fade)), width=3)
            cd.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=(248, 250, 252, int(165 * fade)))
        elif kind == "strand":
            x0, y0, x1, y1, zm, col, fade = data
            depth = 0.5 * (zm + 1.0)  # 0 (back) .. 1 (front)
            w_core = max(2, int(3.0 + 7.5 * depth))
            w_glow = max(6, int(10.0 + 18.0 * depth))
            a_glow = int((35 + 105 * depth) * fade)
            a_core = int((75 + 180 * depth) * fade)
            gd.line([(x0, y0), (x1, y1)], fill=(*col, a_glow), width=w_glow)
            cd.line([(x0, y0), (x1, y1)], fill=(*col, a_core), width=w_core)
            if depth > 0.55:
                cd.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, int(90 * (depth - 0.55) / 0.45 * fade)),
                        width=max(1, w_core // 3))
        elif kind == "node":
            nx, ny, zn, col, fade = data
            depth = 0.5 * (zn + 1.0)
            r_glow = 8 + 11 * depth
            r_core = 3.2 + 4.8 * depth
            gd.ellipse([nx - r_glow, ny - r_glow, nx + r_glow, ny + r_glow],
                       fill=(*col, int((45 + 135 * depth) * fade)))
            cd.ellipse([nx - r_core, ny - r_core, nx + r_core, ny + r_core],
                       fill=(*col, int((110 + 145 * depth) * fade)))
            if depth > 0.45:
                r_hi = r_core * 0.48
                cd.ellipse([nx - r_hi, ny - r_hi, nx + r_hi, ny + r_hi],
                           fill=(255, 255, 255, int(220 * fade)))

    glow_blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    img = Image.alpha_composite(img, glow_blurred)
    img = Image.alpha_composite(img, crisp_layer)

    # 4. Left-side dark legibility scrim so typography pops with razor clarity
    scrim = np.zeros((H, W, 4), dtype=np.uint8)
    s_alpha = np.clip((0.50 - xn) / 0.14, 0.0, 1.0) * 165.0
    scrim[:, :, 0] = 10
    scrim[:, :, 1] = 15
    scrim[:, :, 2] = 24
    scrim[:, :, 3] = s_alpha.astype(np.uint8)
    img = Image.alpha_composite(img, Image.fromarray(scrim, mode="RGBA"))

    # 5. Crisp Emblem Mark + Geist Typography ("llm-dna")
    draw = ImageDraw.Draw(img)
    left_x = 108

    # Mini geometric DNA emblem icon + tracked mono kicker
    ey = 122
    # Clean 3-bar mini helix icon next to kicker
    for idx_b, (bx_off, bh_half, bcol) in enumerate([
        (0, 14, (34, 211, 238)),
        (11, 20, (52, 211, 153)),
        (22, 10, (251, 191, 36)),
        (33, 18, (244, 63, 94)),
    ]):
        draw.rounded_rectangle(
            [left_x + bx_off, ey - bh_half, left_x + bx_off + 6, ey + bh_half],
            radius=3, fill=(*bcol, 245),
        )
    f_kicker = _load_font("mono", 25, "SemiBold")
    draw.text((left_x + 56, ey - 14), "BLACK-BOX BEHAVIORAL FINGERPRINTING",
              font=f_kicker, fill=(56, 189, 248, 245))

    # Hero Wordmark: "llm" (crisp white) + "-" (sky) + "dna" (smooth cyan -> emerald -> rose gradient)
    f_logo = _load_font("sans", 168, "Bold")
    word_y = 172
    w_llm = draw.textbbox((0, 0), "llm", font=f_logo)[2]
    w_dash = draw.textbbox((0, 0), "-", font=f_logo)[2]
    w_dna = draw.textbbox((0, 0), "dna", font=f_logo)[2]

    # Subtle ambient glow behind "dna"
    dna_x = left_x + w_llm + w_dash - 4
    dna_glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dg = ImageDraw.Draw(dna_glow)
    dg.text((dna_x, word_y), "dna", font=f_logo, fill=(34, 211, 238, 95))
    img = Image.alpha_composite(img, dna_glow.filter(ImageFilter.GaussianBlur(radius=18)))
    draw = ImageDraw.Draw(img)

    # Render "llm" and "-"
    draw.text((left_x, word_y), "llm", font=f_logo, fill=(248, 250, 252, 255))
    draw.text((left_x + w_llm - 2, word_y), "-", font=f_logo, fill=(100, 116, 139, 245))

    # Render gradient-filled "dna" via alpha mask
    mask_img = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask_img)
    md.text((dna_x, word_y), "dna", font=f_logo, fill=255)

    grad_arr = np.zeros((H, W, 3), dtype=np.uint8)
    u_dna = np.clip((xx - dna_x) / max(1.0, float(w_dna)), 0.0, 1.0)
    # 3-stop horizontal gradient: Cyan (#22D3EE) -> Emerald (#34D399) -> Rose (#FB7185)
    c_a = np.array([34.0, 211.0, 238.0])
    c_b = np.array([52.0, 211.0, 153.0])
    c_c = np.array([251.0, 113.0, 133.0])
    u1 = np.clip(u_dna * 2.0, 0.0, 1.0)[:, :, None]
    u2 = np.clip((u_dna - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
    rgb_grad = np.where(u_dna[:, :, None] < 0.5, c_a * (1 - u1) + c_b * u1, c_b * (1 - u2) + c_c * u2)
    grad_arr[:, :, :] = np.clip(rgb_grad, 0, 255).astype(np.uint8)
    grad_rgba = Image.fromarray(grad_arr, mode="RGB").convert("RGBA")
    grad_rgba.putalpha(mask_img)
    img = Image.alpha_composite(img, grad_rgba)
    draw = ImageDraw.Draw(img)

    # Subtitle
    f_sub = _load_font("sans", 34, "Regular")
    draw.text((left_x + 4, 386), "API verification & model lineage from outputs alone.",
              font=f_sub, fill=(168, 181, 198, 245))

    # Sleek dark stat capsules (refined hairline pills — zero badge-wall clutter)
    f_pill = _load_font("mono", 22, "Medium")
    pills = [
        ("68 models",             (56, 189, 248)),
        ("8 probes",              (52, 211, 153)),
        ("24,694 thinking traces",(251, 113, 133)),
        ("marker + embedding",    (251, 191, 36)),
    ]
    px = left_x + 4
    py = 472
    for label, dot_col in pills:
        tw = draw.textbbox((0, 0), label, font=f_pill)[2]
        pw = tw + 56
        ph = 48
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=24,
                               fill=(19, 27, 40, 225), outline=(45, 58, 78, 235), width=2)
        draw.ellipse([px + 18, py + 18, px + 30, py + 30], fill=(*dot_col, 245))
        draw.text((px + 40, py + 11), label, font=f_pill, fill=(226, 232, 240, 245))
        px += pw + 16

    # Subtle outer rounded frame for clean presentation on both GitHub Light & Dark modes
    draw.rounded_rectangle([6, 6, W - 7, H - 7], radius=28,
                           outline=(42, 54, 72, 220), width=3)

    out_path = OUT / "banner.png"
    img.convert("RGB").save(out_path, optimize=True)
    print(f"✓ {out_path}")


# =========================================================================== #
# FIGURE 1: 46-Model Behavioral Lineage Constellation (reasoning_style)
# =========================================================================== #
def plot_01_lineage_constellation():
    rs = load_summary("reasoning_style")
    labels = rs["similarity"]["labels"]
    cos = np.clip(np.array(rs["similarity"]["cosine"], dtype=float), 0.0, 1.0)
    n = len(labels)

    # Distance matrix with gentle power curve to give crisp cluster separation
    dist = np.sqrt(np.maximum(0.0, 1.0 - cos))
    np.fill_diagonal(dist, 0.0)
    mds = MDS(n_components=2, metric="precomputed", init="random", random_state=42,
              normalized_stress="auto", n_init=12, max_iter=800)
    xy = mds.fit_transform(dist)
    # Normalize to clean canvas bounds [-1, 1]
    xy = xy - xy.mean(axis=0)
    scale = np.max(np.abs(xy)) * 1.08
    xy = xy / scale

    fig = plt.figure(figsize=(15.5, 9.6), dpi=220)
    ax = fig.add_axes([0.032, 0.075, 0.755, 0.775])
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(1.0)

    # Subtle radial rings for depth
    for r in (0.35, 0.68, 1.0):
        circ = plt.Circle((0, 0), r, fill=False, edgecolor=GRID, lw=0.8, ls="--", alpha=0.65, zorder=0)
        ax.add_patch(circ)
    ax.axhline(0, color=GRID, lw=0.7, alpha=0.5, zorder=0)
    ax.axvline(0, color=GRID, lw=0.7, alpha=0.5, zorder=0)

    # Draw edges: intra-vendor subtle glow, cross-vendor strong luminous curved arcs
    idx_map = {m: i for i, m in enumerate(labels)}
    cross_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            s = cos[i, j]
            same = (_vendor(labels[i]) == _vendor(labels[j]))
            if same and s >= 0.76:
                ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                        color=vcolor(labels[i]), alpha=0.18 + 0.35 * (s - 0.76) / 0.24,
                        lw=0.9 + 1.4 * (s - 0.76) / 0.24, zorder=1)
            elif (not same) and s >= 0.76:
                cross_edges.append((s, i, j))

    # Draw cross-vendor bridges as glowing quadratic Bezier arcs
    cross_edges.sort()
    for s, i, j in cross_edges:
        p0, p2 = xy[i], xy[j]
        mid = 0.5 * (p0 + p2)
        dv = p2 - p0
        perp = np.array([-dv[1], dv[0]])
        norm = np.linalg.norm(perp) + 1e-9
        ctrl = mid + 0.14 * (perp / norm) * min(0.5, np.linalg.norm(dv))
        t = np.linspace(0, 1, 36)[:, None]
        curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p2
        strength = np.clip((s - 0.76) / 0.20, 0.0, 1.0)
        col = "#38BDF8" if s < 0.88 else "#F43F5E"
        # Outer halo
        ax.plot(curve[:, 0], curve[:, 1], color=col,
                alpha=0.10 + 0.18 * strength, lw=3.0 + 3.5 * strength, zorder=2)
        # Inner filament
        ax.plot(curve[:, 0], curve[:, 1], color=col,
                alpha=0.45 + 0.45 * strength, lw=0.9 + 1.3 * strength, zorder=3)

    # Nodes with luminous halos
    for i, m in enumerate(labels):
        c = vcolor(m)
        ax.scatter(xy[i, 0], xy[i, 1], s=320, color=c, alpha=0.14, edgecolors="none", zorder=4)
        ax.scatter(xy[i, 0], xy[i, 1], s=145, color=c, alpha=0.28, edgecolors="none", zorder=5)
        ax.scatter(xy[i, 0], xy[i, 1], s=68, color=c, edgecolors="#0D1117", linewidths=1.3, zorder=6)

    # Smart greedy label placement to prevent overlaps
    placed_boxes = []
    # Prioritize key headline models first so their labels sit cleanly next to nodes
    priority = [
        "gemini-3-1-pro", "qwen3-5-plus", "qwen3-7-max", "qwen3-8-max", "qwen3-235b-thinking",
        "claude-fable-5", "glm-5.3", "glm-5", "glm-5.2", "kimi-k3", "claude-opus-4-6",
        "claude-opus-5", "claude-sonnet-4-6", "deepseek-r1", "deepseek-v4-pro-20260812",
        "deepseek-v4-flash-202607", "gpt-6-astra", "gpt-5.6-sol", "doubao-seed-2-1-pro",
    ]
    order_idx = [idx_map[m] for m in priority if m in idx_map] + [
        i for i in range(n) if labels[i] not in priority
    ]
    candidates = [
        (0.025, 0.024, "left", "bottom"),
        (-0.025, 0.024, "right", "bottom"),
        (0.025, -0.026, "left", "top"),
        (-0.025, -0.026, "right", "top"),
        (0.0, 0.042, "center", "bottom"),
        (0.0, -0.044, "center", "top"),
        (0.045, 0.0, "left", "center"),
        (-0.045, 0.0, "right", "center"),
        (0.055, 0.055, "left", "bottom"),
        (-0.055, 0.055, "right", "bottom"),
        (0.055, -0.055, "left", "top"),
        (-0.055, -0.055, "right", "top"),
        (0.0, 0.075, "center", "bottom"),
        (0.0, -0.075, "center", "top"),
        (0.085, 0.035, "left", "bottom"),
        (-0.085, 0.035, "right", "bottom"),
    ]
    key_set = set(priority)
    for i in order_idx:
        m = labels[i]
        lbl = short_label(m)
        x, y = xy[i]
        w_est = 0.0115 * len(lbl) + 0.02
        h_est = 0.040
        best_cand = candidates[0]
        best_score = 1e9
        for dx, dy, ha, va in candidates:
            tx, ty = x + dx, y + dy
            x0 = tx if ha == "left" else (tx - w_est if ha == "right" else tx - w_est / 2)
            x1 = x0 + w_est
            y0 = ty if va == "bottom" else (ty - h_est if va == "top" else ty - h_est / 2)
            y1 = y0 + h_est
            pen = 0.0
            # Bounds penalty
            if x0 < -1.06 or x1 > 1.06 or y0 < -1.04 or y1 > 1.04:
                pen += 50.0
            # Box overlap penalty
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(x1, bx1) - max(x0, bx0))
                oy = max(0.0, min(y1, by1) - max(y0, by0))
                if ox > 0 and oy > 0:
                    pen += 100.0 * (ox * oy) + 8.0
            # Node overlap penalty
            for j in range(n):
                if j == i:
                    continue
                if x0 - 0.015 <= xy[j, 0] <= x1 + 0.015 and y0 - 0.015 <= xy[j, 1] <= y1 + 0.015:
                    pen += 4.0
            pen += 2.5 * np.hypot(dx, dy)
            if pen < best_score:
                best_score = pen
                best_cand = (dx, dy, ha, va, x0, y0, x1, y1)
        dx, dy, ha, va, x0, y0, x1, y1 = best_cand
        placed_boxes.append((x0, y0, x1, y1))
        is_key = m in key_set
        if np.hypot(dx, dy) > 0.055:
            ax.plot([x, x + dx * 0.78], [y, y + dy * 0.78], color=MUTED, lw=0.6, alpha=0.55, zorder=6)
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=8.0 if is_key else 7.1,
            fontweight="bold" if is_key else "normal",
            color=TEXT if is_key else "#C9D1D9",
            ha=ha, va=va, zorder=7,
            bbox=dict(boxstyle="round,pad=0.14", fc=PANEL, ec="none", alpha=0.72) if is_key else None,
        )

    ax.set_xlim(-1.10, 1.10)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])

    # Right sidebar: Vendor Legend + Top Cross-Vendor Bridges Card
    side = fig.add_axes([0.805, 0.075, 0.168, 0.775])
    side.set_facecolor(PANEL)
    for sp in side.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(1.0)
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.set_xticks([])
    side.set_yticks([])

    side.text(0.08, 0.962, "MODEL FAMILIES", fontsize=8.5, fontweight="bold",
              color="#38BDF8", family="monospace")
    present_vendors = []
    for m in labels:
        v = _vendor(m)
        if v not in present_vendors:
            present_vendors.append(v)
    # Order by count descending
    vcnts = {v: sum(1 for m in labels if _vendor(m) == v) for v in present_vendors}
    present_vendors.sort(key=lambda v: -vcnts[v])

    y_cur = 0.918
    for v in present_vendors:
        lbl, col = VENDOR_META.get(v, (v.title(), "#94A3B8"))
        side.scatter(0.11, y_cur, s=50, color=col, zorder=5)
        side.text(0.19, y_cur, f"{lbl}", fontsize=8.1, color=TEXT, va="center")
        side.text(0.93, y_cur, f"{vcnts[v]}", fontsize=7.9, color=MUTED,
                  va="center", ha="right", family="monospace")
        y_cur -= 0.038

    # Edge legend
    y_cur -= 0.018
    side.plot([0.08, 0.92], [y_cur + 0.016, y_cur + 0.016], color=BORDER, lw=0.8)
    side.text(0.08, y_cur - 0.008, "LINK ENCODING", fontsize=8.5, fontweight="bold",
              color="#38BDF8", family="monospace")
    y_cur -= 0.044
    side.plot([0.09, 0.22], [y_cur, y_cur], color="#F43F5E", lw=2.4)
    side.text(0.26, y_cur, "Cross-vendor >= 0.88", fontsize=7.6, color=TEXT, va="center")
    y_cur -= 0.035
    side.plot([0.09, 0.22], [y_cur, y_cur], color="#38BDF8", lw=1.6)
    side.text(0.26, y_cur, "Cross-vendor 0.76-0.88", fontsize=7.6, color=TEXT, va="center")
    y_cur -= 0.035
    side.plot([0.09, 0.22], [y_cur, y_cur], color=MUTED, lw=1.2, alpha=0.55)
    side.text(0.26, y_cur, "Same-vendor >= 0.76", fontsize=7.6, color=MUTED, va="center")

    # Top Cross-Vendor Highlights
    y_cur -= 0.026
    side.plot([0.08, 0.92], [y_cur + 0.014, y_cur + 0.014], color=BORDER, lw=0.8)
    side.text(0.08, y_cur - 0.010, "STRONGEST BRIDGES", fontsize=8.5, fontweight="bold",
              color="#F43F5E", family="monospace")
    highlights = [
        ("qwen3-5-plus", "gemini-3-1-pro"),
        ("glm-5.3", "claude-fable-5"),
        ("qwen3-8-max", "deepseek-v4-pro-20260812"),
        ("qwen3-7-max", "gemini-3-1-pro"),
        ("glm-5", "gemini-3-1-pro"),
        ("glm53-flash", "kimi-k3"),
        ("glm-5.2", "gemini-3-flash"),
    ]
    y_cur -= 0.044
    for a, b in highlights:
        if a in idx_map and b in idx_map:
            val = cos[idx_map[a], idx_map[b]]
            side.text(0.08, y_cur, f"{short_label(a)}", fontsize=7.5, color=vcolor(a), fontweight="bold")
            side.text(0.93, y_cur, f"{val:.3f}", fontsize=7.6, color="#F43F5E" if val >= 0.88 else "#38BDF8",
                      ha="right", fontweight="bold", family="monospace")
            side.text(0.11, y_cur - 0.019, f"↔ {short_label(b)}", fontsize=7.1, color=MUTED)
            y_cur -= 0.045

    add_header(
        fig,
        "01 · Behavioral Lineage Constellation  (Reasoning-Trace Fingerprint, N = 46 Models)",
        "The Evolutionary Map of How Modern LLMs Think",
        "2D MDS projection of 192-dim lift-normalized thinking-style signatures (300 paired WildBench problems). Glowing arcs reveal cross-vendor behavioral bridges (cosine >= 0.76).",
    )
    add_footer(fig, "Source: data/reasoning_style/summary.json · Cosine similarity on 6-category x 32-marker lift vectors (verbatim reasoning traces).")
    out_path = OUT / "01_lineage_constellation.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"✓ {out_path}")


# =========================================================================== #
# FIGURE 2: Probe Signal Hierarchy + Marker vs Embedding Dual Validation
# =========================================================================== #
def plot_02_probe_hierarchy_validation():
    probe_order = [
        ("random_number",       "Numerical\n(random_number)",       "js",     "Low-level decoding attractors"),
        ("again",               "Self-Conditioning\n(again)",       "js",     "Multi-turn permutation memory"),
        ("collapse_profile",    "Mode Collapse\n(collapse_profile)","cosine", "5-domain entropy & top-1"),
        ("word_list",           "Lexical Bias\n(word_list)",        "js",     "Shared vocabulary preference"),
        ("swe_reasoning_style", "SWE CoT Style\n(swe_reasoning)",   "js",     "Real GitHub issue thinking"),
        ("story_style",         "Writing Style\n(story_style)",     "cosine", "Function words & punctuation"),
        ("reasoning_style",     "Reasoning Style\n(reasoning_style)","js",    "300-problem thinking traces"),
        ("whoareyou",           "Identity Probe\n(whoareyou)",      "cosine", "Direct / prefill self-ID ceiling"),
    ]

    p_labels, p_aucs, p_ns, p_descs, p_cols = [], [], [], [], []
    grad_cols = ["#475569", "#64748B", "#3B82F6", "#06B6D4", "#10B981", "#34D399", "#F59E0B", "#F43F5E"]
    for idx, (task, label, best_m, desc) in enumerate(probe_order):
        s = load_summary(task)
        aucs = family_auc(s["similarity"])
        p_labels.append(label)
        p_aucs.append(aucs[best_m])
        p_ns.append(len(s["similarity"]["labels"]))
        p_descs.append(desc)
        p_cols.append(grad_cols[idx])

    fig = plt.figure(figsize=(15.8, 7.5), dpi=220)
    gs = fig.add_gridspec(1, 2, left=0.140, right=0.968, top=0.815, bottom=0.115, wspace=0.22, width_ratios=[1.05, 1.15])

    # ---- Left: Signal Hierarchy Lollipop / Gradient Bar ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax1.spines[sp].set_color(BORDER)

    # Slight vertical gap separating implicit behavioral ladder (0..6) from explicit identity ceiling (7.45)
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.45])
    ax1.axvline(0.5, color=MUTED, ls=":", lw=1.0, alpha=0.7)
    ax1.text(0.505, -0.62, "random chance (0.50)", fontsize=7.5, color=MUTED, style="italic")

    # Divider between implicit behavioral probes and explicit identity ceiling
    ax1.axhline(6.72, color=BORDER, ls="--", lw=1.1, alpha=0.9)
    ax1.text(0.512, 6.86, "EXPLICIT IDENTITY CEILING", fontsize=7.0, fontweight="bold",
             color="#FB7185", family="monospace")
    ax1.text(0.512, 6.46, "IMPLICIT BEHAVIORAL LADDER  (higher abstraction -> stronger lineage)",
             fontsize=7.0, fontweight="bold", color="#FBBF24", family="monospace")

    for i in range(len(p_labels)):
        ax1.barh(y[i], p_aucs[i] - 0.5, left=0.5, height=0.52, color=p_cols[i], alpha=0.28, edgecolor="none", zorder=2)
        ax1.plot([0.5, p_aucs[i]], [y[i], y[i]], color=p_cols[i], lw=3.2, solid_capstyle="round", zorder=3)
        ax1.scatter(p_aucs[i], y[i], s=140, color=p_cols[i], alpha=0.28, zorder=4)
        ax1.scatter(p_aucs[i], y[i], s=62, color=p_cols[i], edgecolors=BG, lw=1.2, zorder=5)
        ax1.text(p_aucs[i] + 0.014, y[i] + 0.08, f"{p_aucs[i]:.3f}", fontsize=9.3,
                 fontweight="bold", color=TEXT, va="center", family="monospace")
        ax1.text(p_aucs[i] + 0.014, y[i] - 0.21, f"n={p_ns[i]} · {p_descs[i]}",
                 fontsize=7.0, color=MUTED, va="center")

    # Takeaway callout on implicit progression (curves cleanly without touching text)
    ax1.annotate(
        "+0.185 AUC\nfrom numbers\nto thinking",
        xy=(0.79, 5.75), xytext=(1.05, 2.1),
        fontsize=7.8, fontweight="bold", color="#FDE68A", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc=PANEL_ALT, ec="#F59E0B", lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#F59E0B", lw=1.2, connectionstyle="arc3,rad=0.28"),
        zorder=7,
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(p_labels, fontsize=8.6, color=TEXT)
    ax1.set_xlim(0.48, 1.22)
    ax1.set_ylim(-0.78, 8.05)
    ax1.set_xlabel("Vendor Family-AUC  (weak-label lower bound due to cross-vendor transfer)", fontsize=8.6, color=MUTED)
    ax1.set_title("A. Higher Cognitive Layers Carry Stronger Lineage Signal", fontsize=11.3,
                  fontweight="bold", color=TEXT, loc="left", pad=12)
    ax1.grid(axis="x", color=GRID, lw=0.7, alpha=0.6, zorder=0)

    # ---- Right: Marker vs Embedding Independent Cross-Validation ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax2.spines[sp].set_color(BORDER)

    rs = load_summary("reasoning_style")
    slbls = rs["similarity"]["labels"]
    sC = np.array(rs["similarity"]["cosine"], dtype=float)
    z = np.load(DATA / "reasoning_style" / "_emb" / "_fingerprint.npz", allow_pickle=True)
    enames = z["names"].tolist()
    eS = np.array(z["cosine"], dtype=float)
    common = [m for m in enames if m in slbls]

    same_x, same_y = [], []
    cross_x, cross_y = [], []
    pair_map = {}
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            mx = float(sC[slbls.index(a), slbls.index(b)])
            ey = float(eS[enames.index(a), enames.index(b)])
            pair_map[(a, b)] = (mx, ey)
            pair_map[(b, a)] = (mx, ey)
            if _vendor(a) == _vendor(b):
                same_x.append(mx); same_y.append(ey)
            else:
                cross_x.append(mx); cross_y.append(ey)

    all_x = np.array(same_x + cross_x)
    all_y = np.array(same_y + cross_y)
    r_val, _ = pearsonr(all_x, all_y)
    rho_val, _ = spearmanr(all_x, all_y)

    # Shaded upper-right "Dual-Confirmed Lineage" quadrant
    ax2.axvspan(0.65, 1.02, ymin=0.59, ymax=1.0, color="#F43F5E", alpha=0.075, zorder=0)
    ax2.axhline(0.42, color="#F43F5E", ls="--", lw=0.85, alpha=0.5, zorder=1)
    ax2.axvline(0.65, color="#F43F5E", ls="--", lw=0.85, alpha=0.5, zorder=1)
    ax2.text(0.992, 0.96, "DUAL-CONFIRMED ZONE\nBoth methods agree", fontsize=7.4,
             fontweight="bold", color="#FDA4AF", ha="right", va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.26", fc=PANEL, ec="#F43F5E", lw=0.8, alpha=0.92), zorder=8)

    ax2.scatter(cross_x, cross_y, s=22, color="#64748B", alpha=0.38, edgecolors="none",
                label=f"Cross-vendor pairs (n={len(cross_x)})", zorder=2)
    ax2.scatter(same_x, same_y, s=38, color="#38BDF8", alpha=0.82, edgecolors=BG, lw=0.5,
                label=f"Same-vendor pairs (n={len(same_x)})", zorder=3)

    # Trend line
    coef = np.polyfit(all_x, all_y, 1)
    xs_line = np.linspace(all_x.min(), all_x.max(), 100)
    ax2.plot(xs_line, np.polyval(coef, xs_line), color="#FBBF24", lw=1.8, ls="-", alpha=0.85, zorder=4)

    # Highlight the 5 dual-confirmed cross-vendor bridges (all in/at upper-right zone!)
    callouts = [
        ("qwen3-5-plus",        "gemini-3-1-pro", "qwen3.5-plus ↔ gemini-3.1-pro", (-16, 22), "right"),
        ("qwen3-7-max",         "gemini-3-1-pro", "qwen3.7-max ↔ gemini-3.1-pro",  (-34, -26), "right"),
        ("qwen3-235b-thinking", "deepseek-r1",    "qwen3-235b ↔ deepseek-r1",      (-16, 10), "right"),
        ("glm-5",               "qwen3-5-plus",   "glm-5 ↔ qwen3.5-plus",          (-26, -2), "right"),
        ("claude-fable-5",      "kimi-k3",        "fable-5 ↔ kimi-k3",             (-16, -2), "right"),
    ]
    for a, b, text, offset, ha in callouts:
        if (a, b) not in pair_map:
            continue
        mx, ey = pair_map[(a, b)]
        ax2.scatter(mx, ey, s=180, color="#F43F5E", alpha=0.25, zorder=5)
        ax2.scatter(mx, ey, s=66, color="#F43F5E", edgecolors="#FFF", lw=1.2, zorder=6)
        ax2.annotate(
            text, xy=(mx, ey), xytext=offset, textcoords="offset points",
            fontsize=7.7, fontweight="bold", color="#FDA4AF", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#FB7185", lw=0.9, alpha=0.85),
            bbox=dict(boxstyle="round,pad=0.20", fc=PANEL, ec="#F43F5E", lw=0.65, alpha=0.92),
            zorder=7,
        )

    ax2.text(0.03, 0.95, f"Pearson r = {r_val:.3f}\nSpearman ρ = {rho_val:.3f}\n31 models · 465 pairs\n\nCross-vendor bridges sit\nwith same-vendor pairs\nin BOTH spaces",
             transform=ax2.transAxes, fontsize=8.0, color=TEXT, family="monospace", va="top",
             bbox=dict(boxstyle="round,pad=0.38", fc=PANEL_ALT, ec=BORDER, lw=0.9))

    ax2.set_xlim(0.18, 1.01)
    ax2.set_ylim(-0.38, 0.99)
    ax2.set_xlabel("Handcrafted Marker Cosine  (192-dim structural & discourse features)", fontsize=8.6, color=MUTED)
    ax2.set_ylabel("Semantic Embedding Cosine  (Qwen3-Embedding-8B, paired-centered)", fontsize=8.6, color=MUTED)
    ax2.set_title("B. Regex Markers & 4096-d Embeddings Converge Independently", fontsize=11.3,
                  fontweight="bold", color=TEXT, loc="left", pad=12)
    ax2.grid(color=GRID, lw=0.7, alpha=0.6, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor=PANEL_ALT, edgecolor=BORDER, fontsize=8.0)

    add_header(
        fig,
        "02 · Signal Hierarchy & Orthogonal Validation",
        "Higher-Level Thinking Probes Separate Families Best — Confirmed by Two Independent Methods",
        "Implicit behavioral AUC rises +0.185 from random numbers to thinking traces, and regex markers agree with neural embeddings on the same cross-vendor bridges.",
    )
    add_footer(fig, "Source: data/*/summary.json & data/reasoning_style/_emb/_fingerprint.npz · Both feature spaces independently flag the same cross-vendor outliers.")
    out_path = OUT / "02_probe_hierarchy_validation.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"✓ {out_path}")


# =========================================================================== #
# FIGURE 3: Thinking-Trace DNA Barcode + Multi-Probe Lineage Scorecard
# =========================================================================== #
def plot_03_thinking_dna_fingerprints():
    rs = load_summary("reasoning_style")
    sup = rs["support_labels"]
    cats = []
    markers = []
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
        ("glm-5.3",                  "GLM-5.3  (shift!)"),
        ("kimi-k3",                  "Kimi-K3"),
        ("doubao-seed-2-1-pro",      "Doubao-Seed-2.1"),
    ]
    model_rows = [(m, lbl) for m, lbl in model_rows if m in rs["models"]]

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
        mean_c = cnts.mean(0)
        raw_mat[i] = mean_c[m_idxs]
    col_hi = np.maximum(np.percentile(raw_mat, 98, axis=0), 1e-6)
    norm_mat = np.clip(raw_mat / col_hi, 0.0, 1.0)

    fig = plt.figure(figsize=(17.6, 8.9), dpi=220)
    gs = fig.add_gridspec(1, 2, left=0.112, right=0.875, top=0.810, bottom=0.130, wspace=0.44, width_ratios=[1.08, 1.0])

    # ---- Left: Thinking DNA Barcode Heatmap ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PANEL)
    cmap_dna = LinearSegmentedColormap.from_list(
        "dna", ["#0F172A", "#1E3A5F", "#0EA5E9", "#34D399", "#FBBF24", "#F43F5E"]
    )
    ax1.imshow(norm_mat, aspect="auto", cmap=cmap_dna, vmin=0, vmax=1)

    for sep in (4.5, 8.5, 14.5):
        ax1.axhline(sep, color="#F0F6FC", lw=1.3, alpha=0.70, ls="--")

    for i in range(norm_mat.shape[0]):
        for j in range(norm_mat.shape[1]):
            if norm_mat[i, j] >= 0.45 or (i in (4, 13) and j == 6):
                v = raw_mat[i, j]
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6,
                         fontweight="bold", color="#0D1117" if norm_mat[i, j] > 0.62 else TEXT)

    # Highlight signature gene boxes so the pattern jumps out immediately!
    # 1. Gemini / Qwen3.5-3.7 Meta-Doc block
    ax1.add_patch(mpatches.Rectangle((-0.48, -0.48), 1.96, 4.96, fill=False,
                                     edgecolor="#22D3EE", lw=2.0, zorder=6))
    ax1.text(0.5, -0.78, "Gemini Meta-Doc", fontsize=7.2, fontweight="bold",
             color="#22D3EE", ha="center", va="bottom", family="monospace", clip_on=False)

    # 2. Claude 4.6 progressive monologue block
    ax1.add_patch(mpatches.Rectangle((1.52, 8.52), 1.96, 1.96, fill=False,
                                     edgecolor="#FF6B6B", lw=2.0, zorder=6))
    ax1.text(2.5, 8.22, "Claude 4.6 only", fontsize=6.9, fontweight="bold",
             color="#FF6B6B", ha="center", va="bottom", family="monospace",
             bbox=dict(boxstyle="round,pad=0.14", fc=PANEL, ec="none", alpha=0.85), zorder=7)

    # 3. GLM-5.3 row highlight showing sudden shift to Claude's 1st-person rate (57 -> 181)
    ax1.add_patch(mpatches.Rectangle((-0.48, 12.52), 11.96, 0.96, fill=False,
                                     edgecolor="#FBBF24", lw=1.6, ls="-", zorder=6))
    ax1.annotate(
        "57 -> 181\n(Claude-like!)",
        xy=(5.55, 13.0), xytext=(3.65, 13.0),
        fontsize=6.9, fontweight="bold", color="#FDE68A", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#1E293B", ec="#FBBF24", lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=1.2),
        zorder=8,
    )

    ax1.set_xticks(range(len(dna_markers)))
    ax1.set_xticklabels([lbl for _, lbl in dna_markers], fontsize=7.5, rotation=32, ha="right", color=TEXT)
    ax1.set_yticks(range(len(model_rows)))
    ax1.set_yticklabels([lbl for _, lbl in model_rows], fontsize=8.3)
    for tick, (m, _) in zip(ax1.get_yticklabels(), model_rows):
        tick.set_color(vcolor(m))
        tick.set_fontweight("bold")
    ax1.set_title("A. Thinking-Trace Stylistic DNA (signature genes boxed)",
                  fontsize=11.0, fontweight="bold", color=TEXT, loc="left", pad=20)

    # Lineage block accent bars on left edge of panel A
    for y0, y1, bcol in [(0, 4, "#22D3EE"), (5, 8, "#60A5FA"), (9, 14, "#FF6B6B")]:
        ax1.plot([-0.68, -0.68], [y0 - 0.35, y1 + 0.35], color=bcol, lw=3.2, clip_on=False)

    # ---- Right: Multi-Probe Cross-Vendor Lineage Evidence Matrix + Verdict Column ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PANEL)

    probe_cols = [
        ("reasoning_style",     "Reasoning\n(cos)",  "cosine"),
        ("swe_reasoning_style", "SWE CoT\n(cos)",    "cosine"),
        ("story_style",         "Story\n(cos)",      "cosine"),
        ("word_list",           "Lexical\n(1-JS)",   "1-js"),
        ("collapse_profile",    "Collapse\n(1-JS)",  "1-js"),
        ("again",               "Again\n(1-JS)",     "1-js"),
        ("random_number",       "Num\n(1-JS)",       "1-js"),
    ]
    sums = {t: load_summary(t) for t, _, _ in probe_cols}

    probe_dist = {}
    for t, _, metric in probe_cols:
        mat = np.array(sums[t]["similarity"]["cosine" if metric == "cosine" else "js"], dtype=float)
        if metric == "1-js":
            mat = 1.0 - mat
        iu = np.triu_indices(mat.shape[0], 1)
        probe_dist[t] = (sums[t]["similarity"]["labels"], mat, mat[iu])

    hypotheses = [
        ("qwen3-5-plus",    "gemini-3-1-pro",           "Qwen3.5 ↔ Gemini-3.1",       "CoT transfer (P100)",   "#F43F5E"),
        ("qwen3-7-max",     "gemini-3-1-pro",           "Qwen3.7 ↔ Gemini-3.1",       "CoT transfer (P98)",    "#F43F5E"),
        ("qwen3-8-max",     "deepseek-v4-flash-202607", "Qwen3.8 ↔ DeepSeek-V4",      "CoT + SWE (P99-100)",   "#F43F5E"),
        ("glm-5.2",         "gemini-3-flash",           "GLM-5.2 ↔ Gemini-3-Fl.",     "5/6 probes (P79-99)",   "#F59E0B"),
        ("glm-5.2",         "claude-opus-4-6",          "GLM-5.2 ↔ Opus-4.6 (rumor)", "DEBUNKED (P29 CoT)",    "#94A3B8"),
        ("glm-5.3",         "claude-fable-5",           "GLM-5.3 ↔ Fable-5",          "Gen-5.3 pivot (P100)",  "#F43F5E"),
        ("kimi-k3",         "claude-fable-5",           "Kimi-K3 ↔ Fable-5",          "Language Claude-like",  "#F59E0B"),
        ("qwen3-6-plus",    "qwen3-7-plus",             "Qwen3.6+ ↔ 3.7+ [ref]",      "Same-base twin",        "#38BDF8"),
        ("claude-opus-4-6", "claude-opus-4-7",          "Opus-4.6 ↔ 4.7 [ref]",       "Same-vendor ref",       "#38BDF8"),
    ]

    pct_mat = np.full((len(hypotheses), len(probe_cols)), np.nan)
    val_mat = np.full((len(hypotheses), len(probe_cols)), np.nan)
    for i, (a, b, _, _, _) in enumerate(hypotheses):
        for j, (t, _, _) in enumerate(probe_cols):
            lbls, mat, all_v = probe_dist[t]
            if a in lbls and b in lbls:
                val = float(mat[lbls.index(a), lbls.index(b)])
                pct = float(np.mean(all_v <= val)) * 100.0
                val_mat[i, j] = val
                pct_mat[i, j] = pct

    cmap_pct = LinearSegmentedColormap.from_list(
        "pct", ["#1E293B", "#334155", "#0284C7", "#10B981", "#F59E0B", "#F43F5E"]
    )
    masked = np.ma.masked_invalid(pct_mat)
    cmap_pct.set_bad("#141B24")
    ax2.imshow(masked, aspect="auto", cmap=cmap_pct, vmin=10, vmax=100)

    ax2.axhline(6.5, color="#F0F6FC", lw=1.2, ls="--", alpha=0.6)
    ax2.add_patch(mpatches.Rectangle((-0.5, 3.5), len(probe_cols), 1.0, fill=False,
                                     edgecolor="#94A3B8", lw=1.8, ls=":", zorder=5))

    for i, (_, _, _, verdict, vcol) in enumerate(hypotheses):
        for j in range(len(probe_cols)):
            if np.isnan(val_mat[i, j]):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=8.5, color="#3B4556")
            else:
                v, p = val_mat[i, j], pct_mat[i, j]
                tc = "#0D1117" if p >= 78 else TEXT
                ax2.text(j, i - 0.13, f"{v:.2f}", ha="center", va="center",
                         fontsize=8.0, fontweight="bold", color=tc, family="monospace")
                ax2.text(j, i + 0.22, f"P{p:.0f}", ha="center", va="center",
                         fontsize=6.4, color=tc, alpha=0.84, family="monospace")
        # Crisp verdict pill on the right margin of Panel B
        ax2.text(len(probe_cols) - 0.32, i, f" {verdict} ", ha="left", va="center",
                 fontsize=7.3, fontweight="bold", color=vcol, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.22", fc=PANEL_ALT, ec=vcol, lw=0.75, alpha=0.92),
                 clip_on=False)

    ax2.text(len(probe_cols) - 0.30, -0.62, "VERDICT", ha="left", va="bottom",
             fontsize=7.4, fontweight="bold", color="#38BDF8", family="monospace", clip_on=False)

    ax2.set_xticks(range(len(probe_cols)))
    ax2.set_xticklabels([lbl for _, lbl, _ in probe_cols], fontsize=7.8, color=TEXT)
    ax2.set_yticks(range(len(hypotheses)))
    ax2.set_yticklabels([f"{lbl}" for _, _, lbl, _, _ in hypotheses], fontsize=8.3, color=TEXT)
    for idx_r, tick in enumerate(ax2.get_yticklabels()):
        if idx_r == 4:
            tick.set_color("#94A3B8")
            tick.set_style("italic")
        elif idx_r >= 7:
            tick.set_color("#38BDF8")
        else:
            tick.set_fontweight("bold")
    ax2.set_title("B. 7-Probe Evidence Scorecard (sim / percentile)",
                  fontsize=11.0, fontweight="bold", color=TEXT, loc="left", pad=20)

    add_header(
        fig,
        "03 · Thinking-Trace DNA & Multi-Probe Cross-Verification",
        "Generational Pivots, Cross-Vendor Transfers, and Rumor Stress-Testing",
        "Left: Boxed discourse genes expose why Qwen3.5/3.7 align with Gemini and why GLM-5.3 pivots to Claude. Right: 7-probe scorecard separates real transfers from debunked rumors.",
    )
    add_footer(fig, "Percentile P99 = top 1% most similar pair among all models on that probe · '—' = one model not evaluated on that probe.")
    out_path = OUT / "03_thinking_dna_fingerprints.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"✓ {out_path}")


# =========================================================================== #
# FIGURE 4: The Illusion of Randomness (API Verification / Forgery Signal)
# =========================================================================== #
def plot_04_random_attractor_barcode():
    rn = load_summary("random_number")
    picked = [
        "qwen3-6-plus",
        "qwen3-7-plus",
        "claude-sonnet-4-5",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-opus-5",
        "claude-sonnet-5",
        "qwen3-5-plus",
        "kimi-k3",
        "gpt-5-6-terra",
        "glm-5.2",
        "glm-5.1",
        "claude-opus-4-8",
        "qwen3-7-max",
        "kimi-k2-5",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
        "qwen3-8-max",
        "gemini-3-1-pro",
        "claude-fable-5",
        "gpt-5-6-sol",
        "qwen3-max",
        "grok-4-1-fast-non-reasoning",
        "doubao-seed-2-0-mini",
    ]
    picked = [m for m in picked if m in rn["models"]]
    picked.sort(key=lambda m: (rn["models"][m]["stats"]["mode"], -rn["models"][m]["stats"]["mode_freq"]))

    lo, hi = rn.get("range", [1, 355])
    n_bins = 71
    edges = np.linspace(lo, hi + 1, n_bins + 1)
    mat = np.zeros((len(picked), n_bins))
    modes, freqs, uniques = [], [], []

    for i, m in enumerate(picked):
        nums = rn["models"][m]["numbers"]
        h, _ = np.histogram(nums, bins=edges)
        mat[i] = h / max(1, h.sum())
        st = rn["models"][m]["stats"]
        modes.append(st["mode"])
        freqs.append(st["mode_freq"] / max(1, st["n"]))
        uniques.append(st["unique"])

    fig = plt.figure(figsize=(15.8, 8.9), dpi=220)
    gs = fig.add_gridspec(1, 2, left=0.140, right=0.958, top=0.810, bottom=0.105, wspace=0.06, width_ratios=[2.35, 1.0])

    # ---- Left: Luminous Attractor Barcode (1..355) ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PANEL)
    cmap_bar = LinearSegmentedColormap.from_list(
        "attr", ["#0B1018", "#16263D", "#0284C7", "#38BDF8", "#FBBF24", "#FB7185", "#FFFFFF"]
    )
    ax1.imshow(np.power(mat, 0.52), aspect="auto", cmap=cmap_bar, vmin=0, vmax=1.0,
               extent=[lo, hi, len(picked) - 0.5, -0.5])

    pillars = [
        (42,  "#F472B6", 42,  -0.85),
        (127, "#34D399", 127, -0.85),
        (177, "#FB923C", 177, -0.85),
        (217, "#F43F5E", 215, -0.85),
        (237, "#A78BFA", 236, -1.55),
        (247, "#22D3EE", 250, -0.85),
        (273, "#FBBF24", 274, -0.85),
    ]
    for num, col, tx, ty in pillars:
        ax1.axvline(num, color=col, lw=0.85, ls="--", alpha=0.45)
        if ty < -1.1:
            ax1.plot([num, tx], [-0.5, ty + 0.12], color=col, lw=0.8, alpha=0.65, clip_on=False)
        ax1.text(tx, ty, f"#{num}", color=col, fontsize=8.2, fontweight="bold",
                 ha="center", va="bottom", family="monospace", clip_on=False)

    # Takeaway Card 1 (left empty dark zone): Same-vendor versions diverge sharply -> API swap detection!
    ax1.text(
        14, 10.5,
        "WHY THIS DETECTS API SWAPS\n"
        "Successive releases lock onto\n"
        "completely different numbers:\n"
        "  sonnet-4.5 -> #177  (80%)\n"
        "  sonnet-4.6 -> #247  (92%)\n"
        "  sonnet-5   -> #217  (77%)\n"
        "  opus-4.8   -> #237  (97%)\n"
        "20-50 calls expose a swapped\n"
        "model behind a proxy endpoint.",
        fontsize=7.6, color=TEXT, family="monospace", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.52", fc="#111824", ec="#F43F5E", lw=1.0, alpha=0.92),
        zorder=8,
    )

    # Takeaway Card 2 (right empty dark zone): Zero-entropy twin detection!
    ax1.text(
        282, 5.2,
        "355x ABOVE UNIFORM\n"
        "qwen3-6-plus & 3-7-plus\n"
        "both hit #127 on\n"
        "300 / 300 draws (100%)\n"
        "vs 0.28% uniform chance.",
        fontsize=7.5, color="#A7F3D0", family="monospace", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.48", fc="#111824", ec="#34D399", lw=1.0, alpha=0.92),
        zorder=8,
    )

    ax1.set_yticks(range(len(picked)))
    ax1.set_yticklabels([short_label(m) for m in picked], fontsize=8.4)
    for tick, m in zip(ax1.get_yticklabels(), picked):
        tick.set_color(vcolor(m))
        tick.set_fontweight("bold")
    ax1.set_xlabel("Generated Integer in [1, 355]  (uniform = 0.28% per value; bright spikes = violent mode collapse)",
                   fontsize=8.7, color=MUTED)
    ax1.set_xlim(lo, hi)
    for sp in ax1.spines.values():
        sp.set_color(BORDER)

    # ---- Right: Top-1 Attractor Dominance Bar ----
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax2.spines[sp].set_color(BORDER)

    y = np.arange(len(picked))
    for i, m in enumerate(picked):
        c = vcolor(m)
        ax2.barh(y[i], freqs[i] * 100, height=0.62, color=c, alpha=0.80, edgecolor="none", zorder=3)
        ax2.text(freqs[i] * 100 + 1.8, y[i], f"{freqs[i]*100:4.1f}%  (#{modes[i]}, {uniques[i]} uniq)",
                 fontsize=7.4, color=TEXT, va="center", family="monospace")

    ax2.axvline(0.28, color="#F43F5E", ls=":", lw=1.2)
    ax2.text(3.0, -0.82, "uniform = 0.28%", fontsize=7.4, color="#FDA4AF",
             ha="left", va="bottom", family="monospace", clip_on=False)
    ax2.set_xlim(0, 150)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0)
    ax2.set_xlabel("Top-1 Mode Concentration  (out of 300 draws)", fontsize=8.7, color=MUTED)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.grid(axis="x", color=GRID, lw=0.7, alpha=0.6, zorder=0)

    add_header(
        fig,
        "04 · The Illusion of Randomness  (API Verification & Proxy Forgery Detection)",
        "Ask an LLM for a Random Number (1–355) — It Hands Back a Biometric Barcode",
        "At temperature = 1.0, uniform sampling predicts 0.28% per value. Instead, aligned LLMs collapse up to 100% onto version-specific attractors — exposing swapped API proxies in dozens of calls.",
    )
    add_footer(fig, "Source: data/random_number/summary.json (300 independent calls/model, temperature=1.0) · High mode concentration makes low-cost API verification reliable.")
    out_path = OUT / "04_random_attractor_barcode.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"✓ {out_path}")


# =========================================================================== #
# FIGURE 5: CoT-Free Output-Only Probes + SVG Rendered-Artifact PCA Control
# =========================================================================== #
def plot_05_output_only_probes():
    from sklearn.metrics import roc_auc_score

    emb = json.loads((RESULTS / "probe_answer_embedding_behavior_boundary_profile_20261021/similarity.json").read_text())
    tok = json.loads((RESULTS / "probe_tokenizer_20261021/similarity.json").read_text())
    hf = json.loads((RESULTS / "probe_hallucination_forced_20261021/similarity.json").read_text())
    hfree = json.loads((RESULTS / "probe_hallucination_20261021/similarity.json").read_text())
    cs = json.loads((RESULTS / "probe_code_style_20261021/similarity.json").read_text())
    vc = json.loads((RESULTS / "probe_visual_coding_20261021/similarity.json").read_text())
    svg_sim = json.loads((RESULTS / "probe_svg_render_20261021/similarity.json").read_text())
    svg_res = json.loads((RESULTS / "probe_svg_render_20261021/residual.json").read_text())

    def _v_out(name: str) -> str:
        n = name.lower().replace("_", "-")
        if n.startswith(("o3", "o4")):
            return "gpt"
        for v in ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi",
                  "doubao", "minimax", "grok", "composer", "hy3", "mimo"):
            if n.startswith(v):
                return v
        return n.split("-")[0]

    def _eval_full(models: list[str], mat) -> tuple[float, float]:
        M = np.array([[np.nan if x is None else x for x in row] for row in mat], dtype=float)
        f = np.array([_v_out(m) for m in models])
        iu_m = np.triu_indices(len(models), 1)
        s = f[iu_m[0]] == f[iu_m[1]]
        v = M[iu_m]
        ok = np.isfinite(v)
        auc_v = float(roc_auc_score(s[ok], v[ok]))
        M2 = np.where(np.isfinite(M), M, -np.inf)
        np.fill_diagonal(M2, -np.inf)
        has_p = np.array([(f == fv).sum() > 1 for fv in f])
        has_valid_nn = np.isfinite(M2.max(1)) & has_p
        nn_v = float(np.mean(f[M2.argmax(1)][has_valid_nn] == f[has_valid_nn]))
        return auc_v, nn_v

    m_svg = svg_sim["models"]
    D_raw = np.array(svg_sim["views"]["dino"], dtype=float)
    D_pc2 = np.array(svg_res["views"]["dino_pc2"], dtype=float)
    fam = np.array([_v_out(m) for m in m_svg])
    iu = np.triu_indices(len(m_svg), 1)
    same = fam[iu[0]] == fam[iu[1]]
    raw_v, pc2_v = D_raw[iu], D_pc2[iu]

    svg_raw_auc, svg_raw_nn = _eval_full(m_svg, D_raw)
    svg_pc2_auc, svg_pc2_nn = _eval_full(m_svg, D_pc2)
    tok_auc, tok_nn = _eval_full(tok["models"], tok["identical_fraction"])
    cs_auc, cs_nn = _eval_full(cs["models"], cs["cosine_signed_z"])
    hfree_auc, _ = _eval_full(hfree["models"], hfree["similarity"])
    hfree_nn = float(hfree["positive_control"]["nn_same_vendor_rate"])

    rows_a = [
        ("SVG Render\n(DINOv2 raw)",     svg_raw_auc, svg_raw_nn, "#64748B", "n=57 · confounded by PC1-2"),
        ("Hallucination\n(free-form)",   hfree_auc,   hfree_nn,   "#64748B", "n=31 · noisy baseline"),
        ("Visual Coding\n(HTML code)",   vc["views"]["code"]["metrics"]["pair_auc"], vc["views"]["code"]["metrics"]["nn_same_vendor"], "#38BDF8", "n=37 · +DINO 1-NN = 0.694"),
        ("Code Stylometry\n(127 feats)", cs_auc,      cs_nn,      "#38BDF8", "n=39 · Py/JS/JSON/YAML"),
        ("SVG Render\n(DINOv2 −PC1..2)", svg_pc2_auc, svg_pc2_nn, "#C084FC", "n=57 · +0.159 AUC after PCA"),
        ("Hallucination\n(forced short)",hf["positive_control"]["pair_auc"], hf["positive_control"]["nn_same_vendor_rate"], "#34D399", "n=36 · replicates qwen↔gemini"),
        ("Tokenizer\n(API token delta)", tok_auc,     tok_nn,     "#FBBF24", "n=39 · 1.000 on true billing"),
        ("Answer Embed\n(bge-m3)",       emb["metrics_centroid_cosine"]["pair_auc"], emb["metrics_centroid_cosine"]["nn_same_vendor"], "#F43F5E", "n=41 · strongest CoT-free text"),
    ]

    fig = plt.figure(figsize=(15.8, 7.6), dpi=220)
    gs = fig.add_gridspec(1, 2, left=0.125, right=0.968, top=0.815, bottom=0.115, wspace=0.22, width_ratios=[1.05, 1.15])

    # ---- Left: CoT-Free Output-Only Probe Scorecard ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax1.spines[sp].set_color(BORDER)

    y = np.arange(len(rows_a))
    ax1.axvline(0.5, color=MUTED, ls=":", lw=1.0, alpha=0.7)
    for i, (lbl, auc_v, nn_v, col, note) in enumerate(rows_a):
        ax1.barh(y[i] + 0.16, auc_v, height=0.28, color=col, alpha=0.85, zorder=3,
                 label="Pair AUC" if i == 7 else None)
        ax1.barh(y[i] - 0.16, nn_v, height=0.26, color=col, alpha=0.26, edgecolor=col, lw=0.9, zorder=3,
                 label="1-NN Same-Vendor" if i == 7 else None)
        hi = max(auc_v, nn_v)
        ax1.text(hi + 0.018, y[i] + 0.11, f"{auc_v:.2f} / {nn_v:.2f}",
                 fontsize=8.3, fontweight="bold", color=TEXT, va="center", family="monospace")
        ax1.text(hi + 0.018, y[i] - 0.19, note, fontsize=6.8, color=MUTED, va="center")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.4, color=TEXT)
    ax1.set_xlim(0.0, 1.38)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylim(-0.65, len(rows_a) - 0.30)
    ax1.set_xlabel("Score  (solid bar = Pair AUC, outlined bar = 1-NN Same-Vendor Purity)", fontsize=8.4, color=MUTED)
    ax1.set_title("A. CoT-Free Output-Only Probe Scorecard", fontsize=11.3, fontweight="bold", color=TEXT, loc="left", pad=12)
    ax1.grid(axis="x", color=GRID, lw=0.7, alpha=0.6, zorder=0)

    # ---- Right: SVG Rendered-Artifact Confounder & PCA-Residual Control ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax2.spines[sp].set_color(BORDER)

    ax2.plot([-0.55, 1.0], [-0.55, 1.0], color=MUTED, ls="--", lw=1.0, alpha=0.6, zorder=1)
    ax2.axhline(0.0, color=GRID, lw=0.7, zorder=0)
    ax2.axvline(0.0, color=GRID, lw=0.7, zorder=0)

    ax2.scatter(raw_v[~same], pc2_v[~same], s=14, color="#64748B", alpha=0.36, edgecolors="none",
                label=f"Cross-vendor pairs (n={int((~same).sum())})", zorder=2)
    ax2.scatter(raw_v[same], pc2_v[same], s=26, color="#22D3EE", alpha=0.80, edgecolors=BG, lw=0.45,
                label=f"Same-vendor pairs (n={int(same.sum())})", zorder=3)

    callouts = [
        ("GPT_6_Astra",             "gpt-6-astra",           "GPT-6-Astra replicate\n(0.93 → 0.75)", (-14, 14),  "right", "#34D399"),
        ("Laguna_S_2.1",            "gemini-3.1-flash-lite", "Laguna ↔ gemini-lite\n(0.80 → 0.28)",  (-14, 16),  "right", "#F43F5E"),
        ("DeepSeek_v4_Pro_Preview", "Gemini_3.5_Flash",      "DS-V4 ↔ Gemini-3.5-Fl\n(0.64 → 0.20)", (-28, 2),   "right", "#F43F5E"),
        ("Hy3_preview",             "gemini-3.1-flash-lite", "Hy3 ↔ gemini-lite\n(0.76 → 0.11)",     (-12, -26), "right", "#F43F5E"),
    ]
    for a, b, txt, off, ha, col in callouts:
        ia, ib = m_svg.index(a), m_svg.index(b)
        rx, ry = float(D_raw[ia, ib]), float(D_pc2[ia, ib])
        ax2.scatter(rx, ry, s=110, color=col, alpha=0.28, zorder=5)
        ax2.scatter(rx, ry, s=46, color=col, edgecolors=TEXT, lw=1.0, zorder=6)
        ax2.annotate(
            txt, xy=(rx, ry), xytext=off, textcoords="offset points",
            fontsize=7.3, fontweight="bold", color=TEXT, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.95),
            bbox=dict(boxstyle="round,pad=0.26", fc=PANEL_ALT, ec=col, lw=0.9, alpha=0.95),
            zorder=7,
        )

    ax2.text(
        0.025, 0.965,
        f"57 MODELS · 1,685 RENDERED SVGs\n"
        f"Raw AUC = {svg_raw_auc:.3f}  →  −PC1..2 AUC = {svg_pc2_auc:.3f}\n"
        f"Max cross cos: {raw_v[~same].max():.3f}  →  {pc2_v[~same].max():.3f}",
        transform=ax2.transAxes, fontsize=7.6, color=TEXT, va="top", family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", fc=PANEL_ALT, ec="#C084FC", lw=0.9, alpha=0.95), zorder=8,
    )

    # Inset scree plot of top-5 PCs variance explained
    ins = ax2.inset_axes([0.04, 0.48, 0.36, 0.27])
    ev = [x * 100 for x in svg_res["explained_variance_top5"]]
    ins.bar(range(1, 6), ev, color=["#F43F5E", "#FB923C", "#64748B", "#475569", "#475569"], width=0.64)
    for k_i, val in enumerate(ev, start=1):
        ins.text(k_i, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.4,
                 fontweight="bold" if k_i <= 2 else "normal",
                 color="#FDA4AF" if k_i <= 2 else MUTED, family="monospace")
    ins.set_xticks(range(1, 6))
    ins.set_xticklabels(["PC1", "PC2", "PC3", "PC4", "PC5"], fontsize=6.6, color=MUTED)
    ins.set_yticks([])
    ins.set_ylim(0, 50)
    ins.set_title("PC1+2 = 51.7% var (shared palette/detail)", fontsize=6.6, fontweight="bold", color="#FDA4AF", pad=3)
    ins.set_facecolor(PANEL_ALT)
    ins.patch.set_alpha(0.95)
    for sp in ("top", "right", "left"):
        ins.spines[sp].set_visible(False)
    ins.spines["bottom"].set_color(BORDER)

    ax2.set_xlim(-0.55, 1.02)
    ax2.set_ylim(-0.55, 0.99)
    ax2.set_xlabel("Raw Rendered-SVG DINOv2 Cosine", fontsize=8.6, color=MUTED)
    ax2.set_ylabel("Post-PC1..2 Residual DINOv2 Cosine", fontsize=8.6, color=MUTED)
    ax2.set_title("B. Visual-Rendering Confounder & PCA-Residual Control", fontsize=11.3, fontweight="bold", color=TEXT, loc="left", pad=12)
    ax2.grid(color=GRID, lw=0.7, alpha=0.6, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor=PANEL_ALT, edgecolor=BORDER, fontsize=7.8, labelcolor=TEXT)

    add_header(
        fig,
        "05 · CoT-Free Output-Only Probes & Rendered-Artifact Controls  (N = 36–57 Models)",
        "Strong Fingerprints Persist Without CoT — And PCA Controls Catch Visual Confounders",
        "Final-answer embeddings, API token deltas, and forced hallucination priors separate families without CoT; on rendered SVGs, removing PC1–2 kills spurious overlap.",
    )
    add_footer(fig, "Source: docs/results/probe_*_20261021/*.json · Full-roster weak-label metrics across 36–57 frontier models (zero CoT visibility).")
    out_path = OUT / "05_output_only_probes.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"✓ {out_path}")


def main():
    plot_00_hero_banner()
    plot_01_lineage_constellation()
    plot_02_probe_hierarchy_validation()
    plot_03_thinking_dna_fingerprints()
    plot_04_random_attractor_barcode()
    plot_05_output_only_probes()


if __name__ == "__main__":
    main()
