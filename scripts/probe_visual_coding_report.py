"""Report for visual_coding_probe: code view vs render view (dino / hand / clip) vs combined.

    python scripts/probe_visual_coding_report.py [--render] [--no-clip]
Writes docs/results/probe_visual_coding_20261021/{similarity.json,README.md,sheet_<pid>.png}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ai_fingerprint.analysis import visual_coding_features as vc
from ai_fingerprint.storage.jsonl_store import JsonlStore

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results" / "probe_visual_coding_20261021"
VENDORS = ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi", "doubao", "minimax", "grok")
SHEET_MODELS = ["gpt-4.1", "gpt-5.6-sol", "gpt-6-astra", "o3", "claude-opus-4-8", "claude-opus-5-5", "claude-sonnet-5-5",
                "gemini-2.5-pro", "gemini-3.1-pro-preview", "gemini-3.6-flash", "glm-5.3", "deepseek-v4-pro",
                "qwen3.8-max", "kimi-k3", "grok-4.7", "doubao-seed-2-1-pro"]
SHEET_PIDS = ["ui_pricing", "gfx_solar"]


def vendor(name: str) -> str:
    n = name.lower()
    if n.startswith(("o3", "o4")):
        return "gpt"
    for v in VENDORS:
        if n.startswith(v):
            return v
    return n.split("-")[0]


def unit(v):
    return v / (np.linalg.norm(v) or 1.0)


def cosmat(vecs: dict, models: list[str]) -> np.ndarray:
    M = np.stack([unit(vecs[m]) for m in models])
    return M @ M.T


def pair_metrics(models, S):
    fam = np.array([vendor(m) for m in models])
    iu = np.triu_indices(len(models), 1)
    same = fam[iu[0]] == fam[iu[1]]
    v = S[iu]
    S2 = S.copy()
    np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(1)
    has_peer = np.array([(fam == f).sum() > 1 for f in fam])
    return dict(n_models=len(models), n_same_pairs=int(same.sum()),
                within=round(float(v[same].mean()), 3), between=round(float(v[~same].mean()), 3),
                nn_same_vendor=round(float(np.mean(fam[nn][has_peer] == fam[has_peer])), 3),
                pair_auc=round(float(roc_auc_score(same, v)), 3) if 0 < same.sum() < len(same) else None)


def noise_floor(h0: dict, h1: dict):
    ms = sorted(set(h0) & set(h1))
    if len(ms) < 3:
        return None
    A = np.stack([unit(h0[m]) for m in ms]); B = np.stack([unit(h1[m]) for m in ms])
    C = A @ B.T
    self_c = np.diag(C)
    cross = C[~np.eye(len(ms), dtype=bool)]
    return dict(n_models=len(ms), self_mean=round(float(self_c.mean()), 3), self_std=round(float(self_c.std()), 3),
                cross_mean=round(float(cross.mean()), 3), match_rate=round(float(np.mean(C.argmax(1) == np.arange(len(ms)))), 3))


def top_cross(models, S, nf, k=15):
    out = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            if vendor(models[i]) != vendor(models[j]):
                out.append((float(S[i, j]), models[i], models[j]))
    out.sort(reverse=True)
    thr = (nf["self_mean"] - nf["self_std"]) if nf else None
    return [dict(a=a, b=b, cos=round(c, 3), at_replicate_level=bool(thr is not None and c >= thr)) for c, a, b in out[:k]]


def view_block(name, vecs, h0, h1):
    models = sorted(vecs)
    S = cosmat(vecs, models)
    nf = noise_floor(h0, h1)
    return name, dict(models=models, cosine=np.round(S, 4).tolist(), metrics=pair_metrics(models, S), noise_floor=nf,
                      closest_cross_family=top_cross(models, S, nf)), (models, S)


def contact_sheets(store):
    from PIL import Image, ImageDraw
    root = store.task_dir(vc.TASK)
    for pid in SHEET_PIDS:
        tiles = []
        for m in SHEET_MODELS:
            p = vc.sample_path(m, f"{pid}#0", root)
            if p.exists():
                tiles.append((m, Image.open(p).convert("RGB")))
        if not tiles:
            continue
        tw, th, lab = 320, 200, 18
        cols = 4
        rows = math.ceil(len(tiles) / cols)
        sheet = Image.new("RGB", (cols * tw, rows * (th + lab)), "white")
        d = ImageDraw.Draw(sheet)
        for i, (m, im) in enumerate(tiles):
            x, y = (i % cols) * tw, (i // cols) * (th + lab)
            sheet.paste(im.resize((tw, th)), (x, y + lab))
            d.text((x + 4, y + 3), m, fill=(0, 0, 0))
        sheet.save(OUT / f"sheet_{pid}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="render missing pages first")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    store = JsonlStore(ROOT / "data")
    if a.render:
        print(vc.ensure_rendered(store, workers=a.workers))
    methods = ["dino", "hand"] + ([] if a.no_clip else ["clip"])
    blocks, mats = {}, {}
    full = {m: vc.build_views(store, method=m) for m in methods}
    half = {(m, i): vc.build_views(store, method=m, sample_idx=i) for m in methods for i in (0, 1)}
    base = full["dino"] if "dino" in full else full[methods[0]]
    nm, blk, mat = view_block("code", base["code"], half[(methods[0], 0)]["code"], half[(methods[0], 1)]["code"])
    blocks[nm], mats[nm] = blk, mat
    for m in methods:
        nm, blk, mat = view_block(f"render_{m}", full[m]["render"], half[(m, 0)]["render"], half[(m, 1)]["render"])
        blocks[nm], mats[nm] = blk, mat
        comb = vc.combine(full[m]["code"], full[m]["render"])
        c0 = vc.combine(half[(m, 0)]["code"], half[(m, 0)]["render"]); c1 = vc.combine(half[(m, 1)]["code"], half[(m, 1)]["render"])
        nm, blk, mat = view_block(f"combined_{m}", comb, c0, c1)
        blocks[nm], mats[nm] = blk, mat

    # agreement between views over shared cross-vendor pairs
    def pair_scores(view):
        models, S = mats[view]
        return {(models[i], models[j]): S[i, j] for i in range(len(models)) for j in range(i + 1, len(models))}
    agree = {}
    code_s = pair_scores("code")
    for v in [k for k in blocks if k.startswith("render_")]:
        rs = pair_scores(v)
        keys = [k for k in code_s if k in rs]
        cross = [k for k in keys if vendor(k[0]) != vendor(k[1])]
        agree[v] = dict(n_pairs=len(keys), spearman_all=round(float(spearmanr([code_s[k] for k in keys], [rs[k] for k in keys])[0]), 3),
                        n_cross=len(cross), spearman_cross_vendor=round(float(spearmanr([code_s[k] for k in cross], [rs[k] for k in cross])[0]), 3))
    if len(methods) > 1:
        r0 = pair_scores("render_dino") if "dino" in methods else None
        for v in [k for k in blocks if k.startswith("render_") and k != "render_dino"]:
            if r0 is None:
                break
            rs = pair_scores(v)
            keys = [k for k in r0 if k in rs]
            agree[f"{v}_vs_render_dino"] = round(float(spearmanr([r0[k] for k in keys], [rs[k] for k in keys])[0]), 3)

    # coverage / render failure by vendor
    cov = {m: dict(valid=int(base["valid_n"][m]), rendered=int(base["n_rendered"][m])) for m in base["models"]}
    byv = {}
    for m, c in cov.items():
        d = byv.setdefault(vendor(m), dict(valid=0, rendered=0)); d["valid"] += c["valid"]; d["rendered"] += c["rendered"]
    for d in byv.values():
        d["render_fail_rate"] = round(1 - d["rendered"] / max(d["valid"], 1), 3)

    res = dict(task=vc.TASK, methods=methods, coverage=cov, render_failure_by_vendor=byv, views=blocks, agreement=agree)
    (OUT / "similarity.json").write_text(json.dumps(res, ensure_ascii=False))
    contact_sheets(store)

    L = ["# visual_coding_probe (2026-10-21)", "",
         "16 prompts (8 UI, 8 graphics) x 2 samples; single-file HTML, rendered headless (1280x800, seeded Math.random, 1 s).",
         "Per-prompt cross-model mean removed before averaging per model. Embedding methods: " + ", ".join(methods) + ".", "",
         "## Positive control and noise floor (vendor labels = weak ground truth)", "",
         "| view | models | within | between | 1-NN same-vendor | pair AUC | split-half self | split-half cross | self-match |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, b in blocks.items():
        m, n = b["metrics"], b["noise_floor"] or {}
        L.append(f"| {k} | {m['n_models']} | {m['within']} | {m['between']} | {m['nn_same_vendor']} | {m['pair_auc']} | "
                 f"{n.get('self_mean', '-')} | {n.get('cross_mean', '-')} | {n.get('match_rate', '-')} |")
    L += ["", "## Do the views agree? (Spearman of pair cosines, code view vs render view)", ""]
    for k, v in agree.items():
        L.append(f"- {k}: {v}")
    for k in ("code", "render_dino", "render_hand", "combined_dino"):
        if k in blocks:
            L += ["", f"## Closest cross-family pairs — {k}", "", "| pair | cos | >= replicate level |", "|---|---:|:-:|"]
            for r in blocks[k]["closest_cross_family"][:12]:
                L.append(f"| {r['a']} ~ {r['b']} | {r['cos']} | {'Y' if r['at_replicate_level'] else ''} |")
    L += ["", "## Coverage and render failures by vendor", "", "| vendor | valid pages | rendered | fail rate |", "|---|---:|---:|---:|"]
    for v, d in sorted(byv.items()):
        L.append(f"| {v} | {d['valid']} | {d['rendered']} | {d['render_fail_rate']} |")
    L += ["", "Contact sheets: `sheet_<pid>.png` (one prompt, sample 0, 16 models side by side).", ""]
    (OUT / "README.md").write_text("\n".join(L))
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
