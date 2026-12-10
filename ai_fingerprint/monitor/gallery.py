"""Artifact gallery: browse rendered model outputs (svg_style, visual_coding_probe) side by side, grouped by family.

Routes (registered on the monitor app):
  /gallery                      HTML page
  /api/gallery?task=T           {tasks, pids, labels, models[{name,family}], files{pid:{model:[sample files]}}}
  /img/<task>/<model>/<file>    PNG; ?s=thumb returns a cached 360px JPEG thumbnail
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from flask import abort, jsonify, render_template, request, send_file

THUMB_W = 360
RESULTS = Path(__file__).resolve().parent.parent.parent / "docs" / "results"
_VENDORS = ("claude", "gpt", "gemini", "deepseek", "glm", "qwen", "kimi", "doubao", "minimax", "grok",
            "composer", "mimo", "step", "hy", "arrow", "inkling", "laguna")


def vendor(name: str) -> str:
    n = name.lower()
    if n.startswith(("o3", "o4")):
        return "gpt"
    for v in _VENDORS:
        if n.startswith(v):
            return v
    return re.split(r"[-_ .0-9]", n)[0]

_PNG = re.compile(r"^(?P<pid>.+)_(?P<sample>\d+)\.png$")
_SAFE = re.compile(r"^[A-Za-z0-9._@\-]+$")


def _visual_sims(task: str) -> dict:
    """Archived rendered-artifact similarity matrices (scripts/probe_svg_render.py, probe_visual_coding_report.py)."""
    out: dict = {}
    if task == "svg_style":
        f = RESULTS / "probe_svg_render_20261021" / "similarity.json"
        if f.exists():
            j = json.load(open(f))
            for k, label in (("dino", "视觉·DINOv2"), ("clip", "视觉·CLIP"), ("hand", "视觉·颜色/布局")):
                if k in j.get("views", {}):
                    out[label] = {"names": j["models"], "cosine": j["views"][k]}
        g = RESULTS / "probe_svg_render_20261021" / "residual.json"
        if g.exists():  # shared simplicity/complexity axis (PC1-2) removed: scripts/probe_svg_render_residual.py
            r = json.load(open(g))
            out["视觉·DINOv2 去共性轴"] = {"names": r["models"], "cosine": r["views"]["dino_pc2"]}
            out["视觉·DINOv2 逐题实例"] = {"names": r["models"], "cosine": r["views"]["dino_instance"]}
    elif task == "visual_coding_probe":
        f = RESULTS / "probe_visual_coding_20261021" / "similarity.json"
        if f.exists():
            j = json.load(open(f))
            for k, label in (("render_dino", "视觉·DINOv2"), ("render_clip", "视觉·CLIP"),
                             ("render_hand", "视觉·颜色/布局"), ("combined_dino", "代码+视觉(DINOv2)")):
                v = j.get("views", {}).get(k)
                if v:
                    out[label] = {"names": v["models"], "cosine": v["cosine"]}
    return out


def _render_tasks(data_dir: Path) -> list[str]:
    return sorted(p.parent.name for p in data_dir.glob("*/_render") if p.is_dir() and any(p.iterdir()))


def _labels(data_dir: Path, task: str, pids: list[str]) -> dict[str, str]:
    """Short human label per pid: Pokemon name for svg, first words of the prompt otherwise."""
    labels = {p: p for p in pids}
    if task == "svg_style":
        return {p: p.capitalize() for p in pids}
    for f in sorted((data_dir / task).glob("*.jsonl"), key=lambda x: -x.stat().st_size)[:2]:
        import json
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            pid = r.get("pid")
            prompt = (r.get("request") or {}).get("prompt") or ""
            if pid in labels and labels[pid] == pid and prompt:
                m = re.search(r"\bthat (.*)", prompt, re.S)
                labels[pid] = f"{pid}: " + (m.group(1) if m else prompt)[:110].replace("\n", " ")
        if all(v != k for k, v in labels.items()):
            break
    return labels


def register(app, get_data_dir, get_order):
    """get_data_dir() -> Path; get_order(task) -> (ordered model names, {model: family id}, cosine matrix in that order)."""

    @app.route("/gallery")
    def gallery_page():
        return render_template("gallery.html")

    @app.route("/api/gallery")
    def gallery_api():
        data_dir = get_data_dir()
        tasks = _render_tasks(data_dir)
        task = request.args.get("task") or (tasks[0] if tasks else "")
        if task not in tasks:
            return jsonify(tasks=tasks, task=task, pids=[], models=[], files={})
        rdir = data_dir / task / "_render"
        files: dict[str, dict[str, list[str]]] = {}
        present = set()
        for mdir in sorted(p for p in rdir.iterdir() if p.is_dir()):
            for png in sorted(mdir.glob("*.png")):
                m = _PNG.match(png.name)
                if m:
                    files.setdefault(m["pid"], {}).setdefault(mdir.name, []).append(png.name)
                    present.add(mdir.name)
        order, fam, cos = get_order(task)
        models = [{"name": n, "family": fam.get(n, -1), "vendor": vendor(n)} for n in order if n in present]
        models += [{"name": n, "family": -1, "vendor": vendor(n)} for n in sorted(present) if n not in set(order)]
        pids = sorted(files)
        sims = {"指纹(monitor默认)": {"names": order, "cosine": cos}}
        sims.update(_visual_sims(task))
        return jsonify(tasks=tasks, task=task, pids=pids, labels=_labels(data_dir, task, pids),
                       models=models, files=files, sims=sims)

    @app.route("/img/<task>/<model>/<fname>")
    def gallery_img(task, model, fname):
        if not (_SAFE.match(task) and _SAFE.match(model) and _SAFE.match(fname)):
            abort(404)
        src = get_data_dir() / task / "_render" / model / fname
        if not src.is_file():
            abort(404)
        if request.args.get("s") != "thumb":
            return send_file(src, mimetype="image/png", max_age=3600)
        thumb = get_data_dir() / task / "_thumb" / model / (fname[:-4] + ".jpg")
        if not thumb.exists():
            from PIL import Image
            thumb.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(src).convert("RGB")
            im.thumbnail((THUMB_W, THUMB_W * 3), Image.LANCZOS)
            im.save(thumb, "JPEG", quality=82)
        return send_file(thumb, mimetype="image/jpeg", max_age=3600)
