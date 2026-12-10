"""visual_coding_probe analyzer: code/DOM habits + rendered-image view of single-file HTML pages.

Views (each: per-sample features -> per-prompt cross-model mean removed -> mean per model):
  code   : content-independent rates from the HTML/CSS/JS source (z-scored per feature over all samples)
  render : image embeddings of the headless-chrome screenshot (ai_fingerprint/render.py, method hand|dino|clip)
  both   : concat of the two L2-normalised signed vectors (/sqrt2)
`vector` (monitor) = positive part of the combined signed vector, as a distribution; signed vectors live in
extra['signed_*'] for the report. Rendering is a separate step (`ensure_rendered`), analysis only reads PNGs.
"""
from __future__ import annotations

import math
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore

TASK = "visual_coding_probe"
MIN_VALID = 8
EMB_METHOD = os.environ.get("VC_EMB_METHOD", "dino")

_TAGS = ["div", "span", "section", "header", "footer", "nav", "main", "article", "aside", "button", "input", "form",
         "label", "a", "ul", "li", "table", "tr", "td", "h1", "h2", "h3", "p", "img", "svg", "canvas", "script",
         "style", "i", "small", "select", "textarea"]
_SEMANTIC = {"section", "header", "footer", "nav", "main", "article", "aside"}
_CSS = {
    "flex": r"display\s*:\s*(inline-)?flex", "grid": r"display\s*:\s*(inline-)?grid", "grid_tpl": r"grid-template",
    "gap": r"\bgap\s*:", "lin_grad": r"linear-gradient", "rad_grad": r"radial-gradient", "shadow": r"box-shadow",
    "radius": r"border-radius", "transition": r"transition\s*:", "keyframes": r"@keyframes", "animation": r"animation\s*:",
    "css_var": r"var\(--", "root": r":root", "media": r"@media", "backdrop": r"backdrop-filter", "transform": r"transform\s*:",
    "abs": r"position\s*:\s*absolute", "fixed": r"position\s*:\s*(fixed|sticky)", "zindex": r"z-index", "important": r"!important",
    "pointer": r"cursor\s*:\s*pointer", "hover": r":hover", "pseudo_el": r"::?(before|after)", "clamp": r"clamp\(",
    "calc": r"calc\(", "filter": r"\bfilter\s*:", "box_sizing": r"box-sizing", "reset": r"\*\s*\{", "text_shadow": r"text-shadow",
    "opacity": r"opacity\s*:", "overflow": r"overflow", "letter_spacing": r"letter-spacing", "uppercase": r"text-transform\s*:\s*uppercase",
    "min_height_vh": r"min-height\s*:\s*100vh", "aspect": r"aspect-ratio", "object_fit": r"object-fit", "scroll_smooth": r"scroll-behavior",
}
_FONTS = ["system-ui", "segoe ui", "arial", "helvetica", "sans-serif", "serif", "monospace", "inter", "roboto", "-apple-system",
          "georgia", "courier", "verdana", "tahoma", "poppins", "playfair", "trebuchet", "times"]
_JS = {
    "ctx2d": r"getContext\(\s*['\"]2d", "raf": r"requestAnimationFrame", "setinterval": r"setInterval", "settimeout": r"setTimeout",
    "listener": r"addEventListener", "onclick_attr": r"\sonclick\s*=", "qs": r"querySelector", "byid": r"getElementById",
    "innerhtml": r"innerHTML", "math_random": r"Math\.random", "class_decl": r"\bclass\s+[A-Z]\w*", "strict": r"['\"]use strict['\"]",
    "iife": r"\(\s*(function|\(\s*\)\s*=>)", "date": r"new Date", "json": r"JSON\.", "fetch": r"\bfetch\(", "localstorage": r"localStorage",
    "dom_loaded": r"DOMContentLoaded", "destructure": r"(const|let)\s*[\{\[]", "spread": r"\.\.\.\w", "optional_chain": r"\?\.",
    "map_foreach": r"\.(map|forEach|filter|reduce)\(", "for_loop": r"\bfor\s*\(", "console": r"console\.", "trig": r"Math\.(sin|cos|PI)",
}
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")


def _rate(n: float, d: float) -> float:
    return n / d if d else 0.0


def code_features(html: str) -> dict[str, float]:
    low = html.lower()
    lines = html.split("\n")
    nonblank = [ln for ln in lines if ln.strip()]
    n_chars = max(len(html), 1)
    k = 1000.0 / n_chars
    f: dict[str, float] = {}
    f["m:log_chars"] = math.log1p(len(html))
    f["m:log_lines"] = math.log1p(len(lines))
    f["m:mean_line_len"] = statistics.fmean([len(ln) for ln in nonblank]) if nonblank else 0.0
    f["m:blank_ratio"] = _rate(len(lines) - len(nonblank), len(lines))
    widths = [len(ln) - len(ln.lstrip(" ")) for ln in nonblank if ln.startswith(" ")]
    widths = [w for w in widths if w > 0]
    f["m:indent_unit"] = float(min(widths)) if widths else 0.0
    f["m:tab_indent"] = _rate(sum(1 for ln in nonblank if ln.startswith("\t")), len(nonblank))
    tags = re.findall(r"<([a-z][a-z0-9]*)\b", low)
    n_tags = max(len(tags), 1)
    c = Counter(tags)
    f["m:log_tags"] = math.log1p(len(tags))
    for t in _TAGS:
        f[f"tag:{t}"] = c.get(t, 0) / n_tags
    f["tag:semantic"] = sum(c.get(t, 0) for t in _SEMANTIC) / n_tags
    for name, pat in _CSS.items():
        f[f"css:{name}"] = len(re.findall(pat, low)) * k
    css_blocks = " ".join(re.findall(r"<style[^>]*>(.*?)</style>", low, re.S))
    f["css:log_chars"] = math.log1p(len(css_blocks))
    f["css:share"] = _rate(len(css_blocks), n_chars)
    f["css:inline_style_attr"] = len(re.findall(r"\sstyle\s*=", low)) * k
    units = Counter(re.findall(r"-?\d*\.?\d+(px|rem|em|%|vw|vh|pt|fr|deg|s|ms)\b", css_blocks))
    tot_u = max(sum(units.values()), 1)
    for u in ("px", "rem", "em", "%", "vw", "vh", "fr", "s", "ms", "deg"):
        f[f"unit:{u}"] = units.get(u, 0) / tot_u
    hexes = re.findall(r"#[0-9a-f]{3,8}\b", low)
    f["col:hex"] = len(hexes) * k
    f["col:short_hex"] = _rate(sum(1 for h in hexes if len(h) == 4), len(hexes))
    f["col:upper_hex"] = _rate(sum(1 for h in re.findall(r"#[0-9a-fA-F]{3,8}\b", html) if any(ch.isupper() for ch in h)), len(hexes))
    f["col:rgb"] = len(re.findall(r"rgba?\(", low)) * k
    f["col:hsl"] = len(re.findall(r"hsla?\(", low)) * k
    f["col:log_unique"] = math.log1p(len(set(hexes)))
    lum = []
    for h in set(hexes):
        s = h[1:]
        if len(s) in (3, 4):
            s = "".join(ch * 2 for ch in s[:3])
        if len(s) >= 6:
            r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
            lum.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
    f["col:mean_lum"] = statistics.fmean(lum) / 255.0 if lum else 0.5
    m = re.search(r"body\s*\{[^}]*background(?:-color)?\s*:\s*(#[0-9a-f]{3,6})", low)
    f["col:dark_body_bg"] = 0.0
    if m:
        s = m.group(1)[1:]
        s = "".join(ch * 2 for ch in s) if len(s) == 3 else s
        if len(s) == 6:
            r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
            f["col:dark_body_bg"] = float(0.2126 * r + 0.7152 * g + 0.0722 * b < 110)
    for ft in _FONTS:
        f[f"font:{ft}"] = float(ft in low)
    classes = [t for m_ in re.findall(r"\sclass\s*=\s*[\"']([^\"']*)[\"']", html) for t in m_.split()]
    n_cls = max(len(classes), 1)
    f["cls:log_unique"] = math.log1p(len(set(classes)))
    f["cls:bem"] = sum(1 for t in classes if "__" in t or "--" in t) / n_cls
    f["cls:kebab"] = sum(1 for t in classes if "-" in t and "__" not in t and "--" not in t) / n_cls
    f["cls:camel"] = sum(1 for t in classes if re.match(r"^[a-z]+[A-Z]", t)) / n_cls
    f["cls:snake"] = sum(1 for t in classes if "_" in t and "__" not in t) / n_cls
    f["cls:per_tag"] = len(classes) / n_tags
    f["id:per_tag"] = len(re.findall(r"\sid\s*=", low)) / n_tags
    scripts = " ".join(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S))
    f["js:log_chars"] = math.log1p(len(scripts))
    f["js:share"] = _rate(len(scripts), n_chars)
    sk = 1000.0 / max(len(scripts), 1)
    for name, pat in _JS.items():
        f[f"js:{name}"] = len(re.findall(pat, scripts)) * sk if scripts else 0.0
    decl = Counter(re.findall(r"\b(const|let|var)\s", scripts))
    td = max(sum(decl.values()), 1)
    for d in ("const", "let", "var"):
        f[f"js:{d}"] = decl.get(d, 0) / td
    arrows = len(re.findall(r"=>", scripts))
    funcs = len(re.findall(r"\bfunction\b", scripts))
    f["js:arrow_share"] = _rate(arrows, arrows + funcs)
    f["js:template_lit"] = scripts.count("`") / max(len(scripts), 1) * 1000
    f["js:semicolon_end"] = _rate(sum(1 for ln in scripts.split("\n") if ln.rstrip().endswith(";")),
                                  max(sum(1 for ln in scripts.split("\n") if ln.strip()), 1))
    f["js:single_quote"] = _rate(scripts.count("'"), scripts.count("'") + scripts.count('"'))
    f["js:comment_rate"] = len(re.findall(r"^\s*//", scripts, re.M)) * sk if scripts else 0.0
    f["svg:inline"] = float("<svg" in low)
    f["svg:log_paths"] = math.log1p(low.count("<path"))
    f["svg:viewbox"] = float("viewbox" in low)
    f["misc:html_comment"] = len(re.findall(r"<!--", html)) * k
    f["misc:css_comment"] = len(re.findall(r"/\*", css_blocks)) * (1000.0 / max(len(css_blocks), 1)) if css_blocks else 0.0
    f["misc:emoji"] = math.log1p(len(_EMOJI.findall(html)))
    f["misc:viewport_meta"] = float("viewport" in low)
    f["misc:lang_attr"] = float(bool(re.search(r"<html[^>]*\blang=", low)))
    f["misc:charset"] = float("charset" in low)
    f["misc:title"] = float("<title" in low)
    f["misc:doctype_upper"] = float("<!DOCTYPE" in html)
    f["misc:external_url"] = float("http://" in low or "https://" in low)
    f["misc:lorem"] = float("lorem" in low)
    f["misc:aria"] = len(re.findall(r"\baria-", low)) * k
    f["misc:alt_attr"] = len(re.findall(r"\balt\s*=", low)) * k
    return f


def sample_path(model: str, key: str, root: Path) -> Path:
    return root / "_render" / model / (key.replace("#", "_") + ".png")


def iter_samples(store: JsonlStore, task: str = TASK):
    """yield (model, pid, key, html) for the latest valid record per key."""
    for name in store.list_models(task):
        last: dict[str, dict] = {}
        for r in store.iter_records(task, name):
            if r.get("valid") and (r.get("parsed") or {}).get("html"):
                last[r.get("job_key") or r.get("key")] = r
        for key, r in last.items():
            yield name, r.get("pid") or key.split("#")[0], key, r["parsed"]["html"]


def ensure_rendered(store: JsonlStore, task: str = TASK, workers: int = 8, models: list[str] | None = None) -> dict:
    """Render every valid page that has no PNG yet. Returns {model: {'ok': n, 'fail': n}} (+ failures in render_failures.jsonl)."""
    from ..render import render_many
    root = store.task_dir(task)
    by_model: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name, _pid, key, html in iter_samples(store, task):
        if models is None or name in models:
            by_model[name].append((key, html))
    stats = {}
    for name, items in by_model.items():
        res = render_many([(k.replace("#", "_"), h) for k, h in items], kind="html", out_dir=root / "_render" / name, workers=workers)
        ok = sum(1 for v in res.values() if v == "ok")
        stats[name] = {"ok": ok, "fail": len(res) - ok}
        bad = {k: v for k, v in res.items() if v != "ok"}
        if bad:
            import json
            with open(root / "_render" / name / "_failures.json", "w") as fh:
                json.dump(bad, fh)
    return stats


def _fill_embedding_cache(store: JsonlStore, keys_by_model: dict[str, list[str]], method: str) -> None:
    """Embed every rendered PNG that is not cached yet in ONE image_embeddings call (loads the model once)."""
    root = store.task_dir(TASK)
    todo = []   # (model, key, path)
    for name, keys in keys_by_model.items():
        have = set()
        cf = root / "_emb" / method / f"{name}.npz"
        if cf.exists():
            have = set(np.load(cf, allow_pickle=True)["keys"])
        for k in keys:
            p = sample_path(name, k, root)
            if k not in have and p.exists() and p.stat().st_size > 0:
                todo.append((name, k, p))
    if not todo:
        return
    from .visual_features import image_embeddings
    emb = image_embeddings([str(p) for _, _, p in todo], method=method)
    new: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for (name, k, _), e in zip(todo, emb):
        new[name][k] = e
    for name, add in new.items():
        cf = root / "_emb" / method / f"{name}.npz"
        old = {}
        if cf.exists():
            z = np.load(cf, allow_pickle=True)
            old = dict(zip(list(z["keys"]), z["emb"]))
        old.update(add)
        cf.parent.mkdir(parents=True, exist_ok=True)
        ks = sorted(old)
        np.savez(cf, keys=np.array(ks, dtype=object), emb=np.stack([old[k] for k in ks]))


def _embeddings(store: JsonlStore, name: str, keys: list[str], method: str) -> dict[str, np.ndarray]:
    cf = store.task_dir(TASK) / "_emb" / method / f"{name}.npz"
    if not cf.exists():
        return {}
    z = np.load(cf, allow_pickle=True)
    have = dict(zip(list(z["keys"]), z["emb"]))
    return {k: have[k] for k in keys if k in have}


def _center(vecs: dict[str, dict[str, list[np.ndarray]]]) -> dict[str, np.ndarray]:
    """vecs[model][pid] -> list of vectors. Remove per-prompt mean over models, then average per model."""
    pids = {p for m in vecs for p in vecs[m]}
    pop = {}
    for p in pids:
        means = [np.mean(vecs[m][p], axis=0) for m in vecs if p in vecs[m]]
        pop[p] = np.mean(means, axis=0)
    out = {}
    for m in vecs:
        cs = [v - pop[p] for p in vecs[m] for v in vecs[m][p]]
        out[m] = np.mean(cs, axis=0) if cs else None
    return {m: v for m, v in out.items() if v is not None}


def build_views(store: JsonlStore, method: str = EMB_METHOD, use_render: bool = True,
                sample_idx: int | None = None) -> dict[str, Any]:
    """Return everything the analyzer / report need. `sample_idx` keeps only samples '<pid>#<idx>' (split-half)."""
    samples = [s for s in iter_samples(store) if sample_idx is None or s[2].endswith(f"#{sample_idx}")]
    feats = [code_features(h) for _, _, _, h in samples]
    names = sorted({k for f in feats for k in f})
    X = np.array([[f.get(n, 0.0) for n in names] for f in feats], dtype=float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    per_model = defaultdict(lambda: defaultdict(list))
    img_vecs = defaultdict(lambda: defaultdict(list))
    code_samples = defaultdict(lambda: defaultdict(list))   # for split-half noise floor
    img_samples = defaultdict(lambda: defaultdict(list))
    keys_by_model = defaultdict(list)
    for (m, pid, key, _), z in zip(samples, Z):
        per_model[m][pid].append(z)
        keys_by_model[m].append((pid, key))
    emb_by_model = {}
    if use_render:
        _fill_embedding_cache(store, {m: [k for _, k in pk] for m, pk in keys_by_model.items()}, method)
        for m, pk in keys_by_model.items():
            emb = _embeddings(store, m, [k for _, k in pk], method)
            emb_by_model[m] = emb
            for pid, key in pk:
                if key in emb:
                    img_vecs[m][pid].append(emb[key])
    valid_n = {m: sum(len(v) for v in per_model[m].values()) for m in per_model}
    keep = [m for m in per_model if valid_n[m] >= (MIN_VALID if sample_idx is None else MIN_VALID // 2)]
    code_c = _center({m: per_model[m] for m in keep})
    img_keep = {m: img_vecs[m] for m in keep if sum(len(v) for v in img_vecs[m].values()) >= (MIN_VALID if sample_idx is None else MIN_VALID // 2)}
    img_c = _center(img_keep) if len(img_keep) >= 2 else {}
    return dict(models=sorted(keep), feature_names=names, code=code_c, render=img_c,
                per_model_code=per_model, per_model_img=img_vecs, valid_n=valid_n, method=method,
                n_rendered={m: sum(len(v) for v in img_vecs[m].values()) for m in keep})


def combine(code: dict[str, np.ndarray], render: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for m, c in code.items():
        cn = c / (np.linalg.norm(c) or 1.0)
        if m in render:
            r = render[m] / (np.linalg.norm(render[m]) or 1.0)
            out[m] = np.concatenate([cn, r]) / math.sqrt(2)
    return out   # models without a render view are left out (dimensions must match)


def analyze_visual_coding_probe(store: JsonlStore, task: str) -> dict[str, Any]:
    from ..analysis.features import _meta   # local import: features imports this module
    method = EMB_METHOD if (Path(os.environ.get("VISION_MODELS", "/tmp/vision_models")) / "dinov2-base").exists() else "hand"
    v = build_views(store, method=method)
    if not v["models"]:
        return {"support_labels": [], "models": {}}
    d_img = next(iter(v["render"].values())).shape[0] if v["render"] else 0
    labels = [f"code:{n}" for n in v["feature_names"]] + [f"img:{i}" for i in range(d_img)]
    comb = {}
    for m in v["models"]:
        c = v["code"][m] / (np.linalg.norm(v["code"][m]) or 1.0)
        if d_img:
            r = (v["render"][m] / (np.linalg.norm(v["render"][m]) or 1.0)) if m in v["render"] else np.zeros(d_img)
        else:
            r = np.zeros(0)
        comb[m] = np.concatenate([c, r]) / math.sqrt(2 if d_img else 1)
    models = {}
    for m, sv in comb.items():
        pos = np.maximum(sv, 0.0)
        dist = pos / (pos.sum() or 1.0)
        feat = {
            "vector": dist.tolist(),
            "counts": np.rint(dist * 1_000_000).astype(int).tolist(),
            "stats": {"n": int(v["valid_n"][m]), "n_rendered": int(v["n_rendered"][m]), "emb": method},
            "extra": {"signed": np.round(sv, 5).tolist()},
        }
        feat.update(_meta(store, task, m))
        models[m] = feat
    return {"support_labels": labels, "models": models}
