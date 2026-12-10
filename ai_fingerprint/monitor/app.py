"""ai-fingerprint web viz (Flask). Reads JSONL from data/{task}/{model}.jsonl.

Single functional block for now — "Task 家族总览": for a chosen task, show all
models' distributions plus hierarchical clustering, so it's obvious at a glance
which models are the same family.

Launch:  python -m ai_fingerprint monitor [--port 8780] [--data-dir data]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from ai_fingerprint.analysis.summary import build_summary
from ai_fingerprint.analysis.cluster import cluster_from_cosine
from ai_fingerprint.analysis.features import _RS_MARKERS, _RS_OPENERS, _RS_OPENER_OTHER, _RS_SUPPORT
from ai_fingerprint.storage.jsonl_store import JsonlStore
from ai_fingerprint.tasks import TASKS
from ai_fingerprint.tasks.base import Task
from ai_fingerprint.monitor import gallery

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR: Path = ROOT / "data"
RANGE = (1, 355)
HIST_BINS = 48

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # pick up overview.html edits without restart
app.jinja_env.auto_reload = True


def _histogram(nums, lo, hi, bins):
    step = (hi - lo + 1) / bins
    h = [0] * bins
    for x in nums:
        if lo <= x <= hi:
            h[min(int((x - lo) / step), bins - 1)] += 1
    return h


def _task_signature(store: JsonlStore, task: str) -> tuple:
    """Fingerprint the task's on-disk state so cached results invalidate on write."""
    d = store.task_dir(task)
    if not d.exists():
        return ()
    return tuple(sorted(
        (p.name, p.stat().st_mtime_ns, p.stat().st_size)
        for p in d.glob("*.jsonl")
    ))


# in-process cache: (task, threshold, signature) -> payload dict
_OVERVIEW_CACHE: dict = {}
WIDE_SUPPORT_BINS = 2000   # above this the support is a sparse feature space, not a histogram
SHOWN_SUPPORT_BINS = 96


def _common_overview(summary: dict, task: str, threshold: float, method: str,
                     alpha: float, min_frac: float, k: int) -> tuple[dict, list]:
    """Assemble the task-agnostic skeleton (order, similarity, families, meta).

    Returns (payload, order); the caller fills per-model + kind-specific fields.
    """
    cluster = summary["cluster"]
    order = cluster["order"]
    sim = summary["similarity"]
    labels = sim["labels"]
    cos = np.array(sim["cosine"], dtype=float)
    js = np.array(sim["js"], dtype=float)
    attr = np.array(sim.get("attractor", np.ones_like(cos)), dtype=float)

    idx = [labels.index(l) for l in order]
    cos_ord = cos[np.ix_(idx, idx)].round(4).tolist()
    js_ord = js[np.ix_(idx, idx)].round(4).tolist()
    attr_ord = attr[np.ix_(idx, idx)].round(4).tolist()

    families = [
        {"id": i, "members": fam, "size": len(fam)}
        for i, fam in enumerate(cluster["families"])
    ]

    payload = dict(
        task=task,
        threshold=threshold,
        method=method,
        alpha=alpha,
        min_frac=min_frac,
        k=k,
        order=order,
        cosine=cos_ord,
        js=js_ord,
        attractor=attr_ord,
        families=families,
        family_of=cluster["family_of"],
        dendro=cluster["dendro"],
        n_models=len(order),
    )
    return payload, order


def _overview_numbers(summary: dict, task: str, threshold: float, method: str,
                      alpha: float, min_frac: float, k: int) -> dict:
    lo, hi = summary.get("range", RANGE)
    payload, order = _common_overview(summary, task, threshold, method,
                                      alpha, min_frac, k)
    cluster = summary["cluster"]
    models_out = {}
    for name in order:
        m = summary["models"][name]
        s = m["stats"]
        models_out[name] = {
            "source": m.get("source", ""),
            "model_id": m["model_id"],
            "family": cluster["family_of"].get(name, -1),
            "n": s["n"], "unique": s["unique"], "mean": round(s["mean"], 1),
            "std": round(s["std"], 1), "mode": s["mode"],
            "mode_freq": s["mode_freq"],
            "errors": m.get("errors", 0),
            "refusals": m.get("refusals", 0),
            "total_tokens": m.get("total_tokens", 0),
            "mean_latency": (round(m["mean_latency"], 2)
                             if m.get("mean_latency") is not None else None),
            "hist": _histogram(m["numbers"], lo, hi, HIST_BINS),
            "top": Counter(m["numbers"]).most_common(5),
            "attractors": m.get("attractors", []),
        }
    payload.update(kind="numbers", range=[lo, hi], hist_bins=HIST_BINS,
                   nbins=HIST_BINS, models=models_out)
    return payload


def _overview_categorical(summary: dict, task: str, threshold: float, method: str,
                          alpha: float, min_frac: float, k: int) -> dict:
    payload, order = _common_overview(summary, task, threshold, method,
                                      alpha, min_frac, k)
    cluster = summary["cluster"]
    labels = summary.get("support_labels", [])
    # Very wide supports (e.g. svg_style: ~12k n-gram features) are unreadable and make
    # the payload large; ship only the features that differ most between models.
    keep = None
    if len(labels) > WIDE_SUPPORT_BINS:
        mat = np.array([summary["models"][n]["counts"] for n in order], dtype=float)
        mat /= np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        keep = np.sort(np.argsort(mat.var(axis=0))[::-1][:SHOWN_SUPPORT_BINS])
        labels = [labels[i] for i in keep]
    nbins = len(labels)
    models_out = {}
    for name in order:
        m = summary["models"][name]
        s = m["stats"]
        extra = m.get("extra", {})
        models_out[name] = {
            "source": m.get("source", ""),
            "model_id": m["model_id"],
            "family": cluster["family_of"].get(name, -1),
            "n": s.get("n", 0),
            "vocab": s.get("vocab_size", 0),
            "ttr": s.get("ttr", 0.0),
            "entropy": s.get("entropy", 0.0),
            "coverage": s.get("coverage", 0.0),
            "errors": m.get("errors", 0),
            "refusals": m.get("refusals", 0),
            "total_tokens": m.get("total_tokens", 0),
            "mean_latency": (round(m["mean_latency"], 2)
                             if m.get("mean_latency") is not None else None),
            "hist": (m.get("counts", []) if keep is None
                     else [m["counts"][i] for i in keep]),
            "top": (extra.get("top_words") or [])[:5],
            "attractors": m.get("attractors", []),
        }
    payload.update(kind="categorical", labels=labels, nbins=nbins,
                   models=models_out)
    return payload


def _build_overview(store: JsonlStore, task: str, threshold: float,
                    method: str = "cosine", alpha: float = 0.05,
                    min_frac: float = 0.05, k: int = 8) -> dict:
    lo, hi = RANGE
    summary = build_summary(store, task, lo, hi, family_threshold=threshold,
                            cluster_method=method, alpha=alpha,
                            attractor_min_frac=min_frac, attractor_max_k=k)
    if "support_labels" in summary:
        return _overview_categorical(summary, task, threshold, method,
                                     alpha, min_frac, k)
    return _overview_numbers(summary, task, threshold, method,
                             alpha, min_frac, k)


@app.route("/")
def home():
    return render_template("overview.html")


# ---- embedding fingerprint overview (Qwen3-Embedding-8B, 见 scripts/embedding_fingerprint.py) ----
_EMB_CACHE: dict = {}


def _emb_overview(task: str, threshold: float) -> dict | None:
    """从 data/<task>/_emb/_fingerprint.npz 读预算好的模型指纹, 按阈值现聚类。
    返回与 /api/overview 同构的精简 payload (order/cosine/families/family_of/dendro)。"""
    fp = DATA_DIR / task / "_emb" / "_fingerprint.npz"
    if not fp.exists():
        return None
    sig = fp.stat().st_mtime_ns
    ck = (task, round(threshold, 3), sig)
    if ck in _EMB_CACHE:
        return _EMB_CACHE[ck]
    z = np.load(fp, allow_pickle=True)
    names = z["names"].tolist()
    S = np.asarray(z["cosine"], dtype=float)
    n_shared = z["n_shared"].tolist() if "n_shared" in z.files else [0] * len(names)
    cluster = cluster_from_cosine(names, S.tolist(), family_threshold=threshold)
    order = cluster["order"]
    idx = [names.index(o) for o in order]
    cos_ord = S[np.ix_(idx, idx)].round(4).tolist()
    iu = np.triu_indices(len(names), 1)
    vals = S[iu] if len(names) > 1 else np.array([0.0])
    payload = dict(
        task=task, kind="embedding", method="cosine", threshold=round(threshold, 3),
        order=order, cosine=cos_ord,
        families=[{"id": i, "members": f, "size": len(f)}
                  for i, f in enumerate(cluster["families"])],
        family_of=cluster["family_of"], dendro=cluster["dendro"],
        n_models=len(order),
        emb_model="Qwen3-Embedding-8B",
        n_shared={n: int(s) for n, s in zip(names, n_shared)},
        sim_stats=dict(p50=round(float(np.median(vals)), 3),
                       p90=round(float(np.quantile(vals, 0.9)), 3),
                       max=round(float(vals.max()), 3)),
    )
    _EMB_CACHE.clear()
    _EMB_CACHE[ck] = payload
    return payload


@app.route("/api/embedding")
def api_embedding():
    task = request.args.get("task") or "reasoning_style"
    try:
        threshold = round(float(request.args.get("threshold", 0.55)), 3)
    except ValueError:
        threshold = 0.55
    payload = _emb_overview(task, threshold)
    if payload is None:
        return jsonify(error=f"no embedding fingerprint for task {task!r} "
                             f"(run scripts/embedding_fingerprint.py)"), 404
    return jsonify(payload)


@app.route("/api/tasks")
def api_tasks():
    store = JsonlStore(DATA_DIR)
    names = store.list_tasks()
    # Per-task defaults (method/metric/threshold/min_frac) + per-method tuned
    # presets — both live on the Task class (single source of truth). The UI
    # loads `fingerprints` on task switch and reads `presets` to auto-fill the
    # threshold/alpha when the user flips the method selector.
    fps = {n: (TASKS[n].fingerprint if n in TASKS else Task.fingerprint) for n in names}
    presets = {n: (TASKS[n].fingerprint_presets if n in TASKS
                   else Task.fingerprint_presets) for n in names}
    return jsonify(tasks=names, fingerprints=fps, presets=presets)


@app.route("/api/overview")
def api_overview():
    task = request.args.get("task") or "random_number"
    try:
        threshold = round(float(request.args.get("threshold", 0.90)), 3)
    except ValueError:
        threshold = 0.90
    method = request.args.get("method", "cosine")
    if method not in ("cosine", "chi2", "attractor"):
        method = "cosine"
    try:
        alpha = round(float(request.args.get("alpha", 0.05)), 4)
    except ValueError:
        alpha = 0.05
    try:
        min_frac = round(float(request.args.get("min_frac", 0.05)), 4)
    except ValueError:
        min_frac = 0.05
    try:
        k = max(1, int(request.args.get("k", 8)))
    except ValueError:
        k = 8

    store = JsonlStore(DATA_DIR)
    if task not in store.list_tasks():
        return jsonify(error=f"no data for task {task!r}", tasks=store.list_tasks()), 404

    key = (task, threshold, method, alpha, min_frac, k, _task_signature(store, task))
    payload = _OVERVIEW_CACHE.get(key)
    if payload is None:
        payload = _build_overview(store, task, threshold, method, alpha, min_frac, k)
        _OVERVIEW_CACHE.clear()  # small cache; only keep the latest signature set
        _OVERVIEW_CACHE[key] = payload
    return jsonify(payload)


# ---- case comparison page ----

def _cosine_sim(v1: list[float], v2: list[float]) -> float:
    a, b = np.array(v1, dtype=float), np.array(v2, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _marker_vector(text: str) -> list[int]:
    """Count hits of each marker in _RS_SUPPORT for a given text, returning a vector."""
    counts = [0] * len(_RS_SUPPORT)
    # Main markers
    for i, name in enumerate(_RS_MARKERS.keys()):
        counts[i] = len(re.findall(_RS_MARKERS[name], text, re.IGNORECASE))
    # Opener detection: check first ~200 chars
    offset = len(_RS_MARKERS)
    first_sent = text[:200]
    opener_matched = False
    for j, name in enumerate(_RS_OPENERS.keys()):
        hits = len(re.findall(_RS_OPENERS[name], first_sent, re.IGNORECASE | re.MULTILINE))
        counts[offset + j] = hits
        if hits > 0:
            opener_matched = True
    # opener:other — if no named opener matched
    if not opener_matched and first_sent.strip():
        counts[-1] = 1
    return counts


def _annotate_text(text: str) -> list[dict]:
    """Run marker regex matching on text, return annotations."""
    annotations = []
    for name, pattern in _RS_MARKERS.items():
        for m in re.finditer(pattern, text, re.IGNORECASE):
            annotations.append({
                "marker": name,
                "start": m.start(),
                "end": m.end(),
                "text": m.group(),
            })
    # Opener annotations on first ~200 chars
    first_sent = text[:200]
    for name, pattern in _RS_OPENERS.items():
        for m in re.finditer(pattern, first_sent, re.IGNORECASE | re.MULTILINE):
            annotations.append({
                "marker": name,
                "start": m.start(),
                "end": m.end(),
                "text": m.group(),
            })
    annotations.sort(key=lambda a: (a["start"], -a["end"]))
    return annotations


def _marker_counts(text: str) -> dict[str, int]:
    """Count per-marker hits for display."""
    counts = {}
    for name, pattern in _RS_MARKERS.items():
        c = len(re.findall(pattern, text, re.IGNORECASE))
        if c > 0:
            counts[name] = c
    first_sent = text[:200]
    opener_matched = False
    for name, pattern in _RS_OPENERS.items():
        c = len(re.findall(pattern, first_sent, re.IGNORECASE | re.MULTILINE))
        if c > 0:
            counts[name] = c
            opener_matched = True
    if not opener_matched and first_sent.strip():
        counts[_RS_OPENER_OTHER] = 1
    return counts


@app.route("/case")
def case_page():
    return render_template("case.html")


@app.route("/api/case/list")
def api_case_list():
    task = request.args.get("task", "reasoning_style")
    model_a = request.args.get("model_a", "")
    model_b = request.args.get("model_b", "")

    store = JsonlStore(DATA_DIR)
    models = store.list_models(task)

    if not model_a or not model_b:
        return jsonify(pids=[], models=models)

    # Read valid records for both models, index by pid
    recs_a: dict[str, dict] = {}
    for r in store.iter_records(task, model_a):
        if r.get("valid") and r.get("pid"):
            recs_a[r["pid"]] = r

    recs_b: dict[str, dict] = {}
    for r in store.iter_records(task, model_b):
        if r.get("valid") and r.get("pid"):
            recs_b[r["pid"]] = r

    # Shared pids
    shared = set(recs_a.keys()) & set(recs_b.keys())

    pids = []
    for pid in shared:
        ra, rb = recs_a[pid], recs_b[pid]
        text_a = ra.get("reasoning", "")
        text_b = rb.get("reasoning", "")
        vec_a = _marker_vector(text_a)
        vec_b = _marker_vector(text_b)
        cos = _cosine_sim(vec_a, vec_b)
        pids.append({
            "pid": pid,
            "category": ra.get("category", ""),
            "cosine": round(cos, 4),
        })

    pids.sort(key=lambda x: x["cosine"], reverse=True)
    return jsonify(pids=pids, models=models)


@app.route("/api/case/detail")
def api_case_detail():
    task = request.args.get("task", "reasoning_style")
    model_a = request.args.get("model_a", "")
    model_b = request.args.get("model_b", "")
    pid = request.args.get("pid", "")

    if not model_a or not model_b or not pid:
        return jsonify(error="missing params"), 400

    store = JsonlStore(DATA_DIR)

    # Find the record for each model
    rec_a = None
    for r in store.iter_records(task, model_a):
        if r.get("pid") == pid and r.get("valid"):
            rec_a = r
            break

    rec_b = None
    for r in store.iter_records(task, model_b):
        if r.get("pid") == pid and r.get("valid"):
            rec_b = r
            break

    if not rec_a or not rec_b:
        return jsonify(error="pid not found for one or both models"), 404

    text_a = rec_a.get("reasoning", "")
    text_b = rec_b.get("reasoning", "")

    return jsonify(
        model_a={"reasoning": text_a, "annotations": _annotate_text(text_a),
                 "counts": _marker_counts(text_a)},
        model_b={"reasoning": text_b, "annotations": _annotate_text(text_b),
                 "counts": _marker_counts(text_b)},
        category=rec_a.get("category", ""),
        pid=pid,
    )


def _gallery_order(task: str):
    """Cluster order + family ids at the task's default operating point (shares the overview cache)."""
    fp = TASKS[task].fingerprint if task in TASKS else {}
    th, method = round(float(fp.get("threshold", 0.9)), 3), fp.get("method", "cosine")
    store = JsonlStore(DATA_DIR)
    key = (task, th, method, 0.05, 0.05, 8, _task_signature(store, task))
    payload = _OVERVIEW_CACHE.get(key)
    if payload is None:
        payload = _build_overview(store, task, th, method)
        _OVERVIEW_CACHE.clear()
        _OVERVIEW_CACHE[key] = payload
    return payload["order"], payload["family_of"], payload["cosine"]


gallery.register(app, lambda: DATA_DIR, _gallery_order)


def run(host: str = "0.0.0.0", port: int = 8780, data_dir: Path | None = None) -> None:
    global DATA_DIR
    if data_dir is not None:
        DATA_DIR = Path(data_dir).resolve()
    print(f"ai-fingerprint viz: http://{host}:{port}  (data={DATA_DIR})")
    app.run(host=host, port=port, threaded=True, debug=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args()
    run(host=args.host, port=args.port, data_dir=Path(args.data_dir))


if __name__ == "__main__":
    main()
