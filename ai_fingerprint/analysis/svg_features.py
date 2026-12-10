"""Structural and source-style features for generated SVG documents."""
from __future__ import annotations

import collections
import hashlib
import math
import os
import pickle
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


TAG_RE = re.compile(r"<\s*(?!/|!|\?)([A-Za-z_:][\w:.-]*)\b")
ATTR_RE = re.compile(r"\s([A-Za-z_:][\w:.-]*)\s*=")
NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?")
COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|hsla?\([^)]*\)", re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
PATH_D_RE = re.compile(r"\bd\s*=\s*([\"'])(.*?)\1", re.S | re.I)
PATH_CMD_RE = re.compile(r"[AaCcHhLlMmQqSsTtVvZz]")
QUOTED_ATTR_RE = re.compile(
    r"\b(id|class|href|xlink:href|aria-label|data-name)\s*=\s*([\"']).*?\2",
    re.S | re.I,
)
DROP_NODES = {"title", "desc", "metadata", "text", "textpath"}


def local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1].lower()


def patternize_identifier(value: str) -> str:
    value = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27,}", "<uuid>", value.lower())
    value = re.sub(r"\d+", "#", value)
    value = re.sub(r"[^a-z#_-]+", "_", value)
    return value[:48]


def sanitize_svg(source: str) -> str:
    """Remove obvious labels while retaining source serialization habits."""
    source = COMMENT_RE.sub(" ", source)
    source = re.sub(r"<\?xml.*?\?>|<!doctype.*?>", " ", source, flags=re.I | re.S)
    source = QUOTED_ATTR_RE.sub(lambda m: f'{m.group(1).lower()}="<ID>"', source)
    source = COLOR_RE.sub("<COLOR>", source)
    source = NUM_RE.sub("<NUM>", source)
    source = re.sub(r">\s+<", "><", source)
    source = re.sub(r"\s+", " ", source)
    return source.strip().lower()


def canonical_no_text(source: str) -> str:
    """Canonical strict view: no text/metadata, IDs, colors, or coordinates."""
    parser = etree.XMLParser(
        remove_comments=True, recover=True, resolve_entities=False, no_network=True,
    )
    try:
        root = etree.fromstring(source.encode("utf-8", errors="replace"), parser)
    except (ValueError, etree.XMLSyntaxError):
        return sanitize_svg(source)
    for elem in list(root.iter()):
        if elem is not root and local_name(str(elem.tag)) in DROP_NODES:
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)
    for elem in root.iter():
        attrs = []
        for key, value in elem.attrib.items():
            key_name = local_name(str(key))
            if key_name in {"id", "class", "href", "xlink:href", "aria-label", "data-name"}:
                value = "<ID>"
            value = COLOR_RE.sub("<COLOR>", str(value))
            value = NUM_RE.sub("<NUM>", value)
            attrs.append((str(key), value))
        elem.attrib.clear()
        for key, value in sorted(attrs):
            elem.set(key, value)
        if elem.text:
            elem.text = COLOR_RE.sub("<COLOR>", NUM_RE.sub("<NUM>", elem.text))
        elem.tail = None
    return etree.tostring(root, method="c14n", with_comments=False).decode("utf-8")


def structural_features(source: str) -> dict[str, float]:
    """Measure DOM/geometry choices separately from literal source n-grams."""
    feat: dict[str, float] = {}
    n_chars = max(len(source), 1)
    feat["meta:log_bytes"] = math.log1p(len(source.encode("utf-8")))
    feat["meta:log_lines"] = math.log1p(source.count("\n") + 1)
    feat["meta:whitespace_ratio"] = sum(c.isspace() for c in source) / n_chars
    feat["meta:newline_ratio"] = source.count("\n") / n_chars
    feat["meta:comment_count"] = len(COMMENT_RE.findall(source))
    feat["meta:style_attr_count"] = len(re.findall(r"\bstyle\s*=", source, re.I))
    feat["meta:self_close_count"] = len(re.findall(r"/\s*>", source))
    feat["meta:single_quote_ratio"] = source.count("'") / max(source.count("'") + source.count('"'), 1)
    feat["meta:has_xml_decl"] = float(source.lstrip().startswith("<?xml"))
    feat["meta:has_doctype"] = float("<!doctype" in source.lower())

    tags = [local_name(x) for x in TAG_RE.findall(source)]
    attrs = [local_name(x) for x in ATTR_RE.findall(source)]
    for key, value in collections.Counter(tags).items():
        feat[f"tag:{key}"] = math.log1p(value)
        feat[f"tag_ratio:{key}"] = value / max(len(tags), 1)
    for key, value in collections.Counter(attrs).items():
        feat[f"attr:{key}"] = math.log1p(value)
        feat[f"attr_ratio:{key}"] = value / max(len(attrs), 1)
    feat["meta:log_tags"] = math.log1p(len(tags))
    feat["meta:log_attrs"] = math.log1p(len(attrs))
    feat["meta:attr_per_tag"] = len(attrs) / max(len(tags), 1)

    numbers = NUM_RE.findall(source)
    decimals = []
    for token in numbers:
        mantissa = token.lower().split("e", 1)[0]
        decimals.append(len(mantissa.rsplit(".", 1)[1]) if "." in mantissa else 0)
    feat["num:log_count"] = math.log1p(len(numbers))
    feat["num:negative_ratio"] = sum(x.startswith("-") for x in numbers) / max(len(numbers), 1)
    feat["num:integer_ratio"] = sum(x == 0 for x in decimals) / max(len(decimals), 1)
    feat["num:mean_decimals"] = statistics.fmean(decimals) if decimals else 0.0
    feat["num:max_decimals"] = max(decimals, default=0)
    for places in range(5):
        feat[f"num:decimal_{places}_ratio"] = sum(x == places for x in decimals) / max(len(decimals), 1)
    feat["num:decimal_5plus_ratio"] = sum(x >= 5 for x in decimals) / max(len(decimals), 1)

    commands = PATH_CMD_RE.findall(" ".join(m.group(2) for m in PATH_D_RE.finditer(source)))
    for key, value in collections.Counter(commands).items():
        feat[f"path_cmd:{key}"] = math.log1p(value)
        feat[f"path_cmd_ratio:{key}"] = value / max(len(commands), 1)
    feat["path:log_commands"] = math.log1p(len(commands))
    feat["path:relative_ratio"] = sum(c.islower() for c in commands) / max(len(commands), 1)

    colors = COLOR_RE.findall(source)
    feat["color:log_count"] = math.log1p(len(colors))
    feat["color:short_hex_ratio"] = sum(len(c) == 4 for c in colors) / max(len(colors), 1)
    feat["color:uppercase_hex_ratio"] = sum(
        c.startswith("#") and any(x.isupper() for x in c) for c in colors
    ) / max(len(colors), 1)
    feat["color:function_ratio"] = sum(not c.startswith("#") for c in colors) / max(len(colors), 1)

    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    try:
        root = etree.fromstring(source.encode("utf-8", errors="replace"), parser)
    except (ValueError, etree.XMLSyntaxError):
        root = None
    if root is not None:
        depths, child_counts = [], []
        id_values, class_values = [], []
        for elem in root.iter():
            depths.append(len(list(elem.iterancestors())))
            child_counts.append(len(elem))
            tag = local_name(str(elem.tag))
            for attr, value in elem.attrib.items():
                attr = local_name(str(attr))
                key = f"tag_attr:{tag}@{attr}"
                feat[key] = feat.get(key, 0.0) + 1.0
                if attr == "id":
                    id_values.append(str(value))
                elif attr == "class":
                    class_values.extend(str(value).split())
        feat["tree:max_depth"] = max(depths, default=0)
        feat["tree:mean_depth"] = statistics.fmean(depths) if depths else 0.0
        feat["tree:mean_children"] = statistics.fmean(child_counts) if child_counts else 0.0
        feat["tree:id_ratio"] = len(id_values) / max(len(tags), 1)
        feat["tree:class_ratio"] = len(class_values) / max(len(tags), 1)
        for value, count in collections.Counter(patternize_identifier(x) for x in id_values).items():
            feat[f"id_pattern:{value}"] = math.log1p(count)
        for value, count in collections.Counter(patternize_identifier(x) for x in class_values).items():
            feat[f"class_pattern:{value}"] = math.log1p(count)
    return feat


def _view_text(source: str, variant: str) -> str:
    if variant == "raw":
        return source
    if variant == "sanitized":
        return sanitize_svg(source)
    if variant == "strict":
        return sanitize_svg(canonical_no_text(source))
    raise ValueError(f"unknown SVG variant: {variant}")


def _prep_doc(args: tuple[str, str]) -> tuple[str, dict[str, float]]:
    source, variant = args
    text = _view_text(source, variant)
    return text, structural_features(text)


_PARALLEL_MIN_DOCS = 64


def _prep_docs(sources: list[str], variant: str) -> list[tuple[str, dict[str, float]]]:
    """Per-document view text + structural features; parallel for large corpora."""
    if variant not in {"raw", "sanitized", "strict"}:
        raise ValueError(f"unknown SVG variant: {variant}")
    jobs = [(x, variant) for x in sources]
    workers = min(os.cpu_count() or 1, 16)
    if len(jobs) < _PARALLEL_MIN_DOCS or workers < 2:
        return [_prep_doc(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_prep_doc, jobs, chunksize=max(1, len(jobs) // (workers * 4))))


def vectorize_svg(sources: list[str], variant: str = "strict"):
    """Return equal-weight structural + source-style sample vectors."""
    prepped = _prep_docs(sources, variant)
    texts = [t for t, _ in prepped]

    dv = DictVectorizer()
    xs = normalize(dv.fit_transform([f for _, f in prepped]), norm="l2")
    min_df = 3 if len(texts) >= 6 else 1
    max_df = 0.995 if len(texts) >= 6 else 1.0
    tv = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=min_df, max_df=max_df,
        max_features=12000, sublinear_tf=True, lowercase=False,
    )
    try:
        xt = normalize(tv.fit_transform(texts), norm="l2")
        source_names = [f"src:{x}" for x in tv.get_feature_names_out()]
    except ValueError:
        xt = sparse.csr_matrix((len(texts), 0), dtype=float)
        source_names = []
    combined = sparse.hstack([xs, xt], format="csr") / math.sqrt(2)
    labels = [f"struct:{x}" for x in dv.get_feature_names_out()] + source_names
    return combined, labels


def _cache_key(rows: list[dict[str, Any]], variant: str) -> str:
    h = hashlib.sha1()
    h.update(Path(__file__).read_bytes())
    h.update(variant.encode())
    for row in sorted(rows, key=lambda r: (str(r["model"]), str(r.get("pokemon_case_id")),
                                           hashlib.sha1(r["source"].encode("utf-8", "replace")).hexdigest())):
        h.update(f'{row["model"]}\0{row.get("pokemon_case_id")}\0'.encode())
        h.update(hashlib.sha1(row["source"].encode("utf-8", "replace")).digest())
    return h.hexdigest()


def build_model_fingerprints(
    rows: list[dict[str, Any]], variant: str = "strict", cache_dir: str | Path | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Cached wrapper: the TF-IDF fit is corpus-wide (~20s for 1.2k SVGs) and does not
    depend on the clustering threshold, so results are memoized by content hash."""
    if cache_dir is None:
        return _build_model_fingerprints(rows, variant)
    path = Path(cache_dir) / f"svg_fp_{variant}_{_cache_key(rows, variant)}.pkl"
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            path.unlink(missing_ok=True)
    result = _build_model_fingerprints(rows, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in path.parent.glob(f"svg_fp_{variant}_*.pkl"):
        old.unlink(missing_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)
    return result


def _build_model_fingerprints(
    rows: list[dict[str, Any]], variant: str = "strict",
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Per-model fingerprint: mean of per-Pokémon-centered samples, positive part.

    Raw centroids are dominated by structure every model shares and by the subject
    itself (same 15 prompts for all), compressing cosine into ~[0.8, 1]. Subtracting
    each Pokémon's cross-model mean leaves only what a model does *differently*;
    the positive part keeps the vector non-negative for the JS / attractor readers.
    """
    sources = [row["source"] for row in rows]
    x, labels = vectorize_svg(sources, variant=variant)
    dense = x.toarray()
    cases = np.array([str(row.get("pokemon_case_id") or "") for row in rows])
    for case in set(cases):
        mask = cases == case
        dense[mask] -= dense[mask].mean(axis=0)
    names = sorted({str(row["model"]) for row in rows})
    models: dict[str, dict[str, Any]] = {}
    for name in names:
        indices = [i for i, row in enumerate(rows) if row["model"] == name]
        centroid = np.maximum(dense[indices].mean(axis=0), 0.0)
        centroid /= np.linalg.norm(centroid) or 1.0
        distribution = centroid / (centroid.sum() or 1.0)
        n_cases = {str(rows[i].get("pokemon_case_id") or "") for i in indices}
        models[name] = {
            "vector": distribution.tolist(),
            "counts": np.rint(distribution * 1_000_000).astype(int).tolist(),
            "stats": {
                "n": len(indices),
                "n_cases": len(n_cases - {""}),
                "variant": variant,
                "mean_bytes": round(float(np.mean([len(sources[i].encode("utf-8")) for i in indices])), 1),
            },
            "extra": {"feature_views": ["structure", "source_char_3_5gram"], "centered": "pokemon"},
        }
    return labels, models
