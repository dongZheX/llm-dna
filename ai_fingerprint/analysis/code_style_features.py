"""code_style_probe analyzer: content-independent code / config style features per model.

Per sample -> {feature: value} (features namespaced by language; only defined features are kept),
per model -> mean over samples, across models -> z-score per feature.
`vector` is the positive part of the z-vector (non-negative for the generic JS / attractor readers);
the signed z-vector is kept in extra['z'] (used by the report's cosine).
"""
from __future__ import annotations

import ast
import io
import json
import math
import re
import statistics
import tokenize
from collections import Counter
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore
from ..tasks.code_style_probe import split_response

MIN_VALID = 12

_SNAKE = re.compile(r"^_*[a-z][a-z0-9]*(_[a-z0-9]+)+_*$")
_CAMEL = re.compile(r"^_*[a-z]+[A-Z][A-Za-z0-9]*$")
_SQL_KW = ["select", "from", "where", "group by", "order by", "over", "partition by", "with", "join",
           "on", "as", "sum", "row_number", "rank", "limit", "having", "desc", "asc", "and", "by"]


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def _lines(code: str) -> list[str]:
    return code.rstrip("\n").split("\n") if code.strip() else []


def _common(code: str, comment_prefix: tuple[str, ...]) -> dict[str, float]:
    lines = _lines(code)
    n = max(len(lines), 1)
    nonblank = [ln for ln in lines if ln.strip()]
    nb = max(len(nonblank), 1)
    lens = [len(ln) for ln in lines] or [0]
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in nonblank if ln.startswith(" ")]
    widths = [i for i in indents if i > 0]
    out = {
        "blank_ratio": _ratio(n - len(nonblank), n),
        "mean_line_len": statistics.fmean(lens),
        "max_line_len": float(max(lens)),
        "comment_line_rate": _ratio(sum(1 for ln in nonblank if ln.lstrip().startswith(comment_prefix)), nb),
        "tab_indent": _ratio(sum(1 for ln in nonblank if ln.startswith("\t")), nb),
        "log_lines": math.log1p(len(lines)),
    }
    if widths:
        m = Counter(widths).most_common(1)[0][0]
        base = min(widths)
        out["indent_unit"] = float(base)
        out["indent_is_4"] = float(base == 4)
        out["indent_is_2"] = float(base == 2)
        del m
    return out


# ------------------------------------------------------------------ python
def _py_features(code: str) -> dict[str, float]:
    f = {f"py:{k}": v for k, v in _common(code, ("#",)).items()}
    lines = _lines(code)
    nonblank = [ln for ln in lines if ln.strip()]
    nb = max(len(nonblank), 1)
    # tokenize-level: comments, string quotes
    sq = dq = inline_c = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.STRING:
                body = tok.string.lstrip("rbfuRBFU")
                if body.startswith(('"""', "'''")):
                    continue
                if body.startswith('"'):
                    dq += 1
                elif body.startswith("'"):
                    sq += 1
            elif tok.type == tokenize.COMMENT and tok.line.strip() != tok.string.strip():
                inline_c += 1
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    f["py:dq_ratio"] = _ratio(dq, dq + sq)
    f["py:inline_comment_rate"] = _ratio(inline_c, nb)
    f["py:main_guard"] = float(bool(re.search(r"^if __name__\s*==", code, re.M)))
    f["py:print_use"] = float(bool(re.search(r"\bprint\(", code)))
    f["py:logging_use"] = float(bool(re.search(r"\blogging\b|\blogger\.", code)))
    f["py:dataclass"] = float("dataclass" in code)
    f["py:typing_import"] = float(bool(re.search(r"^(from typing import|import typing)", code, re.M)))
    f["py:future_annotations"] = float("from __future__ import annotations" in code)
    f["py:typing_generics_old"] = float(bool(re.search(r"\b(List|Dict|Set|Tuple|Optional)\[", code)))
    f["py:builtin_generics_new"] = float(bool(re.search(r"\b(list|dict|set|tuple)\[", code)))
    f["py:pipe_union"] = float(bool(re.search(r":\s*[\w\[\], ]+\s\|\s", code)))
    f["py:fmt_percent"] = float(len(re.findall(r"[\"']\s*%\s*[\(\w]", code)))
    f["py:fmt_format"] = float(code.count(".format("))
    f["py:fmt_fstring"] = float(len(re.findall(r"\bf[\"']", code)))
    tot_fmt = f["py:fmt_percent"] + f["py:fmt_format"] + f["py:fmt_fstring"]
    for k in ("percent", "format", "fstring"):
        f[f"py:fmt_{k}"] = _ratio(f[f"py:fmt_{k}"], tot_fmt) if tot_fmt else 0.0
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        f["py:parse_ok"] = 0.0
        return f
    f["py:parse_ok"] = 1.0
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    nf = max(len(funcs), 1)
    ids: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ids.append(n.name) if not isinstance(n, ast.ClassDef) else None
            if not isinstance(n, ast.ClassDef):
                ids += [a.arg for a in n.args.args + n.args.kwonlyargs if a.arg not in ("self", "cls")]
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            ids.append(n.id)
    ids = [i for i in ids if not (i.startswith("__") and i.endswith("__"))]
    if ids:
        snake = sum(1 for i in ids if _SNAKE.match(i))
        camel = sum(1 for i in ids if _CAMEL.match(i))
        f["py:id_snake"] = _ratio(snake, len(ids))
        f["py:id_camel"] = _ratio(camel, len(ids))
        f["py:id_plain"] = _ratio(len(ids) - snake - camel, len(ids))
        f["py:id_mean_len"] = statistics.fmean(len(i) for i in ids)
        f["py:id_single_char"] = _ratio(sum(1 for i in ids if len(i) == 1), len(ids))
        f["py:id_upper_const"] = _ratio(sum(1 for i in ids if i.isupper() and len(i) > 1), len(ids))
    # docstrings
    docs = []
    for n in funcs + classes:
        d = ast.get_docstring(n, clean=False)
        if d is not None:
            docs.append(d)
    defs = max(len(funcs) + len(classes), 1)
    f["py:docstring_rate"] = _ratio(len(docs), defs)
    f["py:module_doc"] = float(ast.get_docstring(tree) is not None)
    if docs:
        f["py:doc_google"] = _ratio(sum(1 for d in docs if re.search(r"^\s*(Args|Returns|Raises|Yields):", d, re.M)), len(docs))
        f["py:doc_numpy"] = _ratio(sum(1 for d in docs if re.search(r"^\s*-{3,}\s*$", d, re.M)), len(docs))
        f["py:doc_rst"] = _ratio(sum(1 for d in docs if re.search(r":(param|return|raises?)\b", d)), len(docs))
        f["py:doc_oneline"] = _ratio(sum(1 for d in docs if "\n" not in d.strip()), len(docs))
        f["py:doc_period_end"] = _ratio(sum(1 for d in docs if d.strip().splitlines()[0].rstrip().endswith(".")), len(docs))
    # annotations
    args = [a for fn in funcs for a in fn.args.args + fn.args.kwonlyargs if a.arg not in ("self", "cls")]
    if args:
        f["py:arg_annot_rate"] = _ratio(sum(1 for a in args if a.annotation is not None), len(args))
    if funcs:
        f["py:return_annot_rate"] = _ratio(sum(1 for fn in funcs if fn.returns is not None), len(funcs))
    # control flow
    ifs = [n for n in ast.walk(tree) if isinstance(n, ast.If)]
    if ifs:
        guard = sum(1 for n in ifs if not n.orelse and n.body and isinstance(n.body[-1], (ast.Return, ast.Raise, ast.Continue)))
        f["py:guard_clause_rate"] = _ratio(guard, len(ifs))
    f["py:comp_per_line"] = _ratio(sum(isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for n in ast.walk(tree)), nb) * 10
    f["py:try_per_func"] = _ratio(sum(isinstance(n, ast.Try) for n in ast.walk(tree)), nf)
    f["py:raise_per_func"] = _ratio(sum(isinstance(n, ast.Raise) for n in ast.walk(tree)), nf)
    f["py:bare_except"] = float(any(isinstance(n, ast.ExceptHandler) and n.type is None for n in ast.walk(tree)))
    f["py:lambda_per_line"] = _ratio(sum(isinstance(n, ast.Lambda) for n in ast.walk(tree)), nb) * 10
    f["py:class_count"] = float(len(classes))
    f["py:log_func_count"] = math.log1p(len(funcs))
    f["py:async_use"] = float(any(isinstance(n, (ast.AsyncFunctionDef, ast.Await)) for n in ast.walk(tree)))
    # imports
    imps = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    if imps:
        f["py:from_import_ratio"] = _ratio(sum(isinstance(n, ast.ImportFrom) for n in imps), len(imps))
        names = [(n.module or "") if isinstance(n, ast.ImportFrom) else n.names[0].name for n in imps]
        f["py:imports_sorted"] = float(names == sorted(names))
        f["py:multi_name_import_line"] = _ratio(sum(1 for n in imps if isinstance(n, ast.Import) and len(n.names) > 1), len(imps))
        first, last = min(n.lineno for n in imps), max(n.lineno for n in imps)
        span = lines[first - 1:last]
        f["py:import_groups"] = float(1 + sum(1 for ln in span if not ln.strip()))
    return f


# ------------------------------------------------------------------ javascript
def _js_features(code: str, tag: str) -> dict[str, float]:
    f = {f"js:{k}": v for k, v in _common(code, ("//", "/*", "*")).items()}
    lines = _lines(code)
    nonblank = [ln for ln in lines if ln.strip() and not ln.strip().startswith(("//", "/*", "*"))]
    nb = max(len(nonblank), 1)
    decl = Counter(re.findall(r"\b(const|let|var)\b", code))
    d = max(sum(decl.values()), 1)
    for k in ("const", "let", "var"):
        f[f"js:{k}"] = decl[k] / d
    arrows = code.count("=>")
    kw = len(re.findall(r"\bfunction\b", code))
    f["js:arrow_rate"] = _ratio(arrows, arrows + kw)
    stmt = [ln.rstrip() for ln in nonblank if not ln.rstrip().endswith(("{", "}", "(", "[", ",", "})", "});", "]", "):", ")"))]
    f["js:semicolon_rate"] = _ratio(sum(1 for ln in stmt if ln.endswith(";")), len(stmt)) if stmt else 0.0
    sq, dq, tp = code.count("'"), code.count('"'), code.count("`")
    f["js:single_q"] = _ratio(sq, sq + dq + tp)
    f["js:template"] = _ratio(tp, sq + dq + tp)
    f["js:async_await"] = float(bool(re.search(r"\basync\b|\bawait\b", code)))
    f["js:then"] = float(".then(" in code)
    f["js:ts_types"] = float(bool(re.search(r"\):\s*\w+|:\s*(number|string|boolean|any|unknown)\b", code)))
    f["js:jsdoc"] = float("/**" in code)
    f["js:export_esm"] = float(bool(re.search(r"^\s*export\b", code, re.M)))
    f["js:module_exports"] = float("module.exports" in code)
    f["js:strict_equal"] = _ratio(len(re.findall(r"===|!==", code)), len(re.findall(r"[^=!<>]==[^=]|!=[^=]", code)) + len(re.findall(r"===|!==", code)))
    f["js:optional_chain"] = float("?." in code or "??" in code)
    f["js:space_before_fn_paren"] = float(bool(re.search(r"function\s+\w*\s\(", code)))
    f["js:is_ts_tag"] = float(tag in ("ts", "typescript"))
    f["js:trailing_comma"] = _ratio(sum(1 for i, ln in enumerate(lines[:-1]) if ln.rstrip().endswith(",") and lines[i + 1].strip().startswith(("}", "]", ")"))),
                                    max(sum(1 for i, ln in enumerate(lines[:-1]) if lines[i + 1].strip().startswith(("}", "]", ")"))), 1))
    del nb
    return f


# ------------------------------------------------------------------ sql
def _sql_features(code: str) -> dict[str, float]:
    f = {f"sql:{k}": v for k, v in _common(code, ("--",)).items()}
    low = code.lower()
    upper = lower = 0
    for kw in ("select", "from", "where", "group by", "order by", "over", "partition by", "with", "join", "as", "desc", "limit", "sum", "row_number", "rank"):
        pat = re.compile(r"\b" + kw.replace(" ", r"\s+") + r"\b", re.I)
        for m in pat.finditer(code):
            tok = m.group(0)
            if tok.isupper():
                upper += 1
            elif tok.islower():
                lower += 1
    f["sql:kw_upper_rate"] = _ratio(upper, upper + lower)
    f["sql:cte"] = float(bool(re.search(r"^\s*with\b", low, re.M)))
    f["sql:subquery"] = float(len(re.findall(r"\(\s*select\b", low)) > 0)
    f["sql:as_per_line"] = _ratio(len(re.findall(r"\bas\b", low)), max(len(_lines(code)), 1))
    f["sql:semicolon_end"] = float(code.rstrip().endswith(";"))
    f["sql:leading_comma"] = _ratio(sum(1 for ln in _lines(code) if ln.lstrip().startswith(",")), max(len(_lines(code)), 1))
    f["sql:quoted_ident"] = float(("`" in code) or bool(re.search(r'"\w+"', code)))
    f["sql:rank_fn"] = float(bool(re.search(r"\b(rank|dense_rank)\s*\(", low)))
    f["sql:row_number_fn"] = float("row_number" in low)
    f["sql:qualified_cols"] = _ratio(len(re.findall(r"\b\w+\.\w+\b", code)), max(len(_lines(code)), 1))
    f["sql:alias_t"] = float(bool(re.search(r"\bfrom\s+\w+\s+(as\s+)?[a-z]{1,2}\b", low)))
    f["sql:window_frame"] = float("rows between" in low or "range between" in low)
    return f


# ------------------------------------------------------------------ structured
def _json_features(code: str) -> dict[str, float]:
    f = {f"json:{k}": v for k, v in _common(code, ("//", "#")).items() if k in ("mean_line_len", "max_line_len", "log_lines", "indent_unit", "indent_is_4", "indent_is_2", "tab_indent", "comment_line_rate")}
    try:
        obj = json.loads(code)
        f["json:parse_ok"] = 1.0
    except ValueError:
        f["json:parse_ok"] = 0.0
        obj = None
    f["json:comment"] = float(bool(re.search(r"^\s*//", code, re.M)))
    f["json:schema_key"] = float("$schema" in code)
    m = re.search(r'"\$schema"\s*:\s*"([^"]+)"', code)
    if m:
        s = m.group(1)
        f["json:draft_2020"] = float("2020-12" in s)
        f["json:draft_07"] = float("draft-07" in s)
        f["json:draft_04"] = float("draft-04" in s)
    f["json:id_key"] = float(bool(re.search(r'"\$id"', code)))
    f["json:additional_props_false"] = float(bool(re.search(r'"additionalProperties"\s*:\s*false', code)))
    f["json:descriptions"] = _ratio(len(re.findall(r'"description"', code)), max(len(_lines(code)), 1))
    f["json:defs"] = float(bool(re.search(r'"\$defs"|"definitions"', code)))
    f["json:inline_array"] = _ratio(len(re.findall(r'\[\s*"[^"\n]*"(?:\s*,\s*"[^"\n]*")*\s*\]', code)), max(len(re.findall(r"\[", code)), 1))
    f["json:examples"] = float(bool(re.search(r'"examples?"|"default"', code)))
    f["json:required"] = float('"required"' in code)
    f["json:format_keyword"] = float('"format"' in code)
    if obj is not None:
        def depth(o: Any) -> int:
            if isinstance(o, dict):
                return 1 + max((depth(v) for v in o.values()), default=0)
            if isinstance(o, list):
                return 1 + max((depth(v) for v in o), default=0)
            return 0
        f["json:max_depth"] = float(depth(obj))
        if isinstance(obj, dict):
            keys = list(obj.keys())
            f["json:top_keys_sorted"] = float(keys == sorted(keys))
    return f


def _yaml_features(code: str) -> dict[str, float]:
    f = {f"yaml:{k}": v for k, v in _common(code, ("#",)).items() if k in ("blank_ratio", "mean_line_len", "max_line_len", "comment_line_rate", "log_lines", "indent_unit", "indent_is_4", "indent_is_2")}
    lines = _lines(code)
    n = max(len(lines), 1)
    sq = len(re.findall(r"(?<![\w])'[^'\n]*'", code))
    dq = len(re.findall(r'(?<![\w])"[^"\n]*"', code))
    f["yaml:dq_ratio"] = _ratio(dq, sq + dq)
    f["yaml:quoted_per_line"] = (sq + dq) / n
    f["yaml:inline_comment_rate"] = _ratio(sum(1 for ln in lines if re.search(r"\S\s+#", ln)), n)
    f["yaml:doc_start"] = float(code.lstrip().startswith("---"))
    f["yaml:name_keys_per_line"] = _ratio(len(re.findall(r"^\s*-?\s*name:", code, re.M)), n)
    f["yaml:on_quoted"] = float(bool(re.search(r"^[\"']on[\"']:", code, re.M)))
    f["yaml:on_list"] = float(bool(re.search(r"^on:\s*\[", code, re.M)))
    f["yaml:branches_list_inline"] = float(bool(re.search(r"branches:\s*\[", code)))
    f["yaml:multiline_run"] = _ratio(len(re.findall(r"run:\s*[|>]", code)), max(len(re.findall(r"run:", code)), 1))
    uses = re.findall(r"uses:\s*([\w./-]+)@(\S+)", code)
    if uses:
        f["yaml:action_major_pin"] = _ratio(sum(1 for _, v in uses if re.fullmatch(r"v\d+", v)), len(uses))
        f["yaml:action_sha_pin"] = _ratio(sum(1 for _, v in uses if re.fullmatch(r"[0-9a-f]{40}", v)), len(uses))
        f["yaml:checkout_v4"] = float(any(a.endswith("checkout") and v.startswith("v4") for a, v in uses))
        f["yaml:checkout_v5"] = float(any(a.endswith("checkout") and v.startswith("v5") for a, v in uses))
        f["yaml:setup_python"] = float(any("setup-python" in a for a, _ in uses))
        f["yaml:setup_node"] = float(any("setup-node" in a for a, _ in uses))
    f["yaml:matrix"] = float("matrix:" in code)
    f["yaml:cache"] = float("cache" in code)
    f["yaml:separate_lint_job"] = float(len(re.findall(r"^  [\w-]+:\s*$", code, re.M)) >= 2)
    f["yaml:runs_on_latest"] = float("ubuntu-latest" in code)
    f["yaml:pip_install_r"] = float("-r requirements" in code)
    f["yaml:flake8"] = float("flake8" in code)
    f["yaml:ruff"] = float("ruff" in code)
    f["yaml:pytest"] = float("pytest" in code)
    f["yaml:npm"] = float("npm " in code)
    return f


# ------------------------------------------------------------------ dispatch
def sample_features(lang: str, parsed: dict[str, Any]) -> dict[str, float]:
    code = parsed.get("code") or ""
    tag = parsed.get("fence_lang") or ""
    text = parsed.get("text") or ""
    f: dict[str, float] = {
        "resp:prose_prefix": float(parsed.get("prefix_len", 0) > 0),
        "resp:log_prefix": math.log1p(parsed.get("prefix_len", 0)),
        "resp:prose_suffix": float(parsed.get("suffix_len", 0) > 0),
        "resp:log_suffix": math.log1p(parsed.get("suffix_len", 0)),
        "resp:has_fence": float(bool(parsed.get("has_fence"))),
        "resp:tag_present": float(bool(tag)),
        "resp:tag_short": float(tag in ("py", "js", "ts", "yml", "md")),
        "resp:multi_fence": float(parsed.get("n_fences", 0) > 1),
        "resp:log_total_len": math.log1p(len(text)),
        "resp:log_code_len": math.log1p(len(code)),
        "resp:code_share": _ratio(len(code), max(len(text), 1)),
        "resp:starts_comment": float(code.lstrip().startswith(("#", "//", "--", "/*"))),
    }
    if lang == "python":
        f.update(_py_features(code))
    elif lang == "javascript":
        f.update(_js_features(code, tag))
    elif lang == "sql":
        f.update(_sql_features(code))
    elif lang == "json":
        f.update(_json_features(code))
    elif lang == "yaml":
        f.update(_yaml_features(code))
    return f


def collect_samples(store: JsonlStore, task: str) -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {}
    for name in store.list_models(task):
        rows = []
        for r in store.iter_records(task, name):
            p = r.get("parsed") or {}
            if r.get("valid") and p.get("text"):
                rows.append(sample_features(str(r.get("lang") or ""), p))
        if rows:
            out[name] = rows
    return out


def model_matrix(samples: dict[str, list[dict[str, float]]], min_valid: int = MIN_VALID):
    """Return (models, features, raw_means[M,F] with NaN for undefined, zscores[M,F] signed)."""
    models = [m for m, rows in sorted(samples.items()) if len(rows) >= min_valid]
    feats = sorted({k for m in models for row in samples[m] for k in row})
    raw = np.full((len(models), len(feats)), np.nan)
    for i, m in enumerate(models):
        acc: dict[str, list[float]] = {}
        for row in samples[m]:
            for k, v in row.items():
                acc.setdefault(k, []).append(v)
        for j, k in enumerate(feats):
            if k in acc:
                raw[i, j] = statistics.fmean(acc[k])
    # drop features defined for <2 models or constant
    keep = []
    for j in range(len(feats)):
        col = raw[:, j]
        ok = ~np.isnan(col)
        if ok.sum() >= 2 and np.nanstd(col) > 1e-9:
            keep.append(j)
    feats = [feats[j] for j in keep]
    raw = raw[:, keep]
    mu, sd = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
    z = (raw - mu) / sd
    z = np.nan_to_num(z, nan=0.0)
    return models, feats, raw, z


def analyze_code_style_probe(store: JsonlStore, task: str) -> dict[str, Any]:
    from ..analysis.features import _meta   # local import: features imports this module
    samples = collect_samples(store, task)
    models, feats, raw, z = model_matrix(samples)
    if not models:
        return {"support_labels": [], "models": {}}
    out: dict[str, Any] = {}
    for i, name in enumerate(models):
        pos = np.maximum(z[i], 0.0)
        dist = pos / pos.sum() if pos.sum() > 0 else pos
        rows = samples[name]
        langs = Counter()
        feat = {
            "vector": dist.tolist(),
            "counts": np.rint(dist * 1_000_000).astype(int).tolist(),
            "stats": {"n": len(rows), "n_features": len(feats)},
            "extra": {"z": z[i].round(4).tolist(), "top_features": [feats[j] for j in np.argsort(-z[i])[:5]]},
        }
        del langs
        feat.update(_meta(store, task, name))
        out[name] = feat
    return {"support_labels": feats, "models": out}
