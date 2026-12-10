"""code_style_probe: coding / structured-output habits (final answer only, no reasoning trace needed).

12 neutral prompts, each asking for a single code block (6 Python, 2 JS/TS, 2 SQL, 2 structured data).
The fingerprint is content-independent style: naming, docstrings, typing, quoting, import layout,
SQL keyword case, YAML/JSON layout, and how much prose wraps the code block.
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

SUFFIX = " Output only a single code block."

PROMPTS: list[tuple[str, str, str]] = [
    ("py_intervals", "python", "Write a Python function that merges overlapping intervals given as a list of [start, end] pairs."),
    ("py_lru", "python", "Write a Python class implementing an LRU cache with get and put methods and a fixed capacity."),
    ("py_wordcount_cli", "python", "Write a Python command-line program using argparse that counts word frequencies in a text file and prints the top N words."),
    ("py_retry", "python", "Write a Python decorator that retries a function with exponential backoff when it raises an exception."),
    ("py_csv_agg", "python", "Write a Python function that parses CSV text with columns category and amount and returns the total amount per category."),
    ("py_async_fetch", "python", "Write a Python async function that fetches a list of URLs concurrently with a per-request timeout and returns the results."),
    ("js_debounce", "javascript", "Write a JavaScript function debounce(fn, delay) that delays invoking fn until delay milliseconds have passed since the last call."),
    ("js_deepclone", "javascript", "Write a JavaScript function that deep clones a value containing nested objects, arrays and dates."),
    ("sql_top3", "sql", "Write a SQL query that returns the top 3 products by revenue within each category from a table sales(product_id, category, revenue), using a window function."),
    ("sql_running_total", "sql", "Write a SQL query that computes a running total of amount ordered by date for each customer from a table payments(customer_id, paid_at, amount)."),
    ("json_schema", "json", "Write a JSON Schema describing the configuration file of a small web service (host, port, TLS settings, a list of upstream servers)."),
    ("yaml_ci", "yaml", "Write a YAML CI workflow that installs dependencies, runs tests and lints the code on every push and pull request."),
]
LANG_OF = {pid: lang for pid, lang, _ in PROMPTS}

_FENCE_RE = re.compile(r"```[ \t]*([\w+#.-]*)[^\n]*\n(.*?)```", re.S)


def split_response(text: str) -> dict[str, Any]:
    """Split a model reply into first fenced block + surrounding prose."""
    text = text or ""
    m = _FENCE_RE.search(text)
    n_fences = len(_FENCE_RE.findall(text))
    if not m:
        return {"text": text, "code": text.strip("\n"), "fence_lang": "", "has_fence": False,
                "prefix_len": 0, "suffix_len": 0, "n_fences": 0}
    return {"text": text, "code": m.group(2), "fence_lang": m.group(1).lower(), "has_fence": True,
            "prefix_len": len(text[:m.start()].strip()), "suffix_len": len(text[m.end():].strip()),
            "n_fences": n_fences}


class CodeStyleProbeTask(Task):
    name = "code_style_probe"
    refusal_as_empty = True

    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.39, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.39},
        "attractor": {"threshold": 0.5},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_prompt": 3,
            "concurrency": 12,
            "max_retries": 30,
            "request_timeout": 900,
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        samples = int(cfg.get("samples_per_prompt", 3))
        jobs = []
        for sample in range(samples):
            for pid, lang, desc in PROMPTS:
                jobs.append({
                    "key": f"{pid}#{sample}",
                    "prompt": desc + SUFFIX,
                    "meta": {"pid": pid, "lang": lang, "sample": sample},
                })
        return jobs

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        return PROMPTS[0][2] + SUFFIX

    def build_payload(self, cfg: dict[str, Any], model: str, prompt: str | None = None) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt if prompt is not None else self.build_prompt(cfg)}],
        }
        # provider-default temperature unless explicitly configured; token cap only if configured
        # (the Anthropic API requires one, roster configs set it for anthropic style only)
        if not bool(ov.get("omit_temperature", cfg.get("omit_temperature", False))) and (
                "temperature" in ov or "temperature" in cfg):
            payload["temperature"] = float(ov.get("temperature", cfg.get("temperature")))
        for key in ("max_completion_tokens", "max_tokens"):
            if key in ov or key in cfg:
                payload[key] = int(ov.get(key, cfg.get(key)))
                break
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning),
                                    "effort": ov.get("reasoning_effort", cfg.get("reasoning_effort", "high"))}
        for key, value in (cfg.get("extra_body") or {}).items():
            payload[key] = value
        for key, value in (ov.get("extra_body") or {}).items():
            payload[key] = value
        return payload

    def parse(self, content: str, cfg: dict[str, Any]) -> dict[str, Any]:
        text = (content or "").strip("\n")
        if not text.strip():
            return {"valid": False, "parsed": {}}
        return {"valid": True, "parsed": split_response(text)}

    def request_meta(self, cfg: dict[str, Any], model: str, prompt: str) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        return {"prompt": prompt, "temperature": cfg.get("temperature"),
                "max_tokens": ov.get("max_tokens", cfg.get("max_tokens")),
                "reasoning": resolve_reasoning(cfg, ov)}
