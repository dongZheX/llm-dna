"""visual_coding_probe: single-file HTML/CSS/JS pages and canvas scenes, compared as code AND as rendered images.

16 fixed prompts (8 UI pages, 8 graphics/animations) x 2 samples. The artifact is the page the model writes; the
fingerprint compares code/DOM habits and, after headless rendering, the visual product (see
ai_fingerprint/render.py and ai_fingerprint/analysis/visual_coding_features.py).
"""
from __future__ import annotations

import re
from typing import Any

from .base import Task, resolve_reasoning

PREFIX = ("Create a single self-contained HTML file (inline CSS and JS only, no external resources, no network) "
          "that ")
SUFFIX = ". Output only one ```html code block."

PROMPTS: list[tuple[str, str, str]] = [
    # (pid, kind, spec)
    ("ui_coffee", "ui", "is a landing page for a coffee shop called Ember & Oak, with a header, a hero section, menu highlights and a footer"),
    ("ui_pricing", "ui", "shows a SaaS pricing table with three plans (Free, Pro, Team), feature lists and a highlighted recommended plan"),
    ("ui_login", "ui", "shows a centered login form card with email, password, a remember-me checkbox, a submit button and a forgot-password link"),
    ("ui_dashboard", "ui", "is an analytics dashboard with a sidebar, four KPI cards, a bar chart and a line chart drawn with only CSS or inline SVG"),
    ("ui_weather", "ui", "shows a weather card for a city with the current temperature, an icon and a five-day forecast"),
    ("ui_kanban", "ui", "shows a kanban board with three columns (To Do, In Progress, Done) and several task cards"),
    ("ui_profile", "ui", "shows a user profile card with an avatar placeholder, name, short bio, three stats and a follow button"),
    ("ui_hero", "ui", "has a top navigation bar and a full-width hero section with a headline, a subheadline and two call-to-action buttons"),
    ("gfx_clock", "gfx", "draws an analog clock showing the current time on a canvas or in SVG, updating every second"),
    ("gfx_solar", "gfx", "animates a simplified solar system on a canvas with the sun and at least five orbiting planets"),
    ("gfx_balls", "gfx", "animates colorful bouncing balls inside a canvas with simple physics"),
    ("gfx_snake", "gfx", "shows the initial state of a playable snake game on a canvas, with a grid, the snake, a piece of food and a score"),
    ("gfx_particles", "gfx", "animates a particle fountain on a canvas"),
    ("gfx_mandelbrot", "gfx", "renders the Mandelbrot set on a canvas with a color palette"),
    ("gfx_pixel", "gfx", "draws a pixel-art character using only absolutely positioned CSS boxes or box-shadow"),
    ("gfx_sunset", "gfx", "draws a sunset landscape scene using CSS and inline SVG shapes"),
]

_FENCE_RE = re.compile(r"```[ \t]*(?:html|HTML|htm)?[ \t]*\r?\n(.*?)```", re.S)
_DOC_RE = re.compile(r"(<!doctype html.*?</html>|<html.*?</html>)", re.S | re.I)
MIN_CHARS = 200


def extract_html(text: str) -> str:
    """First html code block; otherwise a bare <!doctype>/<html> document."""
    text = text or ""
    for m in _FENCE_RE.finditer(text):
        body = m.group(1).strip()
        if re.search(r"<(html|body|div|canvas|svg|style|script|!doctype)", body, re.I):
            return body
    m = _DOC_RE.search(text)
    if m:
        return m.group(1).strip()
    # unterminated fence (truncated tail) still counts as an attempt
    m = re.search(r"```[ \t]*(?:html)?[ \t]*\r?\n(.*)$", text, re.S | re.I)
    return (m.group(1).strip() if m else "")


class VisualCodingProbeTask(Task):
    name = "visual_coding_probe"

    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.57, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.57},
        "attractor": {"threshold": 0.5},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_prompt": 2,
            "concurrency": 12,
            "max_retries": 30,
            "request_timeout": 900,
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        samples = int(cfg.get("samples_per_prompt", 2))
        jobs = []
        for sample in range(samples):
            for pid, kind, spec in PROMPTS:
                jobs.append({
                    "key": f"{pid}#{sample}",
                    "prompt": PREFIX + spec + SUFFIX,
                    "meta": {"pid": pid, "kind": kind, "sample": sample},
                })
        return jobs

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        return PREFIX + PROMPTS[0][2] + SUFFIX

    def build_payload(self, cfg: dict[str, Any], model: str, prompt: str | None = None) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt if prompt is not None else self.build_prompt(cfg)}],
        }
        # provider-default temperature unless configured; token cap only if explicitly configured
        # (the Anthropic API requires one: roster configs set max_tokens for anthropic style only)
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
        html = extract_html(content or "")
        if len(html) <= MIN_CHARS:
            return {"valid": False, "parsed": {}}
        return {"valid": True, "parsed": {"html": html, "n_chars": len(html)}}

    def request_meta(self, cfg: dict[str, Any], model: str, prompt: str) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        return {"prompt": prompt, "temperature": cfg.get("temperature"),
                "max_tokens": ov.get("max_tokens", cfg.get("max_tokens")),
                "reasoning": resolve_reasoning(cfg, ov)}
