"""ModelSpec: a logical model + where/how to call it.

Replaces the old Provider abstraction. The model name is the narrative unit;
endpoint / auth / payload-style are per-model attributes (usually inherited from
config `defaults`).
"""
from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

ANTHROPIC_VERSION = "2023-06-01"


@dataclass
class ModelSpec:
    name: str                                   # narrative unit + jsonl filename
    model_id: str                               # what actually hits the API
    base_urls: list[str]                        # 1+ endpoints (list = failover)
    api_key: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    style: str = "openai"                       # anthropic | gemini | openai (报文方言)
    source: str = ""                            # provenance tag (自定义来源标签)
    proxy: str = ""                             # 每模型可选代理 (http://user:pass@host:port); 空则回落到 http_proxy 环境变量
    task_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict, defaults: dict | None = None) -> "ModelSpec":
        defaults = defaults or {}
        name = d.get("name") or d.get("model")
        if not name:
            raise ValueError(f"model entry missing `name`: {d!r}")
        model_id = d.get("model_id") or name

        # connection info lives under `endpoint:` block (grouped form); fall back
        # to top-level keys (flat form) and finally to defaults.
        ep = d.get("endpoint")
        conn = ep if isinstance(ep, dict) else {}

        def pick(key: str):
            if key in conn:
                return conn[key]
            if key in d:
                return d[key]
            return defaults.get(key)

        raw = pick("base_url") or pick("base_urls")
        if raw is None and isinstance(ep, str):
            raw = ep
        if raw is None:
            raise ValueError(f"model {name!r}: no base_url (set endpoint.base_url)")
        urls = [raw] if isinstance(raw, str) else list(raw)
        urls = [u.rstrip("/") for u in urls if u]
        if not urls:
            raise ValueError(f"model {name!r}: empty base_url")

        key = pick("api_key") or ""
        env = pick("api_key_env")
        if not key and env:
            key = os.environ.get(env, "")

        style = str(pick("style") or "openai").lower()
        if style not in _STYLES:
            raise ValueError(f"model {name!r}: unknown style {style!r}; known: {sorted(_STYLES)}")

        headers = dict(defaults.get("headers") or {})
        headers.update(pick("headers") or {})

        return cls(
            name=str(name),
            model_id=str(model_id),
            base_urls=urls,
            api_key=key,
            headers=headers,
            style=style,
            source=str(pick("source") or ""),
            proxy=str(pick("proxy") or ""),
            task_overrides=dict(d.get("task_overrides") or {}),
        )

    def chat_path(self) -> str:
        # anthropic 走原生 Messages API (base_url 已含 /v1); gemini_native 走原生
        # generateContent (base_url 不含版本段); 其余走 OpenAI 兼容 /chat/completions
        if self.style == "anthropic":
            return "/messages"
        if self.style == "gemini_native":
            return f"/v1beta/models/{self.model_id}:generateContent"
        return "/chat/completions"

    def endpoint(self, idx: int, path: str | None = None) -> str:
        return self.base_urls[idx % len(self.base_urls)] + (path or self.chat_path())

    def auth_headers(self) -> dict[str, str]:
        # anthropic: x-api-key + anthropic-version; openai/gemini: Authorization: Bearer
        if self.style == "anthropic":
            h = {"anthropic-version": ANTHROPIC_VERSION}
            if self.api_key:
                h["x-api-key"] = self.api_key
            return h
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def adapt_payload(self, payload: dict) -> dict:
        return _STYLES[self.style](deepcopy(payload))


def _style_openai(p: dict) -> dict:
    # OpenAI chat/completions: 用 reasoning_effort 控推理; enabled=False 时不发 (4o 类模型不认)。
    # reasoning.effort ("high"/...) 若给出则透传, 否则 medium (reasoning_style 需要 high)。
    r = p.pop("reasoning", None)
    if isinstance(r, dict) and r.get("enabled") and "reasoning_effort" not in p:
        p["reasoning_effort"] = r.get("effort") or "medium"
    return p


def _style_gemini(p: dict) -> dict:
    # Gemini (OpenAI 兼容): reasoning_effort none|low|medium|high, "none" 关思考。
    r = p.pop("reasoning", None)
    if isinstance(r, dict) and "reasoning_effort" not in p:
        if r.get("enabled"):
            p["reasoning_effort"] = r.get("effort") or "low"
        else:
            p["reasoning_effort"] = "none"
    return p


def _style_anthropic(p: dict) -> dict:
    # Anthropic: thinking {type: enabled|disabled}; 显式透传的 thinking 优先 (reasoning_style
    # 走 config 的 adaptive+effort:max)。仅当无显式 thinking 时才由 reasoning 派生; 开思考时
    # 补 budget_tokens 且保证 max_tokens > budget (extended thinking 硬性要求)。
    r = p.pop("reasoning", None)
    if "thinking" not in p and isinstance(r, dict) and "enabled" in r:
        if r["enabled"]:
            budget = int(r.get("budget_tokens") or 8000)
            p["thinking"] = {"type": "enabled", "budget_tokens": budget}
            if int(p.get("max_tokens") or 0) <= budget:
                p["max_tokens"] = budget + 4000
        else:
            p["thinking"] = {"type": "disabled"}
    return p


def _style_gemini_native(p: dict) -> dict:
    # Gemini 原生 generateContent: messages -> contents, 采样参数收进 generationConfig,
    # thinkingConfig.includeThoughts 开启思考输出。model 在 URL 里, 不进 body。
    p.pop("reasoning", None)
    p.pop("model", None)
    msgs = p.pop("messages", [])
    p["contents"] = [{"role": "model" if m.get("role") == "assistant" else "user",
                      "parts": [{"text": m.get("content", "")}]} for m in msgs]
    gc = p.pop("generationConfig", None) or {}
    if "temperature" in p:
        gc.setdefault("temperature", p.pop("temperature"))
    if "max_tokens" in p:
        gc.setdefault("maxOutputTokens", p.pop("max_tokens"))
    gc.setdefault("thinkingConfig", {}).setdefault("includeThoughts", True)
    p["generationConfig"] = gc
    return p


_STYLES = {
    "anthropic": _style_anthropic,
    "gemini": _style_gemini,
    "gemini_native": _style_gemini_native,
    "openai": _style_openai,
}
