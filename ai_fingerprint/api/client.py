"""Async HTTP client with per-model endpoint failover and retries."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import aiohttp
from yarl import URL

from ..tasks.base import Task
from .spec import ModelSpec


class ApiClient:
    """Fire one chat-completions request. High concurrency: the caller owns the
    session and semaphore; this class is stateless per request."""

    def __init__(self, request_timeout: float = 60.0, max_retries: int = 4):
        self.request_timeout = request_timeout
        self.max_retries = max_retries

    async def fetch_one(
        self,
        session: aiohttp.ClientSession,
        spec: ModelSpec,
        task: Task,
        task_cfg: dict[str, Any],
        job: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Banked tasks (build_jobs) pass a per-call job {key, prompt, meta}; classic
        # single-prompt tasks pass job=None and use build_prompt.
        prompt = job["prompt"] if job else task.build_prompt(task_cfg)
        raw_payload = (task.build_payload(task_cfg, spec.model_id, prompt=prompt)
                       if job else task.build_payload(task_cfg, spec.model_id))
        payload = spec.adapt_payload(raw_payload)
        headers = {"Content-Type": "application/json"}
        headers.update(spec.auth_headers())
        for k, v in spec.headers.items():
            if v:
                headers[k] = v

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        proxy, proxy_auth = _proxy_args(spec)
        last_err = "exhausted"
        t_start = time.time()

        for attempt in range(self.max_retries):
            url = spec.endpoint(attempt)
            try:
                async with session.post(url, headers=headers, json=payload, timeout=timeout,
                                        proxy=proxy, proxy_auth=proxy_auth) as resp:
                    status = resp.status
                    body = await resp.text()
                    if status == 429 or status >= 500:
                        delay = _retry_after(resp.headers) if status == 429 else None
                        if delay is None:
                            delay = min(2 ** attempt, 16)
                        await asyncio.sleep(delay)
                        last_err = f"http_{status}"
                        continue
                    if status != 200:
                        return self._error_record(
                            spec, task, task_cfg, prompt,
                            f"http_{status}", status, response_body=body,
                            latency=time.time() - t_start, job=job,
                        )
                    data = json.loads(body)
                    ext = _extract_response(spec, data)
                    parsed = task.parse(ext["content"], task_cfg)
                    if ext["finish_reason"] == "refusal" and getattr(task, "refusal_as_empty", False):
                        parsed = {"valid": True, "parsed": {"text": "", "refusal": True}}
                    usage = ext["usage"]
                    rec = {
                        "task": task.name,
                        "model": spec.name,
                        "model_id": spec.model_id,
                        "source": spec.source,
                        "requested_model": spec.model_id,
                        "returned_model": ext["returned_model"],
                        "id": ext["id"],
                        "system_fingerprint": ext["system_fingerprint"],
                        "raw": ext["content"],
                        "number": parsed["parsed"].get("number"),
                        "parsed": parsed["parsed"],
                        "valid": bool(parsed["valid"]),
                        "finish_reason": ext["finish_reason"],
                        "usage": {
                            "prompt_tokens": _pick_int(usage, "prompt_tokens", "input_tokens"),
                            "completion_tokens": _pick_int(usage, "completion_tokens", "output_tokens"),
                            "total_tokens": _pick_int(usage, "total_tokens"),
                            "cost": _pick_float(usage, "cost"),
                        },
                        "request": task.request_meta(task_cfg, spec.model_id, prompt),
                        "response": data,
                        "error": None,
                        "http_status": status,
                        "ts": time.time(),
                        "latency": round(time.time() - t_start, 3),
                    }
                    # Only finish_reason=stop (Anthropic: end_turn) counts as a complete answer;
                    # anything else (length/content_filter/...) is retried. Refusal is exempt and
                    # counted separately by the analyzers.
                    fr = ext["finish_reason"]
                    if getattr(task, "require_stop", True) and fr not in ("stop", "end_turn", "refusal"):
                        rec["valid"] = False
                        rec["error"] = f"finish_reason:{fr}"
                    if job:
                        rec["job_key"] = job["key"]
                        rec.update(job.get("meta") or {})
                    return rec
            except (asyncio.TimeoutError, aiohttp.ClientError) as e:
                last_err = repr(e)
                await asyncio.sleep(min(2 ** attempt, 16))
            except Exception as e:  # pragma: no cover — defensive
                last_err = repr(e)
                await asyncio.sleep(min(2 ** attempt, 16))

        return self._error_record(
            spec, task, task_cfg, prompt,
            f"max_retries:{last_err}", None, response_body=None,
            latency=time.time() - t_start, job=job,
        )

    @staticmethod
    def _error_record(spec: ModelSpec, task, task_cfg, prompt, err, http_status,
                      response_body, latency, job=None):
        rec = {
            "task": task.name,
            "model": spec.name,
            "model_id": spec.model_id,
            "source": spec.source,
            "requested_model": spec.model_id,
            "returned_model": None,
            "raw": None,
            "number": None,
            "parsed": {},
            "valid": False,
            "finish_reason": None,
            "usage": {"prompt_tokens": None, "completion_tokens": None,
                      "total_tokens": None, "cost": None},
            "system_fingerprint": None,
            "id": None,
            "request": task.request_meta(task_cfg, spec.model_id, prompt),
            "response": None,
            "response_body": response_body,
            "error": err,
            "http_status": http_status,
            "ts": time.time(),
            "latency": round(latency, 3),
        }
        if job:
            rec["job_key"] = job["key"]
            rec.update(job.get("meta") or {})
        return rec


def _extract_response(spec: ModelSpec, data: dict) -> dict[str, Any]:
    """Normalize a chat response across dialects into a common shape.

    anthropic Messages API: content[].text / stop_reason / usage.{input,output}_tokens.
    openai/gemini chat-completions: choices[0].message.content / finish_reason.
    """
    if spec.style == "anthropic":
        blocks = data.get("content") or []
        text = "".join(
            b.get("text", "") for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        return {
            "content": text,
            "finish_reason": data.get("stop_reason"),
            "returned_model": data.get("model"),
            "id": data.get("id"),
            "system_fingerprint": None,  # anthropic 无此字段
            "usage": data.get("usage") or {},
        }
    if spec.style == "gemini_native":
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts
                       if isinstance(p, dict) and not p.get("thought")).strip()
        u = data.get("usageMetadata") or {}
        return {
            "content": text,
            "finish_reason": cand.get("finishReason"),
            "returned_model": data.get("modelVersion"),
            "id": data.get("responseId"),
            "system_fingerprint": None,
            "usage": {"prompt_tokens": u.get("promptTokenCount"),
                      "completion_tokens": u.get("candidatesTokenCount"),
                      "total_tokens": u.get("totalTokenCount")},
        }
    choice = (data.get("choices") or [{}])[0]
    return {
        "content": ((choice.get("message") or {}).get("content") or "").strip(),
        "finish_reason": choice.get("finish_reason"),
        "returned_model": data.get("model"),
        "id": data.get("id"),
        "system_fingerprint": data.get("system_fingerprint"),
        "usage": data.get("usage") or {},
    }


def _proxy_args(spec: ModelSpec):
    """Resolve (proxy_url, proxy_auth) from spec.proxy.

    Returns (None, None) when unset -> the request goes DIRECT. The session runs
    with trust_env=False, so only models that explicitly set spec.proxy are
    proxied; all other endpoints connect directly. Auth embedded as
    user:pass@ is split out.
    """
    if not spec.proxy:
        return None, None
    u = URL(spec.proxy)
    auth = aiohttp.BasicAuth.from_url(u)
    return (u.with_user(None) if auth else u), auth


def _pick_int(usage: dict, *keys) -> int | None:
    for k in keys:
        v = usage.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def _pick_float(usage: dict, *keys) -> float | None:
    for k in keys:
        v = usage.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _retry_after(headers) -> float | None:
    v = headers.get("Retry-After") or headers.get("retry-after")
    if not v:
        return None
    try:
        return max(0.0, min(60.0, float(v)))
    except (TypeError, ValueError):
        return None
