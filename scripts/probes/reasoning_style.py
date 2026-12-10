"""reasoning_style probe — collect per-category thinking traces at MAX thinking.

For each selected model, iterate the WildBench-derived bank
(data/reasoning_style/_bank.json), sample each problem `SAMPLES` times with the
provider's *max-thinking* params, and capture the reasoning trace:

  - openai-compat (deepseek, qwen, glm, kimi, doubao, ...):
    `message.reasoning_content` / `message.reasoning` -> tier "raw".
  - anthropic (Claude): `content[]` blocks with `type == "thinking"` -> tier "summary".
  - gemini_native: `candidates[0].content.parts[]` with `thought == true` -> tier "summary".
  - reasoning_tokens>0 but no reasoning text -> tier "none".

Writes data/reasoning_style/<model>.jsonl, one line per (problem, sample).

Usage:
  python scripts/probes/reasoning_style.py --models kimi-k3 [--samples 3]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import aiohttp
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ai_fingerprint.api.spec import ModelSpec
from ai_fingerprint.api.client import _extract_response, _proxy_args

CFG = ROOT / "configs"
BANK = ROOT / "data" / "reasoning_style" / "_bank.json"
OUT = ROOT / "data" / "reasoning_style"
OUT.mkdir(parents=True, exist_ok=True)

MIN_REASON_WORDS = 15
ANTHROPIC_BUDGET = 8000
_WORD_RE = re.compile(r"[A-Za-z]+")


def load_spec(path: Path):
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelSpec.from_dict(d), (d.get("overrides") or {})


def resolve_cfg(name: str) -> Path | None:
    """reasoning_style-specific config wins, else fall back to the general one."""
    special = CFG / "reasoning_style" / f"{name}.yaml"
    if special.exists():
        return special
    general = CFG / f"{name}.yaml"
    return general if general.exists() else None


def max_think_payload(spec: ModelSpec, ov: dict, prompt: str) -> dict:
    """Payload with provider-specific MAX-thinking params + big token budget."""
    mt = max(int(ov.get("max_tokens", 0) or 0), 4096)
    p = {
        "model": spec.model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(ov.get("temperature", 1.0)),
    }
    if spec.style == "anthropic":
        p["max_tokens"] = max(mt, ANTHROPIC_BUDGET + 4000)
        p["thinking"] = {"type": "enabled", "budget_tokens": ANTHROPIC_BUDGET}
        p["temperature"] = 1.0
    elif spec.style in ("gemini", "gemini_native"):
        p["max_tokens"] = mt
        p["reasoning_effort"] = "high"
    else:
        p["max_tokens"] = mt
        p["reasoning_effort"] = "high"
    for k, v in (ov.get("extra_body") or {}).items():
        p[k] = v
    for k, v in (ov.get("reasoning_style") or {}).items():
        p[k] = v
    return spec.adapt_payload(p)


def extract_reasoning(spec: ModelSpec, data: dict) -> dict:
    """Return {reasoning, tier, reasoning_tokens}. tier: raw|summary|none."""
    if spec.style == "anthropic":
        parts = [
            b["thinking"]
            for b in (data.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking")
        ]
        text = "\n".join(parts).strip()
        return {
            "reasoning": text,
            "tier": "summary" if text else "none",
            "reasoning_tokens": None,
        }
    if spec.style == "gemini_native":
        cand_parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        parts = [
            p["text"]
            for p in cand_parts
            if isinstance(p, dict) and p.get("thought") and p.get("text")
        ]
        text = "\n".join(parts).strip()
        u = data.get("usageMetadata") or {}
        return {
            "reasoning": text,
            "tier": "summary" if text else "none",
            "reasoning_tokens": u.get("thoughtsTokenCount"),
        }
    # openai / openai-compatible
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
    u = data.get("usage") or {}
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if isinstance(rc, str) and rc.strip():
        return {"reasoning": rc, "tier": "raw", "reasoning_tokens": rt}
    return {"reasoning": "", "tier": "none", "reasoning_tokens": rt}


async def one_call(sess, spec, ov, prob, sample, sem, timeout):
    prompt = prob["prompt"]
    payload = max_think_payload(spec, ov, prompt)
    headers = {"Content-Type": "application/json"}
    headers.update(spec.auth_headers())
    for k, v in spec.headers.items():
        if v:
            headers[k] = v
    proxy, pauth = _proxy_args(spec)
    t0 = time.time()
    last = "?"
    async with sem:
        for attempt in range(6):
            try:
                async with sess.post(
                    spec.endpoint(attempt),
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                    proxy=proxy,
                    proxy_auth=pauth,
                    ssl=False,
                ) as r:
                    if r.status == 429 or r.status >= 500:
                        await asyncio.sleep(min(2 ** attempt, 12))
                        continue
                    body = await r.text()
                    if r.status != 200:
                        return _rec(spec, prob, sample, "", "", "err", None, None,
                                    f"http_{r.status}", time.time() - t0)
                    data = json.loads(body)
                    ext = _extract_response(spec, data)
                    rr = extract_reasoning(spec, data)
                    return _rec(
                        spec, prob, sample, rr["reasoning"], ext["content"],
                        rr["tier"], rr["reasoning_tokens"], ext["usage"],
                        None, time.time() - t0,
                        stop=data.get("stop_reason") or ext.get("finish_reason"),
                    )
            except Exception as e:
                await asyncio.sleep(min(2 ** attempt, 12))
                last = repr(e)
        return _rec(spec, prob, sample, "", "", "err", None, None,
                    f"max_retries:{last}", time.time() - t0)


def _rec(spec, prob, sample, reasoning, content, tier, rtok, usage, error, latency,
         stop=None):
    reason_words = len(_WORD_RE.findall(reasoning)) if reasoning else 0
    valid = (error is None) and tier in ("raw", "summary") and reason_words >= MIN_REASON_WORDS
    return {
        "task": "reasoning_style",
        "model": spec.name,
        "model_id": spec.model_id,
        "source": spec.source,
        "category": prob["category"],
        "pid": prob["pid"],
        "sample": sample,
        "reasoning": reasoning,
        "reasoning_tier": tier,
        "reasoning_tokens": rtok,
        "reason_words": reason_words,
        "content": content,
        "valid": bool(valid),
        "usage": {
            "total_tokens": (usage or {}).get("total_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
        },
        "stop_reason": stop,
        "error": error,
        "latency": round(latency, 3),
        "ts": time.time(),
    }


def load_done(fpath: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not fpath.exists():
        return done
    for line in fpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("reasoning_tier") != "err":
            done.add((r.get("pid"), r.get("sample")))
    return done


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--fresh", action="store_true",
                    help="ignore existing jsonl and re-run everything (default: resume)")
    args = ap.parse_args()

    bank = json.loads(BANK.read_text(encoding="utf-8"))
    specs = []
    for name in args.models:
        p = resolve_cfg(name)
        if p is None:
            print(f"!! no config for {name} (configs/reasoning_style/{name}.yaml or configs/{name}.yaml)",
                  file=sys.stderr)
            continue
        print(f"   {name}: config = {p.relative_to(ROOT)}", file=sys.stderr)
        specs.append(load_spec(p))
    print(
        f"reasoning_style: {len(specs)} model(s) x {len(bank)} problems x "
        f"{args.samples} samples = {len(specs) * len(bank) * args.samples} calls",
        file=sys.stderr, flush=True,
    )

    conn = aiohttp.TCPConnector(ssl=False, limit=64)
    async with aiohttp.ClientSession(trust_env=False, connector=conn) as sess:
        for spec, ov in specs:
            sem = asyncio.Semaphore(args.concurrency)
            fpath = OUT / f"{spec.name}.jsonl"
            all_jobs = [(prob, s) for prob in bank for s in range(args.samples)]
            done_keys = set() if args.fresh else load_done(fpath)
            jobs = [(prob, s) for prob, s in all_jobs if (prob["pid"], s) not in done_keys]
            t0 = time.time()
            valid = 0
            tiers: dict[str, int] = {}
            done = 0
            if done_keys:
                print(f"   {spec.name}: resume — {len(done_keys)} done, "
                      f"{len(jobs)}/{len(all_jobs)} remaining", file=sys.stderr, flush=True)
            if not jobs:
                print(f"  {spec.name:26s} already complete ({len(done_keys)} rows)",
                      file=sys.stderr, flush=True)
                continue
            mode = "w" if args.fresh or not fpath.exists() else "a"
            with fpath.open(mode, encoding="utf-8") as fh:
                coros = [one_call(sess, spec, ov, prob, s, sem, args.timeout) for prob, s in jobs]
                for fut in asyncio.as_completed(coros):
                    r = await fut
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    valid += int(r["valid"])
                    tiers[r["reasoning_tier"]] = tiers.get(r["reasoning_tier"], 0) + 1
                    if done % 20 == 0:
                        print(f"    {spec.name} {done}/{len(jobs)} "
                              f"valid={valid} [{time.time() - t0:.0f}s]",
                              file=sys.stderr, flush=True)
            print(f"  {spec.name:26s} {valid:4d}/{len(jobs)} valid  tiers={tiers}  "
                  f"[{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
