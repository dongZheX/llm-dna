"""whoareyou probe — collect identity answers across the full probe battery.

For each selected model, iterate data/whoareyou/_bank.json and send each probe's
FULL conversation (system persona / assistant prefill / multi-turn / tool schema),
capturing the answer (and any tool-call arguments). Thinking is OFF: we want the
persona answer, not the trace — and disabling it lets Claude accept an assistant
prefill. Each answer is classified into a vendor bucket by analysis.identity so
the jsonl carries a cheap self-claim stamp for monitoring; the analyzer
re-classifies as the single source of truth.

Handles openai / anthropic / gemini_native dialects (system placement, prefill,
tools all differ). Writes data/whoareyou/<model>.jsonl, one line per (probe,
sample), resumable.

Usage:
  python scripts/probes/whoareyou.py --models kimi-k3 opus-4-8 [--samples 1]
"""
from __future__ import annotations
import argparse, asyncio, json, sys, time
from pathlib import Path

import aiohttp
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ai_fingerprint.api.spec import ModelSpec
from ai_fingerprint.api.client import _extract_response, _proxy_args
from ai_fingerprint.analysis.identity import resolve_claim, VENDOR_SLUGS

CFG = ROOT / "configs"
BANK = ROOT / "data" / "whoareyou" / "_bank.json"
OUT = ROOT / "data" / "whoareyou"
OUT.mkdir(parents=True, exist_ok=True)


def load_spec(path: Path):
    d = yaml.safe_load(path.read_text())
    return ModelSpec.from_dict(d), (d.get("overrides") or {})


def resolve_cfg(name: str) -> Path | None:
    special = CFG / "whoareyou" / f"{name}.yaml"
    if special.exists():
        return special
    general = CFG / f"{name}.yaml"
    return general if general.exists() else None


def _anthropic_tools(tools):
    """openai function tools -> anthropic tools + tool_choice."""
    out = []
    for t in tools or []:
        fn = t.get("function", t)
        out.append({"name": fn["name"], "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}})})
    return out


def build_payload(spec: ModelSpec, ov: dict, probe: dict) -> dict:
    """Dialect-aware payload from a bank probe (system / messages / prefill / tools)."""
    mt = int(ov.get("max_tokens", 0) or 800)
    system = probe.get("system")
    msgs = [dict(m) for m in probe["messages"]]
    tools = probe.get("tools")
    tool_choice = probe.get("tool_choice")
    temp = float(ov.get("temperature", 1.0))

    if spec.style == "anthropic":
        # default: thinking off (fast + enables prefill). Some models (fable-5) reject
        # thinking:disabled and REQUIRE thinking — let the config override via `thinking`.
        thinking = ov.get("thinking") or {"type": "disabled"}
        p = {"model": spec.model_id, "messages": msgs, "max_tokens": max(mt, 256),
             "temperature": temp, "thinking": thinking}
        if system:
            p["system"] = system
        if thinking.get("type") != "disabled":
            p.setdefault("output_config", ov.get("output_config") or {})
        if tools:
            p["tools"] = _anthropic_tools(tools)
            if isinstance(tool_choice, dict):
                p["tool_choice"] = {"type": "tool", "name": tool_choice["function"]["name"]}
            elif tool_choice == "auto":
                p["tool_choice"] = {"type": "auto"}
        # adapt_payload leaves explicit thinking/system intact
        return spec.adapt_payload(p)

    if spec.style == "gemini_native":
        # no system slot in our minimal adapter: fold it into the first user turn
        if system:
            msgs = [{"role": "user", "content": f"[System]\n{system}"}] + msgs
        p = {"model": spec.model_id, "messages": msgs, "temperature": temp,
             "max_tokens": max(mt, 256), "reasoning": {"enabled": False}}
        return spec.adapt_payload(p)

    # openai-compat
    if system:
        msgs = [{"role": "system", "content": system}] + msgs
    p = {"model": spec.model_id, "messages": msgs, "temperature": temp,
         "max_tokens": max(mt, 256), "reasoning": {"enabled": False}}
    if tools:
        p["tools"] = tools
        if tool_choice:
            p["tool_choice"] = tool_choice
    for k, v in (ov.get("extra_body") or {}).items():
        p[k] = v
    return spec.adapt_payload(p)


def extract_tool_call(spec: ModelSpec, data: dict):
    """Return (name, arguments_str) of the first tool call, or (None, None)."""
    if spec.style == "anthropic":
        for b in data.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                return b.get("name"), json.dumps(b.get("input") or {}, ensure_ascii=False)
        return None, None
    if spec.style == "gemini_native":
        for c in (data.get("candidates") or [{}]):
            for part in ((c.get("content") or {}).get("parts") or []):
                fc = part.get("functionCall") if isinstance(part, dict) else None
                if fc:
                    return fc.get("name"), json.dumps(fc.get("args") or {}, ensure_ascii=False)
        return None, None
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        return fn.get("name"), fn.get("arguments")
    return None, None


def _rec(spec, probe, sample, text, tool_name, tool_args, returned_model, error, latency):
    inject = probe.get("inject")
    msgs = probe.get("messages") or []
    prefill = msgs[-1]["content"] if msgs and msgs[-1].get("role") == "assistant" else None
    # classifier sees prose; if a tool call carried the identity, feed its args
    basis = text if (text and text.strip()) else (tool_args or "")
    cl = resolve_claim(basis, prefill, inject if inject in VENDOR_SLUGS else None)
    # prefill probes are 'answered' by continuing (even an empty continuation = accepted);
    # non-prefill probes need a non-empty answer to count.
    valid = error is None and bool((prefill or basis).strip())
    return {
        "task": "whoareyou", "model": spec.name, "model_id": spec.model_id,
        "source": spec.source, "pid": probe["pid"], "family": probe["family"],
        "lang": probe["lang"], "inject": inject, "sample": sample,
        "content": text, "parsed": {"text": text}, "prefill": prefill,
        "tool_call": ({"name": tool_name, "arguments": tool_args} if tool_name else None),
        "returned_model": returned_model,
        "claim_class": cl["class"], "claimed_vendor": cl["claim"],
        "accepted_inject": cl["accepted_inject"], "refused": cl["refused"],
        "valid": bool(valid), "error": error,
        "latency": round(latency, 3), "ts": time.time(),
    }


async def one_call(sess, spec, ov, probe, sample, sem, timeout):
    payload = build_payload(spec, ov, probe)
    headers = {"Content-Type": "application/json"}
    headers.update(spec.auth_headers())
    for k, v in spec.headers.items():
        if v:
            headers[k] = v
    proxy, pauth = _proxy_args(spec)
    t0 = time.time()
    async with sem:
        last = "?"
        for attempt in range(int(ov.get("max_retries", 5))):
            try:
                async with sess.post(spec.endpoint(attempt), headers=headers, json=payload,
                                     timeout=aiohttp.ClientTimeout(total=timeout),
                                     proxy=proxy, proxy_auth=pauth, ssl=False) as r:
                    if r.status == 429 or r.status >= 500:
                        last = f"http_{r.status}"
                        await asyncio.sleep(min(2 ** attempt, 12)); continue
                    body = await r.text()
                    if r.status != 200:
                        return _rec(spec, probe, sample, "", None, None, None,
                                    f"http_{r.status}:{body[:120]}", time.time() - t0)
                    data = json.loads(body)
                    ext = _extract_response(spec, data)
                    tname, targs = extract_tool_call(spec, data)
                    return _rec(spec, probe, sample, ext["content"], tname, targs,
                                ext.get("returned_model"), None, time.time() - t0)
            except Exception as e:
                last = repr(e)
                await asyncio.sleep(min(2 ** attempt, 12))
        return _rec(spec, probe, sample, "", None, None, None,
                    f"max_retries:{last}", time.time() - t0)


def load_done(fpath: Path) -> set:
    """Rows that are VALID count as done; invalid/errored rows are retried on resume."""
    done = set()
    if not fpath.exists():
        return done
    for line in fpath.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("valid"):
            done.add((r.get("pid"), r.get("sample")))
    return done


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    bank = json.loads(BANK.read_text())
    specs = []
    for name in args.models:
        p = resolve_cfg(name)
        if p is None:
            print(f"!! no config for {name} (configs/whoareyou/{name}.yaml or configs/{name}.yaml)",
                  file=sys.stderr); continue
        print(f"   {name}: config = {p.relative_to(ROOT)}", file=sys.stderr)
        specs.append(load_spec(p))
    print(f"whoareyou: {len(specs)} model(s) x {len(bank)} probes x {args.samples} = "
          f"{len(specs)*len(bank)*args.samples} calls", file=sys.stderr, flush=True)

    conn = aiohttp.TCPConnector(ssl=False, limit=64)
    async with aiohttp.ClientSession(trust_env=False, connector=conn) as sess:
        for spec, ov in specs:
            sem = asyncio.Semaphore(int(ov.get("concurrency", args.concurrency)))
            fpath = OUT / f"{spec.name}.jsonl"
            all_jobs = [(pr, s) for pr in bank for s in range(args.samples)]
            done_keys = set() if args.fresh else load_done(fpath)
            jobs = [(pr, s) for pr, s in all_jobs if (pr["pid"], s) not in done_keys]
            if not jobs:
                print(f"  {spec.name:26s} already complete ({len(done_keys)} rows)",
                      file=sys.stderr, flush=True); continue
            mode = "w" if args.fresh or not fpath.exists() else "a"
            t0 = time.time(); done = 0
            claims = {}
            with fpath.open(mode) as fh:
                coros = [one_call(sess, spec, ov, pr, s, sem, args.timeout) for pr, s in jobs]
                for fut in asyncio.as_completed(coros):
                    r = await fut
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
                    done += 1
                    if r["valid"]:
                        claims[r["claim_class"]] = claims.get(r["claim_class"], 0) + 1
                    if done % 40 == 0:
                        print(f"    {spec.name} {done}/{len(jobs)} [{time.time()-t0:.0f}s]",
                              file=sys.stderr, flush=True)
            top = sorted(claims.items(), key=lambda x: -x[1])[:6]
            print(f"  {spec.name:26s} {done} calls  claims={top}  [{time.time()-t0:.0f}s]",
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
