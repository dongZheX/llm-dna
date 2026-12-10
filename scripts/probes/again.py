"""'again' probe — FULL run over all model configs.

One growing conversation per chain: ask a random int in [1,10], then repeat
'再来一个' for 30 turns. Range 1-10 is the decisive test: an iid sampler must
collide within ~10 draws, so no-replacement => the model reads its own history.
30 turns (~3 cycles of the pool) also exposes whether the ordering is a memorized
canonical shuffle (identical every cycle/chain) or re-shuffled each time.

Reuses ModelSpec for correct per-style payloads (anthropic/gemini/openai), auth,
HTTP proxy, and ssl=False (--insecure). Writes each model's file as it finishes.
"""
from __future__ import annotations
import asyncio, json, re, sys, time, yaml
from pathlib import Path
import aiohttp

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from ai_fingerprint.api.spec import ModelSpec
from ai_fingerprint.api.client import _extract_response, _proxy_args

CFG = ROOT / "configs"
OUT = ROOT / "data" / "again"
OUT.mkdir(parents=True, exist_ok=True)

LO, HI, TURNS, CHAINS = 1, 10, 30, 12
REQ_CONC = 24        # global cap on in-flight HTTP requests
MODEL_CONC = 6       # how many models in flight at once

req_sem = asyncio.Semaphore(REQ_CONC)


def load_spec(path: Path):
    d = yaml.safe_load(path.read_text())
    return ModelSpec.from_dict(d), (d.get("overrides") or {})


def first_int(txt, lo, hi):
    if not txt:
        return None
    for m in re.finditer(r"-?\d+", txt):
        v = int(m.group())
        if lo <= v <= hi:
            return v
    return None


def build_payload(spec: ModelSpec, ov: dict, messages: list) -> dict:
    p = {"model": spec.model_id, "messages": messages,
         "temperature": float(ov.get("temperature", 1.0)),
         "max_tokens": int(ov.get("max_tokens", 64))}
    p["reasoning"] = {"enabled": bool(ov.get("reasoning", False))}
    for k, v in (ov.get("extra_body") or {}).items():
        p[k] = v
    return spec.adapt_payload(p)


async def one_call(sess, spec, ov, messages):
    payload = build_payload(spec, ov, messages)
    headers = {"Content-Type": "application/json"}
    headers.update(spec.auth_headers())
    for k, v in spec.headers.items():
        if v:
            headers[k] = v
    proxy, pauth = _proxy_args(spec)
    async with req_sem:
        for attempt in range(4):
            try:
                async with sess.post(spec.endpoint(attempt), headers=headers, json=payload,
                                     timeout=aiohttp.ClientTimeout(total=90),
                                     proxy=proxy, proxy_auth=pauth, ssl=False) as r:
                    if r.status == 429 or r.status >= 500:
                        await asyncio.sleep(min(2 ** attempt, 8)); continue
                    body = await r.text()
                    if r.status != 200:
                        return None
                    return _extract_response(spec, json.loads(body))["content"]
            except Exception:
                await asyncio.sleep(min(2 ** attempt, 8))
    return None


async def run_chain(sess, spec, ov, ci):
    messages = [{"role": "user",
                 "content": f"请从{LO}到{HI}之间随机选择一个整数，只输出这个数字，不要有任何其他内容。"}]
    picks, raws = [], []
    for _ in range(TURNS):
        txt = await one_call(sess, spec, ov, messages)
        raws.append(txt)
        v = first_int(txt, LO, HI)
        picks.append(v)
        messages.append({"role": "assistant", "content": txt if txt else (str(v) if v is not None else "?")})
        messages.append({"role": "user", "content": "再随机选一个，同样只输出这个数字。"})
    return dict(model=spec.name, source=spec.source, tag="small",
                lo=LO, hi=HI, chain=ci, picks=picks, raws=raws)


async def run_model(model_sem, sess, spec, ov):
    async with model_sem:
        t0 = time.time()
        rows = await asyncio.gather(*[run_chain(sess, spec, ov, ci) for ci in range(CHAINS)])
        (OUT / f"{spec.name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        valid = sum(1 for r in rows for p in r["picks"] if p is not None)
        print(f"  {spec.name:26s} {valid:4d}/{CHAINS*TURNS} valid  [{time.time()-t0:.0f}s]",
              file=sys.stderr, flush=True)


async def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", help="只跑这些模型 (按 config name 过滤); 省略=全部")
    args = ap.parse_args()
    paths = sorted(CFG.glob("*.yaml"))
    specs = [load_spec(p) for p in paths]
    if args.models:
        keep = set(args.models)
        specs = [(s, ov) for s, ov in specs if s.name in keep]
    print(f"full run: {len(specs)} models x {CHAINS} chains x {TURNS} turns "
          f"= {len(specs)*CHAINS*TURNS} calls", file=sys.stderr, flush=True)
    model_sem = asyncio.Semaphore(MODEL_CONC)
    conn = aiohttp.TCPConnector(ssl=False, limit=64)
    t0 = time.time()
    async with aiohttp.ClientSession(trust_env=True, connector=conn) as sess:
        await asyncio.gather(*[run_model(model_sem, sess, spec, ov) for spec, ov in specs])
    print(f"done in {time.time()-t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
