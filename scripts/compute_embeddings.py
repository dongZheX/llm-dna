"""为 reasoning_style / swe_reasoning_style / story_style 计算并保存文本 embedding。

Endpoint: 通过环境变量 EMBEDDING_API_URL 或 --emb-url 指定 OpenAI 兼容的
/v1/embeddings 接口 (默认 http://localhost:30000/v1/embeddings, 模型 Qwen3-Embedding-8B)。
支持极高并发, 用 aiohttp + 大 batch + 多并发。

每个任务嵌入的文本字段:
  reasoning_style / swe_reasoning_style -> record["reasoning"] (逐字思考轨迹)
  story_style                           -> record["raw"]       (故事正文)

只嵌入有效记录 (error is None 且文本非空)。输出按 (task, model) 存一个 npz:
  data/<task>/_emb/<model>.npz  内含:
    keys   : object array, 每条的稳定 key (job_key 优先, 否则 id/idx)
    emb    : float32 [N, 4096]
    model  : 文本来源模型名
    field  : 'reasoning' | 'raw'
可 resume: 已存在且 key 集合覆盖当前记录则跳过。
"""
from __future__ import annotations
import argparse, asyncio, json, os, sys
from pathlib import Path
import numpy as np
import aiohttp

ROOT = Path(__file__).resolve().parent.parent
EMB_URL = os.environ.get("EMBEDDING_API_URL", "http://localhost:30000/v1/embeddings")
EMB_API_KEY = os.environ.get("EMBEDDING_API_KEY", "")
EMB_MODEL = os.environ.get("EMBEDDING_MODEL", "Qwen3-Embedding-8B")
FIELD = {"reasoning_style": "reasoning", "swe_reasoning_style": "reasoning",
         "story_style": "raw"}
MAX_CHARS = 8000        # 截断超长思考, 控制单条 token
BATCH = 16              # 每请求条数
CONCURRENCY = 32        # 并发请求数


def rec_key(r: dict, idx: int) -> str:
    return (r.get("job_key") or r.get("id") or
            (f"{r.get('pid')}#{r.get('sample')}" if r.get("pid") is not None else f"idx:{idx}"))


def iter_texts(task: str, path: Path):
    field = FIELD[task]
    for idx, line in enumerate(open(path, encoding="utf-8")):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error") is not None:
            continue
        txt = (r.get(field) or "").strip()
        if not txt:
            continue
        yield rec_key(r, idx), txt[:MAX_CHARS]


async def embed_batch(sess, sem, texts, emb_url: str, emb_model: str):
    body = {"input": texts, "model": emb_model}
    headers = {"Content-Type": "application/json"}
    if EMB_API_KEY:
        headers["Authorization"] = f"Bearer {EMB_API_KEY}"
    async with sem:
        for attempt in range(5):
            try:
                async with sess.post(emb_url, json=body, headers=headers,
                                     timeout=aiohttp.ClientTimeout(total=120)) as r:
                    if r.status != 200:
                        await asyncio.sleep(min(2 ** attempt, 10)); continue
                    d = await r.json()
                    return [e["embedding"] for e in d["data"]]
            except Exception:
                await asyncio.sleep(min(2 ** attempt, 10))
    return None


async def embed_model(sess, sem, task: str, model: str, store_dir: Path,
                      emb_url: str, emb_model: str):
    path = ROOT / "data" / task / f"{model}.jsonl"
    if not path.exists():
        return f"{model}: no file"
    pairs = list(iter_texts(task, path))
    if not pairs:
        return f"{model}: no texts"
    out = store_dir / f"{model}.npz"
    want = [k for k, _ in pairs]
    if out.exists():
        try:
            old = np.load(out, allow_pickle=True)
            if set(old["keys"].tolist()) >= set(want):
                return f"{model}: cached ({len(old['keys'])})"
        except Exception:
            pass
    batches = [pairs[i:i + BATCH] for i in range(0, len(pairs), BATCH)]
    results: list = [None] * len(batches)

    async def do(bi, batch):
        results[bi] = await embed_batch(sess, sem, [t for _, t in batch], emb_url, emb_model)

    await asyncio.gather(*(do(bi, b) for bi, b in enumerate(batches)))
    keys, embs = [], []
    for b, res in zip(batches, results):
        if res is None:
            continue
        for (k, _), e in zip(b, res):
            keys.append(k); embs.append(e)
    if not embs:
        return f"{model}: all batches failed"
    store_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keys=np.array(keys, dtype=object),
                        emb=np.array(embs, dtype=np.float32),
                        model=model, field=FIELD[task])
    return f"{model}: {len(embs)}/{len(pairs)} embedded -> {out.name}"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+",
                    default=["reasoning_style", "swe_reasoning_style", "story_style"])
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--emb-url", default=EMB_URL)
    ap.add_argument("--emb-model", default=EMB_MODEL)
    args = ap.parse_args()
    conn = aiohttp.TCPConnector(limit=args.concurrency * 2)
    sem = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession(connector=conn, trust_env=False) as sess:
        for task in args.tasks:
            tdir = ROOT / "data" / task
            if not tdir.exists():
                print(f"== {task}: 无数据目录, 跳过", flush=True); continue
            store_dir = tdir / "_emb"
            models = sorted(p.stem for p in tdir.glob("*.jsonl")
                            if not p.stem.startswith("_"))
            print(f"== {task}: {len(models)} 模型 -> {store_dir}", flush=True)
            for m in models:
                msg = await embed_model(sess, sem, task, m, store_dir,
                                        args.emb_url, args.emb_model)
                print(f"   {msg}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
