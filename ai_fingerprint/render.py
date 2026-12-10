"""Deterministic headless rendering of model-generated SVG / HTML to PNG (playwright + chromium).

kind='svg'  : SVG fitted into a white 512x512 canvas.
kind='html' : single-file page, 1280x800 viewport, network blocked, Math.random seeded, screenshot after a fixed delay.

    from ai_fingerprint.render import render_many
    results = render_many([(key, source), ...], kind='svg', out_dir=Path(...))   # {key: 'ok' | error string}
Existing PNGs are reused (idempotent), so reruns only render what is missing.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

SEED_JS = """
(() => {
  let s = 123456789;
  Math.random = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const t0 = 1700000000000; let n = 0;
  Date.now = () => t0 + (n += 16);
})();
"""

SVG_WRAP = ("<!doctype html><html><head><meta charset='utf-8'><style>html,body{margin:0;padding:0;background:#fff}"
            "#c{width:512px;height:512px;display:flex;align-items:center;justify-content:center;overflow:hidden}"
            "#c>svg{width:512px;height:512px;max-width:512px;max-height:512px}</style></head>"
            "<body><div id='c'>%s</div></body></html>")

ARGS = ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--force-color-profile=srgb", "--hide-scrollbars"]


async def _render_one(browser, sem, key, source, kind, path, wait_ms, timeout_ms):
    async with sem:
        if path.exists() and path.stat().st_size > 0:
            return key, "ok"
        size = {"width": 512, "height": 512} if kind == "svg" else {"width": 1280, "height": 800}
        ctx = await browser.new_context(viewport=size, device_scale_factor=1, java_script_enabled=(kind == "html"))
        try:
            page = await ctx.new_page()
            if kind == "html":
                await page.add_init_script(SEED_JS)
                main = "http://render.local/index.html"

                async def handle(route):  # serve the page itself, block every other network fetch
                    if route.request.url == main:
                        await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=source)
                    elif route.request.url.startswith(("http://", "https://")):
                        await route.abort()
                    else:
                        await route.continue_()
                await page.route("**/*", handle)
                await page.goto(main, wait_until="load", timeout=timeout_ms)
                await page.wait_for_timeout(wait_ms)
            else:
                await page.set_content(SVG_WRAP % source, wait_until="load", timeout=timeout_ms)
            path.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(path), timeout=timeout_ms)
            return key, "ok"
        except Exception as e:  # noqa: BLE001
            return key, f"{type(e).__name__}: {str(e)[:100]}"
        finally:
            await ctx.close()


async def _render_many(items, kind, out_dir, workers, wait_ms, timeout_ms):
    from playwright.async_api import async_playwright
    out_dir = Path(out_dir)
    sem = asyncio.Semaphore(workers)
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=ARGS)
        try:
            tasks = [_render_one(browser, sem, k, s, kind, out_dir / f"{k}.png", wait_ms, timeout_ms) for k, s in items]
            res = await asyncio.gather(*tasks)
        finally:
            await browser.close()
    return dict(res)


def render_many(items, kind="svg", out_dir="render_out", workers=8, wait_ms=1000, timeout_ms=15000):
    return asyncio.run(_render_many(list(items), kind, out_dir, workers, wait_ms, timeout_ms))
