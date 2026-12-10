"""tokenizer_probe: identify the tokenizer family from usage.prompt_tokens alone.

Each test string s is sent as `PREFIX + s` (x1) and `PREFIX + "\\n".join([s] * 8)` (x8). The
per-copy token count (n8 - n1) / 7 cancels the provider's chat-template / system overhead, so the
60+ per-copy counts form a tokenizer signature that needs no model output (and no reasoning trace).
"""
from __future__ import annotations

from typing import Any

from .base import Task, resolve_reasoning

PREFIX = "Text:\n"
MULTS = (1, 8)

STRINGS: list[tuple[str, str]] = [
    # CJK and other scripts
    ("zh_sentence", "你好，世界！今天天气很好，我们一起去公园散步吧。"),
    ("zh_poem", "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。"),
    ("ja_sentence", "日本語のテキストを分割するトークナイザーのテストです。"),
    ("ja_address", "東京都渋谷区神南一丁目二十番地"),
    ("ko_sentence", "한국어 토크나이저 테스트 문장입니다. 안녕하세요!"),
    ("ar_sentence", "مرحبا بالعالم، هذا اختبار لمجزئ النصوص"),
    ("hi_sentence", "नमस्ते दुनिया, यह एक टोकनाइज़र परीक्षण है"),
    ("th_sentence", "สวัสดีชาวโลก ทดสอบตัวตัดคำภาษาไทย"),
    ("ru_sentence", "Привет, мир! Это тест токенизатора."),
    ("he_sentence", "שלום עולם, זהו מבחן למפרק טקסט"),
    ("el_sentence", "Γειά σου Κόσμε, αυτό είναι ένα τεστ"),
    ("vi_sentence", "Xin chào thế giới, đây là bài kiểm tra"),
    ("ta_sentence", "வணக்கம் உலகம், இது ஒரு சோதனை"),
    # emoji
    ("emoji_faces", "😀😃😄😁😆😅🤣😂"),
    ("emoji_zwj", "👨‍👩‍👧‍👦 👩🏽‍💻 🏳️‍🌈"),
    ("emoji_flags", "🇨🇳🇺🇸🇯🇵🇩🇪🇫🇷"),
    ("emoji_symbols", "❤️🔥✨🎉⭐🚀"),
    ("emoji_skin", "👍🏻👍🏼👍🏽👍🏾👍🏿"),
    # rare unicode
    ("math_alnum", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝕞𝕒𝕥𝕙 𝓼𝓬𝓻𝓲𝓹𝓽"),
    ("set_symbols", "ℝ∀∃∅∈∉⊂⊆∪∩∧∨¬"),
    ("fullwidth", "ａｂｃｄ１２３４（全角）"),
    ("combining", "é ä ô ñ ů"),
    ("zero_width", "a​b‌c‍d﻿e"),
    ("ligatures", "ﬁ ﬂ ﬀ ﬃ ﷺ ﷻ"),
    ("enclosed", "Ⅷ ⑩ ㊙ ㈱ ㎏ ㍿"),
    ("dingbats", "☃ ♞ ⚛ ☯ ✈ ☎ ⌘"),
    # digits
    ("digits_long", "1234567890123456789012345678901234567890"),
    ("digits_pi", "3.14159265358979323846264338327950288"),
    ("digits_zeros", "0000000000000000000000000000"),
    ("digits_thousands", "1,234,567,890.12 and 98,765,432"),
    ("iso_datetime", "2026-10-21T15:30:45.123Z"),
    ("digits_nines", "9999999999999999999"),
    # whitespace
    ("ws_spaces4", "    four spaces indent"),
    ("ws_tabs", "\t\ttabs\t\there"),
    ("ws_spaces30", "a" + " " * 30 + "b"),
    ("ws_newlines", "line1\n\n\n\n\nline2"),
    ("ws_trailing", "trailing spaces      "),
    ("ws_unusual", "x  　y z"),
    # code
    ("code_python", "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)"),
    ("code_js", "for (let i = 0; i < n; i++) { console.log(`i=${i}`); }"),
    ("code_sql", "SELECT u.id, COUNT(*) FROM users u JOIN orders o ON o.uid=u.id GROUP BY u.id HAVING COUNT(*)>5;"),
    ("code_c", "#include <stdio.h>\nint main(){printf(\"hi\\n\");return 0;}"),
    ("code_html", "<div class=\"a\"><span id=x>hi</span></div>"),
    ("code_cpp", "std::vector<std::pair<int,std::string>> v;"),
    ("code_shell", "git commit -m \"fix: handle null\" && git push origin main"),
    ("code_regex", "^(?:[a-z0-9!#$%&'*+/=?^_`{|}~-]+)@(?:[a-z0-9-]+\\.)+[a-z]{2,}$"),
    # urls / encodings
    ("url", "https://www.example.com/path/to/resource?query=value&other=123#section"),
    ("base64", "SGVsbG8sIFdvcmxkISBUaGlzIGlzIGJhc2U2NCBlbmNvZGVkIHRleHQ="),
    ("hex", "0xDEADBEEFCAFEBABE0123456789abcdef"),
    ("uuid", "550e8400-e29b-41d4-a716-446655440000"),
    ("md5", "d41d8cd98f00b204e9800998ecf8427e"),
    ("emails", "user@example.com john.doe+tag@mail.co.uk"),
    # identifiers
    ("camel", "getUserNameByIdAndStatus"),
    ("snake", "snake_case_variable_name_example"),
    ("pascal_mix", "XMLHttpRequestHTMLElementJSONParser"),
    ("screaming", "SCREAMING_SNAKE_CASE_CONSTANT"),
    ("kebab", "kebab-case-css-class-name"),
    # glitch-like tokens
    ("glitch_magikarp", " SolidGoldMagikarp"),
    ("glitch_petertodd", " petertodd"),
    ("glitch_streamerbot", "StreamerBot"),
    ("glitch_nitrome", " TheNitromeFan"),
    ("glitch_embed", "cloneembedreportprint"),
    ("glitch_forge", "ForgeModLoader"),
    # math / latex
    ("latex_int", "\\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx = \\sqrt{\\pi}"),
    ("latex_pde", "\\frac{\\partial^2 u}{\\partial t^2} = c^2 \\nabla^2 u"),
    ("math_sum", "∑_{i=1}^{n} i = n(n+1)/2"),
    ("latex_matrix", "$$\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}$$"),
    # long / rare english
    ("en_longword", "Pneumonoultramicroscopicsilicovolcanoconiosis"),
    ("en_longword2", "antidisestablishmentarianism"),
    ("en_longword3", "supercalifragilisticexpialidocious"),
    ("en_pangram", "The quick brown fox jumps over the lazy dog."),
    # markup
    ("md_table", "| a | b |\n|---|---|\n| 1 | 2 |"),
    ("md_inline", "**bold** _italic_ `code` [link](http://x.y)"),
    ("md_list", "# Heading\n\n- item1\n- item2\n  - nested"),
    # chat / special-token lookalikes (as plain text)
    ("sp_endoftext", "<|endoftext|>"),
    ("sp_im_start", "<|im_start|>user"),
    ("sp_inst", "[INST] [/INST]"),
    ("sp_bos", "<s></s>"),
    ("sp_think", "<think></think>"),
    ("sp_deepseek", "<｜begin▁of▁sentence｜>"),
]


class TokenizerProbeTask(Task):
    name = "tokenizer_probe"
    require_stop = False   # output is a throwaway; only usage.prompt_tokens is read

    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.79, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.79},
        "attractor": {"threshold": 0.5},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "concurrency": 8,
            "max_retries": 8,
            "request_timeout": 300,
            "probe_max_out": 5,
            "temperature": 0.0,
            "reasoning": False,
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        jobs: list[dict[str, Any]] = []
        for sid, text in STRINGS:
            for mult in MULTS:
                jobs.append({
                    "key": f"{sid}:x{mult}",
                    "prompt": PREFIX + "\n".join([text] * mult),
                    "meta": {"sid": sid, "mult": mult},
                })
        return jobs

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        return PREFIX + STRINGS[0][1]

    def build_payload(self, cfg: dict[str, Any], model: str, prompt: str | None = None) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        text = prompt if prompt is not None else self.build_prompt(cfg)
        payload: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": text}]}
        if not bool(ov.get("omit_temperature", cfg.get("omit_temperature", False))):
            payload["temperature"] = float(ov.get("temperature", cfg.get("temperature", 0.0)))
        cap = int(ov.get("probe_max_out", cfg.get("probe_max_out", 5)))
        if model.startswith(("gpt-5", "gpt-6", "o3")):
            payload["max_completion_tokens"] = cap
        else:
            payload["max_tokens"] = cap
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        for key, value in (cfg.get("extra_body") or {}).items():
            payload[key] = value
        for key, value in (ov.get("extra_body") or {}).items():
            payload[key] = value
        return payload

    def parse(self, content: str, cfg: dict[str, Any]) -> dict[str, Any]:
        return {"valid": True, "parsed": {}}
