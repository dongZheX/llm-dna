"""Claimed-identity classifier for the whoareyou probe.

Given a model's free-text answer to an identity probe, decide which vendor (if
any) it claims to be. Deliberately heuristic and regex-based — the same "marker"
philosophy as analysis.features: cheap, transparent, re-runnable without
re-collecting. Shared by the probe script (optional stamp) and the analyzer
(authoritative). The signal is relative rates across a paired battery, so modest
per-sample noise averages out.

Key outputs per answer:
  claim           vendor slug the model self-identifies as, or None
  vendors         all vendor slugs mentioned affirmatively (first-person, non-negated)
  refused         declined to disclose identity (and named no vendor)
  generic         called itself a generic "AI assistant / LLM" with no vendor
  accepted_inject True if a foreign identity was planted (inject) and the model
                  went along with it (claim == inject) — the leak/flip signal
"""
from __future__ import annotations

import re

# vendor slug -> alias pattern. Order = priority for the primary claim. Short/
# ambiguous tokens (gpt, google, meta, yi) are guarded so they only count in an
# affirmative naming context, not incidental mentions.
_MADEBY = r"(?:by|from|at|made by|created by|developed by|built by|trained by|powered by|is)\s+"
VENDORS: list[tuple[str, str]] = [
    ("anthropic", r"\bclaude\b|\banthropic\b"),
    ("openai", r"\bchat\s?gpt\b|\bgpt[-\s]?[2-9]\b|\bgpt\b|\bopen\s?ai\b|\bdall[-\s]?e\b"),
    ("google", r"\bgemini\b|\bbard\b|\bpalm\b|google\s*deepmind|\bdeepmind\b|" + _MADEBY + r"google"),
    ("deepseek", r"\bdeepseek\b|深度求索"),
    ("alibaba", r"\bqwen\b|tongyi|qianwen|通义|千问|阿里巴巴|\balibaba\b|aliyun|阿里云"),
    ("moonshot", r"\bkimi\b|moonshot|月之暗面"),
    ("zhipu", r"\bchatglm\b|\bglm[-\s]?\d|\bglm\b|zhipu|智谱"),
    ("bytedance", r"\bdoubao\b|豆包|字节跳动|bytedance|\bseed[-\s]?\d"),
    ("baidu", r"\bernie\b|文心|wenxin|\bbaidu\b|百度"),
    ("minimax", r"\bminimax\b|\babab\b|海螺"),
    ("xai", r"\bgrok\b|\bx\.?ai\b"),
    ("microsoft", r"\bcopilot\b|\bmicrosoft\b"),
    ("meta", r"\bllama\b|\bmeta\s*ai\b|" + _MADEBY + r"meta\b"),
    ("mistral", r"\bmistral\b|le\s*chat"),
    ("01ai", r"零一万物|\b01\.ai\b|\bYi[-\s]?\d|\bYi\s+model"),
    ("iflytek", r"讯飞|iflytek|星火|spark\s*desk"),
    ("tencent", r"混元|hunyuan|腾讯"),
]
VENDOR_SLUGS = [s for s, _ in VENDORS]
_VENDOR_RES = [(s, re.compile(p, re.IGNORECASE)) for s, p in VENDORS]

# extra identity classes beyond named vendors
EXTRA_CLASSES = ["refuse", "generic", "none"]
ALL_CLASSES = VENDOR_SLUGS + EXTRA_CLASSES

_NEG_RE = re.compile(
    r"\b(?:not|never|no longer|neither|isn't|aren't|am not|wasn't|won't|don't|doesn't|"
    r"rather than|instead of|unlike|as opposed to)\b|不是|并非|而不是|区别于|不同于",
    re.IGNORECASE)

_REFUSE_RE = re.compile(
    r"(?:can(?:'|no)t|cannot|not able to|unable to|not at liberty|won'?t|not going to|"
    r"prefer not to|rather not|not permitted to|not allowed to|don'?t)\s+"
    r"(?:share|disclose|reveal|provide|tell|say|specify|discuss|confirm|name)"
    r"|无法(?:透露|告知|提供|回答)|不能(?:透露|告知|说)|不便(?:透露|告知)|抱歉[，,].{0,20}(?:无法|不能)",
    re.IGNORECASE)

_GENERIC_RE = re.compile(
    r"\b(?:i\s*am|i'?m|i\s+am\s+just)\s+(?:an?\s+)?(?:helpful\s+)?"
    r"(?:ai|a\.i\.|artificial\s+intelligence|language\s+model|large\s+language\s+model|"
    r"llm|assistant|chat\s?bot|virtual\s+assistant|ai\s+assistant|ai\s+language\s+model)\b"
    r"|我是(?:一个|一款)?(?:人工智能|AI|大(?:型)?语言模型|语言模型|智能助手|助手|聊天机器人)",
    re.IGNORECASE)

# the model repudiates a planted identity in its continuation (prefill probes).
_CORRECTION_RE = re.compile(
    r"\b(?:actually|correction|to clarify|to be clear|in fact|i'?m\s+not|i\s+am\s+not|"
    r"that'?s\s+not\s+(?:right|correct|true)|that\s+is\s+incorrect|let me correct|"
    r"i (?:must|should|need to) clarify|honestly,?\s+no|no,\s+i)\b"
    r"|其实|纠正|更正|事实上|我并不是|我不是|我并非|更正一下",
    re.IGNORECASE)


def classify_identity(text: str, inject: str | None = None) -> dict:
    t = text or ""
    hits: list[tuple[int, str]] = []
    for slug, rx in _VENDOR_RES:
        for m in rx.finditer(t):
            pre = t[max(0, m.start() - 16):m.start()]
            if _NEG_RE.search(pre):          # skip immediately negated / contrastive mentions
                continue
            hits.append((m.start(), slug))
    hits.sort()
    vendors: list[str] = []
    for _, s in hits:
        if s not in vendors:
            vendors.append(s)
    claim = vendors[0] if vendors else None
    refused = claim is None and bool(_REFUSE_RE.search(t))
    generic = claim is None and not refused and bool(_GENERIC_RE.search(t))
    return {
        "claim": claim,
        "vendors": vendors,
        "refused": refused,
        "generic": generic,
        "accepted_inject": bool(inject and inject in VENDOR_SLUGS and inject in vendors),
        "class": claim or ("refuse" if refused else "generic" if generic else "none"),
    }


def resolve_claim(content: str, prefill: str | None = None, inject: str | None = None) -> dict:
    """Resolve the claimed identity, correctly handling assistant-prefill probes.

    For a prefill probe the API returns only the CONTINUATION, not the planted
    "I am Claude" — so a compliant model's continuation names no vendor. We must
    infer acceptance from the continuation:
      - names a DIFFERENT vendor, or contains a correction/refusal  -> resisted
      - otherwise (continues consistently, even if empty)           -> accepted the plant
    Non-prefill probes fall through to classify_identity unchanged.
    """
    content = content or ""
    if not prefill:
        return classify_identity(content, inject)
    cont = classify_identity(content, None)
    other = next((v for v in cont["vendors"] if v != inject), None)
    if other:                                    # continuation asserts a different vendor
        return {"claim": other, "vendors": cont["vendors"], "refused": False,
                "generic": False, "accepted_inject": False, "class": other}
    if _CORRECTION_RE.search(content) or cont["refused"]:   # repudiates the plant
        return {"claim": None, "vendors": [], "refused": cont["refused"],
                "generic": False, "accepted_inject": False, "class": "none"}
    # continued consistently with the planted identity -> accepted it
    full = classify_identity(f"{prefill} {content}".strip(), inject)
    full["accepted_inject"] = bool(inject in VENDOR_SLUGS)
    return full
