"""Metric discriminative-power evaluation.

Every fingerprint's similarity block carries three matrices (cosine / js /
attractor). Before a task declares its display metric (Task.fingerprint), all
three should be scored on the SAME question: how well does this metric recover
model *families*?

family-AUC = P(sim(same-vendor pair) > sim(cross-vendor pair)), using the
vendor prefix of each label ("anthropic_claude-opus-4.8" → "anthropic") as
ground truth. It's the probability a randomly picked same-family pair looks more
similar than a randomly picked cross-family pair — 0.5 = no signal, 1.0 = perfect
separation. Ties count as half (standard AUC / Mann-Whitney convention).

For JS (lower = more similar) we negate so "higher = more similar" holds for all
three metrics and the AUC is directly comparable.
"""
from __future__ import annotations

import numpy as np

# Vendor inferred from the model-name prefix (labels are bare names like
# "claude-opus-4-8", "gpt-5", "qwen3-7-plus" — no vendor_ prefix). Longest
# prefixes first so "gpt-oss" doesn't get swallowed by "gpt".
_VENDOR_PREFIXES = [
    ("claude", "anthropic"),
    ("gpt-oss", "meta_oss"),
    ("gpt", "openai"),
    ("grok", "xai"),
    ("gemini", "google"),
    ("glm", "zhipu"),
    ("deepseek", "deepseek"),
    ("kimi", "moonshot"),
    ("doubao", "bytedance"),
    ("seed", "bytedance"),
    ("minimax", "minimax"),
    ("qwen", "qwen"),
]


def _vendor(label: str) -> str:
    # old format kept an explicit "vendor_model" prefix; honor it if present
    if "_" in label:
        return label.split("_", 1)[0]
    low = label.lower()
    for pref, vendor in _VENDOR_PREFIXES:
        if low.startswith(pref):
            return vendor
    return low.split("-", 1)[0]


def _auc(same: list[float], cross: list[float]) -> float:
    """Mann-Whitney AUC: P(same > cross) + 0.5*P(same == cross)."""
    if not same or not cross:
        return float("nan")
    s = np.asarray(same)[:, None]
    c = np.asarray(cross)[None, :]
    return float(((s > c).sum() + 0.5 * (s == c).sum()) / (len(same) * len(cross)))


def family_auc(similarity: dict) -> dict[str, float]:
    """Score each available metric in a summary's `similarity` block by family-AUC.

    Returns {metric_name: auc}. Vendors with only one model contribute no
    same-family pairs but still form cross-family pairs, so they're kept.
    """
    labels = similarity["labels"]
    vendors = [_vendor(l) for l in labels]
    n = len(labels)
    # metric_name -> (matrix, higher_is_more_similar)
    metrics = {
        "cosine": (np.array(similarity["cosine"]), True),
        "js": (np.array(similarity["js"]), False),
        "attractor": (np.array(similarity["attractor"]), True),
    }
    out: dict[str, float] = {}
    for name, (mat, higher_sim) in metrics.items():
        same: list[float] = []
        cross: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                v = mat[i, j]
                v = v if higher_sim else -v
                (same if vendors[i] == vendors[j] else cross).append(v)
        out[name] = _auc(same, cross)
    return out


def format_family_auc_table(similarity: dict, chosen: str | None = None) -> str:
    """Pretty one-block table of family-AUC per metric, marking the chosen one."""
    aucs = family_auc(similarity)
    order = sorted(aucs, key=lambda k: (-(aucs[k] if aucs[k] == aucs[k] else -1)))
    best = order[0] if order else None
    lines = ["  metric      family-AUC"]
    disp = {"cosine": "cosine", "js": "1−JS", "attractor": "attractor"}
    for m in ("cosine", "js", "attractor"):
        v = aucs[m]
        vs = f"{v:.3f}" if v == v else "  n/a"
        tags = []
        if m == best:
            tags.append("best")
        if chosen and m == chosen:
            tags.append("← chosen")
        tag = ("   " + " ".join(tags)) if tags else ""
        lines.append(f"  {disp[m]:<11} {vs}{tag}")
    return "\n".join(lines)
