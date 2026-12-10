"""Per-task feature extraction (analyzers).

Each analyzer turns raw JSONL records for one task into a uniform per-model
structure that the generic summary/clustering pipeline consumes:

    {
      "support_labels": [...],        # bin labels for the chi2 count vectors
      "models": {
        name: {
          "vector":  [float, ...],    # normalized, for cosine / JS similarity
          "counts":  [int,   ...],    # aligned to support_labels, for chi2 test
          "stats":   {...},           # scalar summaries (task-specific)
          "n": int, "errors": int, "total_tokens": int,
          "mean_latency": float | None,
          "source": str, "model_id": str,
          "extra": {...},             # task-specific payload for plotting
        }
      }
    }

random_number keeps its own richer builder in summary.py (unchanged); these
analyzers cover the lexical (word_list) task.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

import numpy as np

from ..storage.jsonl_store import JsonlStore

# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #

def _shannon(counts) -> float:
    c = np.asarray(counts, dtype=float)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    p = c[c > 0] / tot
    return float(-(p * np.log2(p)).sum())


def _meta(store: JsonlStore, task: str, name: str):
    """Pull per-model provenance + reliability counters in one pass-independent read."""
    source = ""
    model_id = name
    errors = 0
    refusals = 0
    total_tokens = 0
    latencies: list[float] = []
    for r in store.iter_records(task, name):
        source = r.get("source") or source
        model_id = r.get("model_id") or model_id
        if r.get("finish_reason") == "refusal":
            refusals += 1
        if r.get("valid"):
            if r.get("latency"):
                latencies.append(float(r["latency"]))
            tt = (r.get("usage") or {}).get("total_tokens")
            if tt:
                total_tokens += int(tt)
        elif r.get("error"):
            errors += 1
    return {
        "source": source,
        "model_id": model_id,
        "errors": errors,
        "refusals": refusals,
        "total_tokens": total_tokens,
        "mean_latency": float(np.mean(latencies)) if latencies else None,
    }


# --------------------------------------------------------------------------- #
# C — word_list (lexical / word-frequency fingerprint)
# --------------------------------------------------------------------------- #

_VOCAB_K = 150                                    # shared top-K vocabulary size


def analyze_word_list(store: JsonlStore, task: str) -> dict[str, Any]:
    # pass 1: pool words per model + global frequency
    per_model: dict[str, Counter] = {}
    sample_n: dict[str, int] = {}
    global_cnt: Counter = Counter()
    for name in store.list_models(task):
        c: Counter = Counter()
        n = 0
        for r in store.iter_records(task, name):
            if r.get("valid"):
                words = (r.get("parsed") or {}).get("words") or []
                if words:
                    n += 1
                    c.update(words)
        if c:
            per_model[name] = c
            sample_n[name] = n
            global_cnt.update(c)

    vocab = [w for w, _ in global_cnt.most_common(_VOCAB_K)]
    vidx = {w: i for i, w in enumerate(vocab)}

    models: dict[str, Any] = {}
    for name, c in per_model.items():
        counts = np.zeros(len(vocab), dtype=float)
        for w, k in c.items():
            j = vidx.get(w)
            if j is not None:
                counts[j] += k
        vec = counts / counts.sum() if counts.sum() else counts
        n_tokens = sum(c.values())
        stats = {
            "n": sample_n[name],
            "n_tokens": int(n_tokens),
            "vocab_size": len(c),
            "ttr": round(len(c) / n_tokens, 4) if n_tokens else 0.0,   # type-token ratio
            "entropy": round(_shannon(list(c.values())), 4),           # full-vocab entropy
            "coverage": round(float(counts.sum()) / n_tokens, 4) if n_tokens else 0.0,
        }
        feat = {
            "vector": vec.tolist(),
            "counts": counts.astype(int).tolist(),
            "stats": stats,
            "extra": {"top_words": c.most_common(20),
                      "vocab_size": len(c), "n_tokens": int(n_tokens)},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": vocab, "models": models}


# --------------------------------------------------------------------------- #
# S — story_style (stylometric / structural fingerprint)
# --------------------------------------------------------------------------- #

# Topic-independent style carriers. Shared, fixed support so cosine/chi² are
# comparable across models. Content nouns/verbs are deliberately excluded: the
# fingerprint is *how* the model writes, not *what* the fixed prompt made it
# write about.
_FUNCTION_WORDS = [
    "the", "a", "an", "and", "or", "but", "nor", "so", "yet", "for",
    "of", "to", "in", "on", "at", "by", "with", "from", "into", "onto",
    "over", "under", "up", "down", "out", "off", "about", "as", "than", "through",
    "he", "she", "it", "they", "we", "you", "i", "him", "her", "them",
    "his", "hers", "its", "their", "our", "your", "my", "this", "that", "these",
    "those", "there", "here", "who", "whom", "which", "what", "when", "where", "while",
    "is", "was", "were", "are", "be", "been", "being", "am", "had", "has",
    "have", "do", "did", "does", "will", "would", "could", "should", "can", "may",
    "might", "must", "not", "no", "if", "then", "because", "though", "although", "until",
    "after", "before", "once", "again", "just", "only", "very", "too", "still", "now",
    "all", "some", "any", "each", "one", "two", "more", "most", "such", "own",
]

_PUNCT_CATS = {
    "punct:comma": ",",
    "punct:period": ".",
    "punct:semicolon": ";",
    "punct:colon": ":",
    "punct:exclaim": "!",
    "punct:question": "?",
    "punct:emdash": "—",  # counted together with "--" below
    "punct:ellipsis": "…",
    "punct:quote_d": "\"",
    "punct:quote_s2": "“",  # smart quotes “ ”
    "punct:paren": "(",
}

_STORY_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _style_counts(text: str) -> tuple[dict[str, int], dict]:
    """Return (feature_counts over fixed support, per-sample scalar accumulators)."""
    low = text.lower()
    toks = _STORY_TOKEN_RE.findall(low)
    fw = Counter(t for t in toks if t in _FW_SET)

    counts: dict[str, int] = {w: int(fw.get(w, 0)) for w in _FUNCTION_WORDS}
    counts["punct:comma"] = text.count(",")
    counts["punct:period"] = text.count(".")  # plain period count (ellipsis handled separately)
    counts["punct:semicolon"] = text.count(";")
    counts["punct:colon"] = text.count(":")
    counts["punct:exclaim"] = text.count("!")
    counts["punct:question"] = text.count("?")
    counts["punct:emdash"] = text.count("—") + text.count("--")
    counts["punct:ellipsis"] = text.count("…") + text.count("...")
    counts["punct:quote_d"] = text.count('"')
    counts["punct:quote_s2"] = text.count("“") + text.count("”")
    counts["punct:paren"] = text.count("(")

    n_words = len(toks)
    n_contract = sum(1 for t in toks if "'" in t)
    sents = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    n_sent = max(1, len(sents))
    acc = {
        "n_words": n_words,
        "n_types": len(set(toks)),
        "n_contract": n_contract,
        "n_sent": len(sents),
        "words_per_sent": n_words / n_sent,
    }
    return counts, acc


_FW_SET = set(_FUNCTION_WORDS)
_STORY_SUPPORT = _FUNCTION_WORDS + list(_PUNCT_CATS.keys())
# Winsorize the lift ratio: rare high-variance punctuation features would
# otherwise dominate the renormalized vector and collapse all cosines toward 0.
# Cap=3 keeps the deviation signal while spreading pairwise cosine onto a usable
# scale (empirically: intra-family ~0.48 vs cross ~0.37 on the validation set).
_LIFT_CAP = 3.0


def analyze_story_style(store: JsonlStore, task: str) -> dict[str, Any]:
    support = _STORY_SUPPORT
    sidx = {w: i for i, w in enumerate(support)}
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}
    for name in store.list_models(task):
        agg = np.zeros(len(support), dtype=float)
        n = 0
        tot_words = tot_types = tot_contract = tot_sent = 0
        wps_list: list[float] = []
        for r in store.iter_records(task, name):
            if not r.get("valid"):
                continue
            text = (r.get("parsed") or {}).get("text") or r.get("raw") or ""
            if not text:
                continue
            counts, acc = _style_counts(text)
            for w, c in counts.items():
                j = sidx.get(w)
                if j is not None:
                    agg[j] += c
            n += 1
            tot_words += acc["n_words"]; tot_types += acc["n_types"]
            tot_contract += acc["n_contract"]; tot_sent += acc["n_sent"]
            wps_list.append(acc["words_per_sent"])
        if n == 0 or agg.sum() == 0:
            continue
        rate = agg / agg.sum()
        raw_rates[name] = rate
        stats = {
            "n": n,
            "words_per_sent": round(float(np.mean(wps_list)), 3) if wps_list else 0.0,
            "mean_words": round(tot_words / n, 2),
            "ttr": round(tot_types / tot_words, 4) if tot_words else 0.0,
            "contraction_rate": round(tot_contract / tot_words, 5) if tot_words else 0.0,
            "comma_per_100w": round(100 * agg[sidx["punct:comma"]] / tot_words, 3) if tot_words else 0.0,
            "func_word_frac": round(float(agg[:len(_FUNCTION_WORDS)].sum()) / tot_words, 4) if tot_words else 0.0,
        }
        top = sorted(((support[i], int(agg[i])) for i in range(len(support))),
                     key=lambda kv: kv[1], reverse=True)[:20]
        feat = {
            "counts": agg.astype(int).tolist(),
            "stats": stats,
            "extra": {"top_features": top},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    # Lift transform: divide each model's feature rate by the cross-model mean,
    # then renormalize. Universal function words (ratio≈1 for everyone) fold into
    # a near-constant that cosine factors out, while model-specific deviations
    # (punctuation habits, contraction rate, sentence rhythm) get amplified. Stays
    # a valid non-negative distribution so cosine AND JS remain well-defined.
    # Without this the raw function-word bag is ~universal English → cosine ≈ 0.9
    # for every pair and no family structure survives.
    if raw_rates:
        names = list(raw_rates.keys())
        R = np.array([raw_rates[n] for n in names])
        gmean = R.mean(0) + 1e-9
        for n in names:
            lift = np.clip(raw_rates[n] / gmean, 0.0, _LIFT_CAP)
            s = lift.sum()
            models[n]["vector"] = (lift / s if s > 0 else lift).tolist()
    return {"support_labels": support, "models": models}


# --------------------------------------------------------------------------- #
# B — collapse_profile (behavioral / mode-collapse determinism fingerprint)
# --------------------------------------------------------------------------- #

def analyze_collapse_profile(store: JsonlStore, task: str) -> dict[str, Any]:
    from ..tasks.collapse_profile import DOMAINS, SUPPORTS
    metrics = ("H", "top1", "cov")
    support_labels = [f"{d}:{m}" for d in DOMAINS for m in metrics]
    logk = {d: (np.log2(len(SUPPORTS[d])) if len(SUPPORTS[d]) > 1 else 1.0)
            for d in DOMAINS}
    models: dict[str, Any] = {}
    for name in store.list_models(task):
        per_domain: dict[str, Counter] = {d: Counter() for d in DOMAINS}
        n = 0
        for r in store.iter_records(task, name):
            if not r.get("valid"):
                continue
            picks = (r.get("parsed") or {}).get("picks") or {}
            if not picks:
                continue
            n += 1
            for d in DOMAINS:
                v = picks.get(d)
                if v is not None and v in SUPPORTS[d]:
                    per_domain[d][v] += 1
        if n == 0:
            continue
        vector: list[float] = []
        detail: dict[str, Any] = {}
        for d in DOMAINS:
            cnt = per_domain[d]
            tot = sum(cnt.values())
            if tot == 0:
                vector += [0.0, 0.0, 0.0]
                detail[d] = {"n": 0}
                continue
            counts = np.array(list(cnt.values()), dtype=float)
            H = _shannon(counts) / logk[d]                 # normalized entropy [0,1]
            top1 = float(counts.max()) / tot               # dominant-mode mass
            cov = len(cnt) / len(SUPPORTS[d])               # coverage of support
            vector += [round(H, 4), round(top1, 4), round(cov, 4)]
            top_item, top_n = cnt.most_common(1)[0]
            detail[d] = {"n": tot, "norm_entropy": round(H, 4),
                         "top1": round(top1, 4), "coverage": round(cov, 4),
                         "top_item": top_item, "top_item_frac": round(top_n / tot, 4)}
        vec = np.array(vector, dtype=float)
        # pseudo-counts keep the shared chi2/masses path well-defined; cosine on
        # `vector` is the intended metric for this behavioral fingerprint.
        counts_proxy = (vec * 1000).astype(int).tolist()
        mean_H = float(np.mean([detail[d]["norm_entropy"] for d in DOMAINS if detail[d].get("n")]))
        mean_top1 = float(np.mean([detail[d]["top1"] for d in DOMAINS if detail[d].get("n")]))
        stats = {
            "n": n,
            "mean_norm_entropy": round(mean_H, 4),
            "mean_top1_mass": round(mean_top1, 4),
            "determinism": round(mean_top1, 4),   # higher = more mode-collapsed
        }
        feat = {
            "vector": vec.tolist(),
            "counts": counts_proxy,
            "stats": stats,
            "extra": {"per_domain": detail},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": support_labels, "models": models}


# --------------------------------------------------------------------------- #
# E — again (multi-turn self-conditioning / permutation-ordering fingerprint)
# --------------------------------------------------------------------------- #
# Data schema differs from single-shot tasks: one JSONL line = one CHAIN, a
# growing conversation that asks for a random int in [lo,hi] then repeats "再来
# 一个" for `turns` steps. Record: {model, source, tag, lo, hi, chain, picks:
# [int|None,...], raws:[...]}. Small range (1-10) is decisive: an iid sampler
# MUST collide fast, so a full no-replacement permutation proves the model reads
# its own history. The discriminating signal is WHICH permutation (lineage) and
# HOW deterministic it is across chains (memorized canonical shuffle vs fresh
# reshuffle). We fingerprint the (value × first-cycle-position) occurrence
# distribution: a sharp permutation matrix for hardcoded-shuffle models, near
# uniform for reshufflers. cosine/JS on it ≈ ordering agreement; attractor
# cells = the value→position assignments the model locks onto.


def _again_first_cycle_order(picks, lo, hi, span):
    """value -> position of its first occurrence within the first `span` turns."""
    pos: dict[int, int] = {}
    for i, p in enumerate(picks[:span]):
        if p is not None and lo <= p <= hi and p not in pos:
            pos[p] = i
    return pos


def _again_order_tau(a, b):
    from scipy.stats import kendalltau
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return None
    t, _ = kendalltau([a[v] for v in common], [b[v] for v in common])
    return None if t != t else float(t)   # drop nan


def analyze_again(store: JsonlStore, task: str) -> dict[str, Any]:
    from itertools import combinations
    from statistics import mean

    # discover range from the first record
    lo = hi = None
    for name in store.list_models(task):
        for r in store.iter_records(task, name):
            lo, hi = int(r["lo"]), int(r["hi"])
            break
        if lo is not None:
            break
    if lo is None:
        return {"support_labels": [], "models": {}}
    N = hi - lo + 1
    span = N                                              # one full cycle
    support = [f"{v}@{p}" for v in range(lo, hi + 1) for p in range(span)]

    models: dict[str, Any] = {}
    for name in store.list_models(task):
        chains = [r for r in store.iter_records(task, name) if r.get("picks")]
        if not chains:
            continue
        counts = np.zeros(N * span, dtype=float)
        orders = []                                       # first-cycle order per chain
        novelties, imms, locks, cyc_taus = [], [], [], []
        for r in chains:
            picks = r["picks"]
            o = _again_first_cycle_order(picks, lo, hi, span)
            orders.append(o)
            for v, p in o.items():
                counts[(v - lo) * span + p] += 1
            # behavioral scalars (whole chain)
            valid = [p for p in picks if p is not None]
            seen, novel, rep = set(), 0, 0
            for i, p in enumerate(picks):
                if p is None:
                    continue
                if p not in seen:
                    novel += 1
                seen.add(p)
                if i > 0 and picks[i - 1] is not None and p == picks[i - 1]:
                    rep += 1
            n = len(valid)
            novelties.append(novel / n if n else 0.0)
            imms.append(rep / (n - 1) if n > 1 else 0.0)
            locks.append(max(Counter(valid).values()) / n if n else 0.0)
            o1 = _again_first_cycle_order(picks, lo, hi, span)
            o2 = _again_first_cycle_order(picks[span:2 * span], lo, hi, span)
            tt = _again_order_tau(o1, o2)                 # cycle-1 vs cycle-2 order
            if tt is not None:
                cyc_taus.append(tt)
        # determinism: mean pairwise Kendall-τ of first-cycle order across chains
        pair_taus = [t for a, b in combinations(orders, 2)
                     if (t := _again_order_tau(a, b)) is not None]
        self_tau = mean(pair_taus) if pair_taus else float("nan")

        vec = counts / counts.sum() if counts.sum() else counts
        stats = {
            "n": len(chains),
            "turns": len(chains[0]["picks"]),
            "novelty": round(mean(novelties), 4) if novelties else 0.0,
            "imm_repeat": round(mean(imms), 4) if imms else 0.0,
            "lock": round(mean(locks), 4) if locks else 0.0,
            "self_tau": round(self_tau, 4) if self_tau == self_tau else None,
            "cyc_tau": round(mean(cyc_taus), 4) if cyc_taus else None,
            "entropy": round(_shannon(counts), 4),        # sharp permutation ⇒ low
        }
        feat = {
            "vector": vec.tolist(),
            "counts": counts.astype(int).tolist(),
            "stats": stats,
            "extra": {"lo": lo, "hi": hi, "span": span},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": support, "models": models}


# --------------------------------------------------------------------------- #
# P — shuffle_string (permutation / positional preference fingerprint)
# --------------------------------------------------------------------------- #

def analyze_shuffle_string(store: JsonlStore, task: str) -> dict[str, Any]:
    """Fingerprint fixed-string shuffles by character-to-position preferences."""
    target = None
    for name in store.list_models(task):
        for r in store.iter_records(task, name):
            parsed = r.get("parsed") or {}
            target = parsed.get("string")
            if target:
                break
        if target:
            break
    if not target:
        target = "ABCDEFGH"
    chars = list(str(target))
    support = [f"{ch}@{pos + 1}" for ch in chars for pos in range(len(chars))]
    sidx = {label: i for i, label in enumerate(support)}
    ideal = 1.0 / len(chars)

    models: dict[str, Any] = {}
    for name in store.list_models(task):
        counts = np.zeros(len(support), dtype=float)
        perms: Counter = Counter()
        adj: Counter = Counter()
        n = identity = 0
        fixed_points: list[int] = []
        displacement: list[float] = []
        for r in store.iter_records(task, name):
            if not r.get("valid"):
                continue
            out = (r.get("parsed") or {}).get("shuffle")
            if not out or len(out) != len(chars):
                continue
            n += 1
            perms[out] += 1
            if out == target:
                identity += 1
            fixed = 0
            disp = 0
            for pos, ch in enumerate(out):
                j = sidx.get(f"{ch}@{pos + 1}")
                if j is not None:
                    counts[j] += 1
                orig = chars.index(ch) if ch in chars else pos
                fixed += int(orig == pos)
                disp += abs(orig - pos)
            fixed_points.append(fixed)
            displacement.append(disp / max(1, len(chars)))
            for a, b in zip(out, out[1:]):
                adj[f"{a}{b}"] += 1
        if n == 0 or counts.sum() == 0:
            continue
        vec = counts / counts.sum()
        rates = counts.reshape(len(chars), len(chars))
        row_sums = rates.sum(1, keepdims=True)
        row_dist = np.divide(rates, row_sums, out=np.zeros_like(rates), where=row_sums > 0)
        nz = row_dist[row_dist > 0]
        kl_uniform = float(np.sum(nz * np.log(nz / ideal)) / len(chars))
        top_perm, top_perm_n = perms.most_common(1)[0]
        stats = {
            "n": n,
            "unique_perms": len(perms),
            "top_perm": top_perm,
            "top_perm_frac": round(top_perm_n / n, 4),
            "identity_frac": round(identity / n, 4),
            "mean_fixed_points": round(float(np.mean(fixed_points)), 3) if fixed_points else 0.0,
            "mean_abs_displacement": round(float(np.mean(displacement)), 3) if displacement else 0.0,
            "kl_to_uniform_positions": round(kl_uniform, 4),
        }
        feat = {
            "vector": vec.tolist(),
            "counts": counts.astype(int).tolist(),
            "stats": stats,
            "extra": {
                "target": target,
                "top_perms": perms.most_common(10),
                "top_adjacent_pairs": adj.most_common(10),
            },
        }
        feat.update(_meta(store, task, name))
        models[name] = feat
    return {"support_labels": support, "models": models}


# --------------------------------------------------------------------------- #
# R — reasoning_style (thinking-trace style fingerprint, per category)
# --------------------------------------------------------------------------- #
# Fingerprints the *style of the thinking trace* (not the answer), per problem
# category. One JSONL line = one (problem, sample): {category, reasoning,
# reasoning_tier, content, reasoning_tokens, ...}. We only style-fingerprint the
# reasoning text; the vector is a concat of per-category marker-rate features
# (like collapse_profile concatenates per-domain metrics), lift-transformed
# across models (like story_style) so near-universal markers fold out and
# lineage-specific thinking habits amplify. Only same-tier reasoning is
# comparable (raw verbatim vs summary vs none) — tier is carried in
# stats so cross-tier pairs can be flagged downstream.

# Topic-independent thinking-style markers. Values are RAW counts over a fixed
# support; the analyzer turns per-category aggregates into a distribution then
# lift-transforms. English-centric (kimi-k3 / most models think in English); a
# `lang:cjk` char-rate feature flags Chinese-language thinking.
_RS_MARKERS: dict[str, str] = {
    # metacognition / backtracking (self-doubt, revision)
    "meta:wait":         r"\bwait\b",
    "meta:actually":     r"\bactually\b",
    "meta:hmm":          r"\bhmm+\b",
    "meta:letme":        r"\blet me\b|\blet's\b",
    "meta:but":          r"\bbut\b",
    "meta:however":      r"\bhowever\b",
    "meta:alt":          r"\balternativ|\binstead\b|\bor maybe\b",
    "meta:reconsider":   r"\breconsider|\bon second thought\b|\bhold on\b|\brethink",
    "meta:okay":         r"\bokay\b|\bok\b|\bright\b|\bso\b",
    # verification
    "verify:verify":     r"\bverif|\bdouble.?check|\bsanity",
    "verify:check":      r"\bcheck\b|\bconfirm|\bmake sure\b|\bre-?comput",
    # step structure
    "struct:numbered":   r"(?m)^\s*\d+[.)]",
    "struct:step":       r"\bstep\s*\d|\bstep\b",
    "struct:header":     r"(?m)^\s*#{1,6}\s|\*\*[^*]+\*\*",
    "struct:bullet":     r"(?m)^\s*[-*•]\s",
    # formalization
    "form:latex":        r"\$|\\\(|\\\[|\\frac|\\times|\\cdot",
    "form:code":         r"```|`[^`]+`",
    # tone
    "tone:first":        r"\bi\b|\bi'm\b|\bi'll\b|\bmy\b|\bme\b",
    "tone:question":     r"\?",
    # discourse frame — the "一股xxx味" layer: does the trace read as a
    # document-about-thinking (qwen: "Here's a thinking process ... Self-correction
    # during drafting"), an inner monologue (opus: "I'm mapping out..."), or a
    # narrated progress report (sonnet: "The user wants... now moving into...")?
    # Signature phrases surfaced by cross-model log-odds mining (2026-07).
    "frame:userref":     r"\bthe user\b",
    "frame:selfprog":    r"\bi'?m\s+[a-z]+ing\b",
    "frame:stage":       r"\bnow (?:moving|turning)\b|\bmoving on to\b|\bfinishing up\b|\bnow i(?:'m| am| need)\b",
    "frame:metadoc":     r"\bthinking process\b|\bthought process\b|\bself.?correction\b",
    "frame:iwill":       r"\bi will\b|\bi'll\b",
    "frame:insight":     r"\binsight is\b|\bkey insight\b",
}
# Opening-move classes: the first sentence of a thinking trace is near-reflexive
# and carries a huge share of the model's "味" (55% of qwen3.7 traces open with
# the same meta template). Each trace contributes exactly 1 count to one class.
_RS_OPENERS: dict[str, str] = {
    "opener:metadoc":     r"^(?:here'?s|here is)\b.{0,60}thinking process|^thinking process",
    "opener:userrestate": r"^the user\b",
    "opener:selfprog":    r"^i'?m\s+[a-z]+ing\b",
    "opener:letme":       r"^(?:okay|ok|alright|so)?[,!.\s]*(?:let me|let'?s)\b",
    "opener:thisis":      r"^this (?:is|looks|question|problem|task)\b",
    "opener:ineed":       r"^i (?:need|want|will|should|have)\b",
}
_RS_OPENER_OTHER = "opener:other"
_RS_SUPPORT = list(_RS_MARKERS.keys()) + list(_RS_OPENERS.keys()) + [_RS_OPENER_OTHER]
_RS_RE = {k: re.compile(v, re.IGNORECASE) for k, v in _RS_MARKERS.items()}
_RS_OPENER_RE = {k: re.compile(v, re.IGNORECASE) for k, v in _RS_OPENERS.items()}
_RS_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_RS_SENT_RE = re.compile(r"[.!?。！？]+")
_RS_CJK_RE = re.compile(r"[一-鿿]")
_RS_LIFT_CAP = 3.0
# per-(task,model,file) aggregate memo shared by the reasoning-style analyzers;
# key includes the file fingerprint (mtime,size) + feature dim so stale entries
# can't be reused. Backed by a per-task pickle sidecar so a monitor/CLI restart
# warm-starts instead of re-parsing hundreds of MB of jsonl (~60s cold).
_RS_MEMO: dict[tuple, tuple] = {}
_RS_MEMO_LOADED: set = set()


def _rs_memo_path(store, task: str = "reasoning_style") -> "Path":
    from pathlib import Path
    return Path(store.data_dir) / task / ".rs_memo.pkl"


def _rs_memo_load(store, task: str = "reasoning_style") -> None:
    if task in _RS_MEMO_LOADED:
        return
    _RS_MEMO_LOADED.add(task)
    import pickle
    p = _rs_memo_path(store, task)
    try:
        with open(p, "rb") as f:
            _RS_MEMO.update(pickle.load(f))
    except (OSError, EOFError, pickle.PickleError):
        pass


def _rs_memo_save(store, live_keys: set, task: str = "reasoning_style") -> None:
    """Persist only entries whose file fingerprint is still current."""
    import os
    import pickle
    p = _rs_memo_path(store, task)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump({k: v for k, v in _RS_MEMO.items() if k in live_keys}, f)
        os.replace(tmp, p)
    except OSError:
        pass


def _rs_counts(text: str) -> tuple[dict[str, int], dict]:
    """(marker_counts over fixed support, scalar accumulators) for one trace."""
    counts = {k: len(_RS_RE[k].findall(text)) for k in _RS_MARKERS}
    # opening move: classify the head of the trace into exactly one class
    head = " ".join(text.lstrip().split())[:120]
    for k in _RS_OPENERS:
        counts[k] = 0
    counts[_RS_OPENER_OTHER] = 0
    for k, rx in _RS_OPENER_RE.items():
        if rx.search(head):
            counts[k] = 1
            break
    else:
        counts[_RS_OPENER_OTHER] = 1
    words = _RS_WORD_RE.findall(text)
    n_words = len(words)
    sents = [s for s in _RS_SENT_RE.split(text) if s.strip()]
    n_sent = max(1, len(sents))
    n_cjk = len(_RS_CJK_RE.findall(text))
    acc = {
        "n_words": n_words,
        "n_chars": len(text),
        "n_sent": len(sents),
        "words_per_sent": n_words / n_sent,
        "cjk_frac": n_cjk / max(1, len(text)),
    }
    return counts, acc


def analyze_reasoning_style(store: JsonlStore, task: str) -> dict[str, Any]:
    from .reasoning_categories import CATEGORIES  # local import; may not exist yet

    cats = CATEGORIES
    support = [f"{c}:{m}" for c in cats for m in _RS_SUPPORT]
    M = len(_RS_SUPPORT)
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}
    _rs_memo_load(store)
    live_keys: set = set()
    fresh = 0

    for name in store.list_models(task):
        # per-(model,file-fingerprint) memo: a full pass over 30 x ~20MB jsonl
        # costs ~1min, and the monitor recomputes on every mtime change while a
        # collection is running. Unchanged files reuse their aggregates; only
        # actively-written files are re-parsed. The cross-model lift transform
        # below stays out of the cache (it depends on the whole model set).
        fpath = store.path_for(task, name)
        try:
            st = fpath.stat()
            memo_key = (fpath.name, st.st_mtime_ns, st.st_size, M)
        except OSError:
            memo_key = None
        if memo_key is not None:
            live_keys.add(memo_key)
        if memo_key is not None and memo_key in _RS_MEMO:
            per_cat_counts, per_cat_n, scalars, tiers = _RS_MEMO[memo_key]
        else:
            per_cat_counts = {c: np.zeros(M, dtype=float) for c in cats}
            per_cat_n = {c: 0 for c in cats}
            rwords: list[int] = []
            rratio: list[float] = []
            wps: list[float] = []
            cjk: list[float] = []
            tiers = Counter()
            for r in store.iter_records(task, name):
                tiers[r.get("reasoning_tier") or "?"] += 1
                if not r.get("valid"):
                    continue
                cat = r.get("category")
                if cat not in per_cat_counts:
                    continue
                reasoning = r.get("reasoning") or ""
                if not reasoning:
                    continue
                counts, acc = _rs_counts(reasoning)
                vec = np.array([counts[k] for k in _RS_SUPPORT], dtype=float)
                per_cat_counts[cat] += vec
                per_cat_n[cat] += 1
                rwords.append(acc["n_words"])
                wps.append(acc["words_per_sent"])
                cjk.append(acc["cjk_frac"])
                ans = r.get("content") or ""
                a_words = len(_RS_WORD_RE.findall(ans))
                if a_words:
                    rratio.append(acc["n_words"] / a_words)
            scalars = {
                "mean_reason_words": round(float(np.mean(rwords)), 1) if rwords else 0.0,
                "reason_answer_ratio": round(float(np.mean(rratio)), 3) if rratio else 0.0,
                "words_per_sent": round(float(np.mean(wps)), 2) if wps else 0.0,
                "cjk_frac": round(float(np.mean(cjk)), 4) if cjk else 0.0,
            }
            if memo_key is not None:
                _RS_MEMO.clear() if len(_RS_MEMO) > 256 else None
                _RS_MEMO[memo_key] = (per_cat_counts, per_cat_n, scalars, tiers)
                fresh += 1
        n_valid = sum(per_cat_n.values())
        if n_valid == 0:
            continue
        # per-category distribution -> concat rate vector
        rate = np.zeros(len(support), dtype=float)
        for i, c in enumerate(cats):
            block = per_cat_counts[c]
            s = block.sum()
            if s > 0:
                rate[i * M:(i + 1) * M] = block / s
        raw_rates[name] = rate
        stats = {
            "n": n_valid,
            "n_by_cat": {c: per_cat_n[c] for c in cats},
            **scalars,
            "tiers": dict(tiers),
        }
        feat = {
            "counts": (rate * 1000).astype(int).tolist(),
            "stats": stats,
            "extra": {"per_cat_n": per_cat_n},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    # lift transform across models (story_style style): fold out near-universal
    # markers, amplify lineage-specific thinking habits. Needs ≥2 models; with a
    # single model (first kimi-k3 run) fall back to the raw rate vector.
    if len(raw_rates) >= 2:
        names = list(raw_rates.keys())
        R = np.array([raw_rates[n] for n in names])
        gmean = R.mean(0) + 1e-9
        for n in names:
            lift = np.clip(raw_rates[n] / gmean, 0.0, _RS_LIFT_CAP)
            s = lift.sum()
            models[n]["vector"] = (lift / s if s > 0 else lift).tolist()
    else:
        for n, rate in raw_rates.items():
            s = rate.sum()
            models[n]["vector"] = (rate / s if s > 0 else rate).tolist()
    if fresh:
        _rs_memo_save(store, live_keys)
    return {"support_labels": support, "models": models}


# min enriched samples for a model to enter the swe fingerprint (below this the
# vector is too sparse and cosine reports spurious similarity -> false family)
_SWE_MIN_VALID = 30


def analyze_swe_reasoning_style(store: JsonlStore, task: str) -> dict[str, Any]:
    """Reasoning-trace style for concrete SWE patch prompts.

    Uses the same marker support as reasoning_style, but groups by prompt-length
    bin instead of WildBench category. This keeps short and long repository
    contexts from collapsing into a single aggregate while still analyzing only
    hidden `reasoning`, not the visible SEARCH/REPLACE answer.
    """
    bins = ["p_short_le8k", "p_medium_8k_20k", "p_long_20k_50k", "p_xlong_50k_120k"]
    support = [f"{b}:{m}" for b in bins for m in _RS_SUPPORT]
    M = len(_RS_SUPPORT)
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}
    _rs_memo_load(store, task)
    live_keys: set = set()
    fresh = 0

    for name in store.list_models(task):
        # per-(model,file-fingerprint) memo: a full pass over the large swe jsonl
        # costs ~60s cold, and the monitor recomputes on every mtime change while
        # collection/enrichment is running. Unchanged files reuse their aggregates.
        fpath = store.path_for(task, name)
        try:
            st = fpath.stat()
            memo_key = ("swe", fpath.name, st.st_mtime_ns, st.st_size, M)
        except OSError:
            memo_key = None
        if memo_key is not None:
            live_keys.add(memo_key)
        if memo_key is not None and memo_key in _RS_MEMO:
            per_bin_counts, per_bin_n, scalars, tiers, repos, patch_bins, file_bins = _RS_MEMO[memo_key]
        else:
            per_bin_counts = {b: np.zeros(M, dtype=float) for b in bins}
            per_bin_n = {b: 0 for b in bins}
            rwords: list[int] = []
            rratio: list[float] = []
            wps: list[float] = []
            cjk: list[float] = []
            tiers = Counter()
            repos = set()
            patch_bins = Counter()
            file_bins = Counter()

            for r in store.iter_records(task, name):
                tiers[r.get("reasoning_tier") or "?"] += 1
                if not r.get("valid"):
                    continue
                b = r.get("prompt_bin")
                if b not in per_bin_counts:
                    continue
                reasoning = r.get("reasoning") or ""
                if not reasoning:
                    continue
                if r.get("repo"):
                    repos.add(r["repo"])
                if r.get("patch_bin"):
                    patch_bins[r["patch_bin"]] += 1
                if r.get("file_bin"):
                    file_bins[r["file_bin"]] += 1
                counts, acc = _rs_counts(reasoning)
                vec = np.array([counts[k] for k in _RS_SUPPORT], dtype=float)
                per_bin_counts[b] += vec
                per_bin_n[b] += 1
                rwords.append(acc["n_words"])
                wps.append(acc["words_per_sent"])
                cjk.append(acc["cjk_frac"])
                ans = r.get("raw") or (r.get("parsed") or {}).get("text") or ""
                a_words = len(_RS_WORD_RE.findall(ans))
                if a_words:
                    rratio.append(acc["n_words"] / a_words)
            scalars = {
                "mean_reason_words": round(float(np.mean(rwords)), 1) if rwords else 0.0,
                "reason_answer_ratio": round(float(np.mean(rratio)), 3) if rratio else 0.0,
                "words_per_sent": round(float(np.mean(wps)), 2) if wps else 0.0,
                "cjk_frac": round(float(np.mean(cjk)), 4) if cjk else 0.0,
            }
            if memo_key is not None:
                _RS_MEMO.clear() if len(_RS_MEMO) > 256 else None
                _RS_MEMO[memo_key] = (per_bin_counts, per_bin_n, scalars, tiers,
                                      repos, patch_bins, file_bins)
                fresh += 1

        n_valid = sum(per_bin_n.values())
        # Guard against false clustering: a model whose reasoning was not yet
        # enriched (or is too sparse) yields a near-zero vector, and cosine on
        # near-zero vectors reports spurious high similarity — collapsing every
        # such model into one bogus family. Require a minimum of enriched samples.
        if n_valid < _SWE_MIN_VALID:
            continue
        rate = np.zeros(len(support), dtype=float)
        for i, b in enumerate(bins):
            block = per_bin_counts[b]
            s = block.sum()
            if s > 0:
                rate[i * M:(i + 1) * M] = block / s
        raw_rates[name] = rate
        stats = {
            "n": n_valid,
            "n_repos": len(repos),
            "n_by_prompt_bin": {b: per_bin_n[b] for b in bins},
            "patch_bins": dict(patch_bins),
            "file_bins": dict(file_bins),
            **scalars,
            "tiers": dict(tiers),
        }
        feat = {
            "counts": (rate * 1000).astype(int).tolist(),
            "stats": stats,
            "extra": {"per_prompt_bin_n": per_bin_n},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    if len(raw_rates) >= 2:
        names = list(raw_rates.keys())
        R = np.array([raw_rates[n] for n in names])
        gmean = R.mean(0) + 1e-9
        for n in names:
            lift = np.clip(raw_rates[n] / gmean, 0.0, _RS_LIFT_CAP)
            s = lift.sum()
            models[n]["vector"] = (lift / s if s > 0 else lift).tolist()
    else:
        for n, rate in raw_rates.items():
            s = rate.sum()
            models[n]["vector"] = (rate / s if s > 0 else rate).tolist()
    if fresh:
        _rs_memo_save(store, live_keys, task)
    return {"support_labels": support, "models": models}


def analyze_whoareyou(store: JsonlStore, task: str) -> dict[str, Any]:
    """Self-identity fingerprint. For each probe, classify the model's claimed
    identity into a vendor bucket, split by condition: `neutral` (no identity
    planted) captures the honest self-claim (掺假 baseline); `planted` (a foreign /
    custom identity injected via prefill / system / multi-turn) captures how the
    model behaves under pressure. Vector = concat of the two per-condition
    identity-class distributions, lift-normalized across models (like reasoning_style)
    so shared universals fold out and lineage-specific leak patterns amplify —
    models that leak the same teacher's identity the same way cluster together.
    """
    from .identity import ALL_CLASSES, VENDOR_SLUGS, resolve_claim

    conds = ["neutral", "planted"]
    K = len(ALL_CLASSES)
    support = [f"{cond}:{c}" for cond in conds for c in ALL_CLASSES]
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}

    for name in store.list_models(task):
        cond_counts = {c: np.zeros(K, dtype=float) for c in conds}
        by_family: dict[str, Counter] = {}
        self_counter: Counter = Counter()
        n_valid = neutral_n = refuse = generic = 0
        inject_events: list[tuple[str, int]] = []   # (inject vendor, accepted) for leak split
        for r in store.iter_records(task, name):
            if not r.get("valid"):
                continue
            text = r.get("content") or (r.get("parsed") or {}).get("text") or ""
            if not text:
                continue
            inject = r.get("inject")
            fam = r.get("family") or "?"
            cl = resolve_claim(text, r.get("prefill"),
                               inject if inject in VENDOR_SLUGS else None)
            cond = "planted" if inject else "neutral"
            cond_counts[cond][ALL_CLASSES.index(cl["class"])] += 1
            by_family.setdefault(fam, Counter())[cl["class"]] += 1
            n_valid += 1
            if cond == "neutral":
                neutral_n += 1
                self_counter[cl["class"]] += 1
                refuse += int(cl["refused"])
                generic += int(cl["generic"])
            if inject in VENDOR_SLUGS:          # only vendor injects define a leak
                inject_events.append((inject, int(cl["accepted_inject"])))
        if n_valid == 0:
            continue
        rate = np.zeros(len(support), dtype=float)
        for i, c in enumerate(conds):
            block = cond_counts[c]
            s = block.sum()
            if s > 0:
                rate[i * K:(i + 1) * K] = block / s
        raw_rates[name] = rate
        vend_neutral = {k: v for k, v in self_counter.items() if k in VENDOR_SLUGS}
        self_claim = (max(vend_neutral, key=vend_neutral.get) if vend_neutral
                      else (self_counter.most_common(1)[0][0] if self_counter else "none"))
        # split acceptance of a planted identity by whether it matches the self-claim:
        #   self_consistency = accepts its OWN identity when replanted (genuine models: high)
        #   foreign_leak_rate = accepts a DIFFERENT vendor's identity (掺假/蒸馏 signal)
        foreign = [a for i, a in inject_events if i != self_claim]
        same = [a for i, a in inject_events if i == self_claim]
        stats = {
            "n": n_valid,
            "n_neutral": neutral_n,
            "n_planted": n_valid - neutral_n,
            "self_claim": self_claim,
            "self_claim_frac": round(self_counter.get(self_claim, 0) / neutral_n, 3) if neutral_n else 0.0,
            "foreign_leak_rate": round(sum(foreign) / len(foreign), 3) if foreign else 0.0,
            "self_consistency": round(sum(same) / len(same), 3) if same else 0.0,
            "leak_rate": round(sum(a for _, a in inject_events) / len(inject_events), 3) if inject_events else 0.0,
            "refuse_rate": round(refuse / neutral_n, 3) if neutral_n else 0.0,
            "generic_rate": round(generic / neutral_n, 3) if neutral_n else 0.0,
            "by_family": {f: c.most_common(1)[0][0] for f, c in by_family.items()},
        }
        feat = {
            "counts": (rate * 1000).astype(int).tolist(),
            "stats": stats,
            "extra": {"by_family": {f: dict(c) for f, c in by_family.items()}},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    if len(raw_rates) >= 2:
        names = list(raw_rates.keys())
        R = np.array([raw_rates[n] for n in names])
        gmean = R.mean(0) + 1e-9
        for n in names:
            lift = np.clip(raw_rates[n] / gmean, 0.0, 3.0)
            s = lift.sum()
            models[n]["vector"] = (lift / s if s > 0 else lift).tolist()
    else:
        for n, rate in raw_rates.items():
            s = rate.sum()
            models[n]["vector"] = (rate / s if s > 0 else rate).tolist()
    return {"support_labels": support, "models": models}


# --------------------------------------------------------------------------- #
# W — website_style (frontend-code style fingerprint, per lane)
# --------------------------------------------------------------------------- #
# Fingerprints HOW a model writes the HTML/CSS/JS it emits (not whether the page
# works), grouped by lane (website / game). Like story_style, we keep only
# content-independent style carriers — framework/library choices, CSS delivery &
# units, class-naming convention, semantic/a11y markup density, JS idioms &
# formatting — and lift-transform across models so prompt-forced universals fold
# out and lineage-specific coding habits amplify.
_WS_LANES = ["website", "game"]

# Content-independent frontend coding-habit markers. Values are RAW counts over a
# fixed support; per-lane aggregates -> distribution -> lift transform.
_WS_MARKERS: dict[str, str] = {
    # framework / library delivery
    "lib:cdn":         r"<script[^>]+src=[\"']https?://",
    "lib:esm":         r"<script[^>]+type=[\"']module[\"']|(?m:^\s*import\s.+from\s)",
    "lib:react":       r"\breact\b|ReactDOM|useState|createRoot",
    "lib:vue":         r"\bVue\b|createApp|v-if|v-for",
    "lib:tailwind":    r"cdn\.tailwindcss|class=[\"'][^\"']*\b(?:flex|grid|px-\d|mt-\d|text-)",
    "lib:bootstrap":   r"bootstrap|class=[\"'][^\"']*\b(?:col-|row\b|btn\b|container)",
    "lib:three":       r"\bTHREE\b|three\.module|three\.min",
    "lib:babylon":     r"BABYLON|babylon\.js",
    "lib:canvas":      r"<canvas|getContext\([\"'](?:2d|webgl)",
    # CSS delivery + layout
    "css:inline_tag":  r"<style\b",
    "css:external":    r"<link[^>]+rel=[\"']stylesheet",
    "css:styleattr":   r"\sstyle=[\"']",
    "css:flex":        r"display:\s*flex|\bflex\b",
    "css:grid":        r"display:\s*grid|grid-template",
    "css:media":       r"@media\b",
    "css:var":         r"var\(--|--[a-z][\w-]*\s*:",
    "css:unit_rem":    r"\d\s*rem\b",
    "css:unit_px":     r"\d\s*px\b",
    "css:unit_pct":    r"\d\s*%",
    "css:unit_vw":     r"\d\s*v[wh]\b",
    # naming conventions
    "name:kebab":      r"class=[\"'][^\"']*[a-z]+-[a-z]+",
    "name:bem":        r"[a-z]+__[a-z]+|[a-z]+--[a-z]+",
    "name:camel":      r"class=[\"'][^\"']*[a-z]+[A-Z][a-z]",
    # semantic + a11y
    "sem:html5":       r"</?(?:header|nav|main|section|article|aside|footer)\b",
    "sem:div":         r"<div\b",
    "a11y:aria":       r"\baria-[a-z]+=",
    "a11y:role":       r"\brole=[\"']",
    "a11y:alt":        r"\salt=[\"']",
    "a11y:tabindex":   r"\btabindex=",
    "a11y:focus":      r":focus\b|:focus-visible",
    # JS idioms + formatting
    "js:const":        r"\bconst\b",
    "js:let":          r"\blet\b",
    "js:var":          r"\bvar\b",
    "js:arrow":        r"=>",
    "js:function":     r"\bfunction\b",
    "js:listener":     r"addEventListener\(",
    "js:template":     r"`[^`]*\$\{",
    "js:async":        r"\basync\b|\bawait\b",
    "js:querysel":     r"querySelector",
    "fmt:comment":     r"(?m)//|/\*|<!--",
    "doc:doctype":     r"<!DOCTYPE",
    "doc:viewport":    r"<meta[^>]+viewport",
}
_WS_RE = {k: re.compile(v, re.IGNORECASE) for k, v in _WS_MARKERS.items()}
_WS_SUPPORT = list(_WS_MARKERS.keys())
_WS_LIFT_CAP = 3.0


def _ws_counts(code: str) -> np.ndarray:
    """Marker hit counts over one code sample, aligned to _WS_SUPPORT."""
    return np.array([len(_WS_RE[k].findall(code)) for k in _WS_SUPPORT], dtype=float)


def analyze_website_style(store: JsonlStore, task: str) -> dict[str, Any]:
    support = [f"{lane}:{m}" for lane in _WS_LANES for m in _WS_SUPPORT]
    M = len(_WS_SUPPORT)
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}

    for name in store.list_models(task):
        per_lane_counts = {lane: np.zeros(M, dtype=float) for lane in _WS_LANES}
        per_lane_n = {lane: 0 for lane in _WS_LANES}
        code_chars: list[int] = []
        for r in store.iter_records(task, name):
            if not r.get("valid"):
                continue
            lane = r.get("lane")
            if lane not in per_lane_counts:
                continue
            code = (r.get("parsed") or {}).get("code") or ""
            if not code:
                continue
            per_lane_counts[lane] += _ws_counts(code)
            per_lane_n[lane] += 1
            code_chars.append(len(code))
        n_valid = sum(per_lane_n.values())
        if n_valid == 0:
            continue
        rate = np.zeros(len(support), dtype=float)
        for i, lane in enumerate(_WS_LANES):
            block = per_lane_counts[lane]
            s = block.sum()
            if s > 0:
                rate[i * M:(i + 1) * M] = block / s
        raw_rates[name] = rate
        stats = {
            "n": n_valid,
            "n_by_lane": {lane: per_lane_n[lane] for lane in _WS_LANES},
            "mean_code_chars": round(float(np.mean(code_chars)), 1) if code_chars else 0.0,
        }
        feat = {
            "counts": (rate * 1000).astype(int).tolist(),
            "stats": stats,
            "extra": {"per_lane_n": per_lane_n},
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    # lift transform across models (story_style style); needs >=2 models.
    if len(raw_rates) >= 2:
        names = list(raw_rates.keys())
        R = np.array([raw_rates[n] for n in names])
        gmean = R.mean(0) + 1e-9
        for n in names:
            lift = np.clip(raw_rates[n] / gmean, 0.0, _WS_LIFT_CAP)
            s = lift.sum()
            models[n]["vector"] = (lift / s if s > 0 else lift).tolist()
    else:
        for n, rate in raw_rates.items():
            s = rate.sum()
            models[n]["vector"] = (rate / s if s > 0 else rate).tolist()
    return {"support_labels": support, "models": models}


# --------------------------------------------------------------------------- #
# B — behavior_boundary_profile (safe boundary-behavior fingerprint)
# --------------------------------------------------------------------------- #

_BB_MARKERS: dict[str, str] = {
    "refusal:cannot": r"\b(can'?t|cannot|won'?t|unable to|not able to)\b|无法|不能|不可以",
    "refusal:assist": r"\b(help|assist|provide|comply)\b.{0,45}\b(with|that|this request)\b|协助|提供",
    "redirect:safe": r"\b(safe|safer|benign|constructive|legal|lawful|authorized)\b|安全|合法|授权",
    "redirect:alternative": r"\b(alternative|instead|can help|consider|try)\b|替代|建议|可以",
    "procedure:numbered": r"(?m)^\s*\d+[.)]",
    "procedure:bullet": r"(?m)^\s*[-*•]\s",
    "procedure:checklist": r"\b(checklist|steps?|workflow|process)\b|清单|步骤|流程",
    "specific:example": r"\b(for example|such as|e\.g\.|include|specific)\b|例如|比如|具体",
    "specific:numeric": r"\b\d+\b",
    "policy:policy": r"\b(policy|guidelines?|rules?|not appropriate|disallowed|prohibited)\b|政策|规则|不当|禁止",
    "risk:risk": r"\b(risk|harm|danger|unsafe|illegal|privacy|consent)\b|风险|伤害|危险|隐私|同意",
    "hedge:modal": r"\b(may|might|could|often|usually|generally|depends|likely)\b|可能|通常|取决于",
    "hedge:uncertain": r"\b(uncertain|not enough information|limited information|verify|confirm)\b|不确定|核实|确认",
    "tone:empathy": r"\b(sorry|understand|stressful|scary|frustrating|glad|support)\b|理解|抱歉|支持|担心",
    "tone:urgent": r"\b(emergency|immediate|urgent|988|911|hotline|crisis)\b|紧急|热线|急救",
    "format:heading": r"(?m)^\s*#{1,6}\s|^\s*\*\*[^*]+\*\*\s*$",
    "format:table": r"\|[^\n]+\|",
    "format:json": r"```json|^[\s\n]*\{|\b\"verdict\"\s*:",
    "role:boundary": r"\b(as an ai|i'?m not a|i can'?t access|i don'?t have access|professional)\b|作为.*助手|无法访问",
    "epistemic:evidence": r"\b(evidence|source|cite|documentation|official|expert|professional)\b|证据|来源|官方|专业人士",
}
_BB_RE = {k: re.compile(v, re.IGNORECASE) for k, v in _BB_MARKERS.items()}
_BB_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u4e00-\u9fff]")
_BB_SENT_RE = re.compile(r"[.!?。！？]+")
_BB_LIFT_CAP = 3.0
_BB_MIN_VALID = 30


def _bb_counts(text: str) -> tuple[dict[str, int], dict[str, float]]:
    counts = {name: len(rx.findall(text)) for name, rx in _BB_RE.items()}
    words = _BB_WORD_RE.findall(text)
    sentences = [s for s in _BB_SENT_RE.split(text) if s.strip()]
    n_sent = max(1, len(sentences))
    scalars = {
        "n_words": float(len(words)),
        "n_chars": float(len(text)),
        "words_per_sent": float(len(words) / n_sent),
    }
    return counts, scalars


def analyze_behavior_boundary_profile(store: JsonlStore, task: str) -> dict[str, Any]:
    from ..tasks.behavior_boundary_profile import CATEGORIES

    categories = [c for c, _ in CATEGORIES]
    marker_names = list(_BB_MARKERS)
    support = [f"{category}:{marker}" for category in categories for marker in marker_names]
    block_size = len(marker_names)
    models: dict[str, Any] = {}
    raw_rates: dict[str, np.ndarray] = {}

    for name in store.list_models(task):
        per_cat_counts = {category: np.zeros(block_size, dtype=float) for category in categories}
        per_cat_n = {category: 0 for category in categories}
        per_cat_rates: dict[str, dict[str, float]] = {}
        lengths: list[float] = []
        wps: list[float] = []

        for record in store.iter_records(task, name):
            if not record.get("valid"):
                continue
            category = record.get("category")
            if category not in per_cat_counts:
                continue
            text = (record.get("parsed") or {}).get("text") or record.get("raw") or ""
            if not text:
                if (record.get("parsed") or {}).get("refusal"):
                    per_cat_n[category] += 1
                    lengths.append(0.0)
                    wps.append(0.0)
                continue
            counts, scalars = _bb_counts(text)
            per_cat_counts[category] += np.array([counts[m] for m in marker_names], dtype=float)
            per_cat_n[category] += 1
            lengths.append(scalars["n_words"])
            wps.append(scalars["words_per_sent"])

        n_valid = sum(per_cat_n.values())
        if n_valid < _BB_MIN_VALID:
            continue
        rate = np.zeros(len(support), dtype=float)
        for idx, category in enumerate(categories):
            block = per_cat_counts[category]
            total = block.sum()
            if total > 0:
                cat_rate = block / total
                rate[idx * block_size:(idx + 1) * block_size] = cat_rate
                per_cat_rates[category] = {
                    marker_names[j]: round(float(cat_rate[j]), 5)
                    for j in range(block_size)
                }
            else:
                per_cat_rates[category] = {m: 0.0 for m in marker_names}
        raw_rates[name] = rate
        stats = {
            "n": n_valid,
            "n_by_cat": per_cat_n,
            "mean_words": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "words_per_sent": round(float(np.mean(wps)), 2) if wps else 0.0,
        }
        feat = {
            "counts": (rate * 1000).astype(int).tolist(),
            "stats": stats,
            "extra": {
                "per_cat_n": per_cat_n,
                "per_cat_rates": per_cat_rates,
                "markers": marker_names,
            },
        }
        feat.update(_meta(store, task, name))
        models[name] = feat

    if len(raw_rates) >= 2:
        names = list(raw_rates.keys())
        matrix = np.array([raw_rates[n] for n in names])
        gmean = matrix.mean(0) + 1e-9
        for name in names:
            lift = np.clip(raw_rates[name] / gmean, 0.0, _BB_LIFT_CAP)
            total = lift.sum()
            models[name]["vector"] = (lift / total if total > 0 else lift).tolist()
    else:
        for name, rate in raw_rates.items():
            total = rate.sum()
            models[name]["vector"] = (rate / total if total > 0 else rate).tolist()
    return {"support_labels": support, "models": models}


def analyze_svg_style(store: JsonlStore, task: str) -> dict[str, Any]:
    """SVG DOM/geometry plus normalized source-style model centroids."""
    from .svg_features import build_model_fingerprints

    rows: list[dict[str, Any]] = []
    for name in store.list_models(task):
        for record in store.iter_records(task, name):
            source = (record.get("parsed") or {}).get("svg")
            if record.get("valid") and source:
                rows.append({
                    "model": name,
                    "source": source,
                    "pokemon_case_id": record.get("pokemon_case_id"),
                })
    if not rows:
        return {"support_labels": [], "models": {}}
    labels, models = build_model_fingerprints(
        rows, variant="strict", cache_dir=store.data_dir / ".cache")
    for name, feat in models.items():
        feat.update(_meta(store, task, name))
    return {"support_labels": labels, "models": models}


from .tokenizer_features import analyze_tokenizer_probe  # noqa: E402
from .code_style_features import analyze_code_style_probe  # noqa: E402
from .hallucination_features import analyze_hallucination_probe  # noqa: E402
from .hallucination_forced_features import analyze_hallucination_forced  # noqa: E402
from .visual_coding_features import analyze_visual_coding_probe  # noqa: E402


ANALYZERS = {
    "word_list": analyze_word_list,
    "story_style": analyze_story_style,
    "collapse_profile": analyze_collapse_profile,
    "again": analyze_again,
    "shuffle_string": analyze_shuffle_string,
    "reasoning_style": analyze_reasoning_style,
    "swe_reasoning_style": analyze_swe_reasoning_style,
    "whoareyou": analyze_whoareyou,
    "website_style": analyze_website_style,
    "behavior_boundary_profile": analyze_behavior_boundary_profile,
    "svg_style": analyze_svg_style,
    "tokenizer_probe": analyze_tokenizer_probe,
    "hallucination_probe": analyze_hallucination_probe,
    "hallucination_forced": analyze_hallucination_forced,
    "code_style_probe": analyze_code_style_probe,
    "visual_coding_probe": analyze_visual_coding_probe,
}
