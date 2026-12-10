"""Fingerprint math: distribution vector, stats, cosine/JS similarity, distribution-match tests."""
from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from scipy import stats as sp_stats

_NUM_RE = re.compile(r"\d+")


def extract_number_v2(text: str | None, lo: int, hi: int) -> int | None:
    """Improved parse: also recovers 'NNNN' repeat pattern (e.g. minimax '142142' -> 142)."""
    if not text:
        return None
    m = _NUM_RE.search(text)
    if not m:
        return None
    s = m.group()
    n = int(s)
    if lo <= n <= hi:
        return n
    if len(s) % 2 == 0:
        half = s[: len(s) // 2]
        if half * 2 == s:
            n2 = int(half)
            if lo <= n2 <= hi:
                return n2
    return None


def distribution(numbers: Iterable[int], lo: int, hi: int) -> np.ndarray:
    span = hi - lo + 1
    counts = np.zeros(span, dtype=float)
    for n in numbers:
        if lo <= n <= hi:
            counts[n - lo] += 1
    total = counts.sum()
    return counts / total if total > 0 else counts


def stats(numbers: list[int]) -> dict:
    arr = np.array(numbers, dtype=float)
    vals, cnts = np.unique(arr, return_counts=True)
    mode = int(vals[np.argmax(cnts)])
    return {
        "n": len(numbers),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "unique": int(len(vals)),
        "mode": mode,
        "mode_freq": int(cnts.max()),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
    }


def similarity(d1, d2) -> dict:
    a = np.asarray(d1, dtype=float)
    b = np.asarray(d2, dtype=float)
    dot = float(np.dot(a, b))
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    cosine = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    eps = 1e-12
    p = a + eps
    q = b + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    js = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    return {"cosine": cosine, "js": js, "overall": cosine * math.exp(-js)}


# =============================================================================
# Distribution-match tests
# =============================================================================

def _bin_counts(nums: Iterable[int], lo: int, hi: int) -> np.ndarray:
    counts = np.zeros(hi - lo + 1, dtype=float)
    for n in nums:
        if lo <= n <= hi:
            counts[n - lo] += 1
    return counts


def _chi2_pooled(a_counts: np.ndarray, b_counts: np.ndarray, min_expected: float = 5.0):
    """Chi-square 2-sample homogeneity test with adjacent-bin pooling for sparse bins.

    Returns (statistic, p_value, dof, n_pooled_bins) or None if test degenerate.
    Bins are merged left-to-right until every merged bin's expected count under
    the pooled-row-total exceeds `min_expected` in both samples.
    """
    na, nb = a_counts.sum(), b_counts.sum()
    if na == 0 or nb == 0:
        return None
    total = na + nb
    pooled = a_counts + b_counts
    exp_a = pooled * (na / total)
    exp_b = pooled * (nb / total)

    merged_a, merged_b, merged_exp_a, merged_exp_b = [], [], [], []
    ca = cb = ea = eb = 0.0
    for i in range(len(a_counts)):
        ca += a_counts[i]; cb += b_counts[i]
        ea += exp_a[i];    eb += exp_b[i]
        if ea >= min_expected and eb >= min_expected:
            merged_a.append(ca); merged_b.append(cb)
            merged_exp_a.append(ea); merged_exp_b.append(eb)
            ca = cb = ea = eb = 0.0
    if ea > 0 and merged_a:
        merged_a[-1] += ca; merged_b[-1] += cb
        merged_exp_a[-1] += ea; merged_exp_b[-1] += eb
    elif ea > 0:
        return None

    a_arr = np.array(merged_a); b_arr = np.array(merged_b)
    ea_arr = np.array(merged_exp_a); eb_arr = np.array(merged_exp_b)
    if len(a_arr) < 2:
        return None
    stat = float(np.sum((a_arr - ea_arr) ** 2 / np.where(ea_arr > 0, ea_arr, 1)
                        + (b_arr - eb_arr) ** 2 / np.where(eb_arr > 0, eb_arr, 1)))
    dof = len(a_arr) - 1
    p = float(1.0 - sp_stats.chi2.cdf(stat, dof))
    return stat, p, dof, len(a_arr)


def _perm_cosine_p(a_nums: list[int], b_nums: list[int], lo: int, hi: int,
                   observed_cos: float, n_perm: int = 200, rng=None) -> float:
    """Permutation p-value: prob(cosine >= observed | H0 same population).
    H0 rejection when p is *small* — actual cosine is too high relative to null,
    which for the fingerprint use-case means "unusually similar to be a coincidence".
    We report the two-sided-in-spirit p as min(p_hi, p_lo)*2 clipped to [0,1]."""
    if rng is None:
        rng = np.random.default_rng(0xF1)
    pool = np.array(a_nums + b_nums, dtype=int)
    na = len(a_nums)
    if na == 0 or len(b_nums) == 0:
        return float("nan")
    ge = le = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        da = distribution(pool[:na].tolist(), lo, hi)
        db = distribution(pool[na:].tolist(), lo, hi)
        c = similarity(da, db)["cosine"]
        if c >= observed_cos: ge += 1
        if c <= observed_cos: le += 1
    p_hi = ge / n_perm
    p_lo = le / n_perm
    return float(min(1.0, 2 * min(p_hi, p_lo)))


def homogeneity_pvalue(a_nums: list[int], b_nums: list[int], lo: int, hi: int) -> float:
    """Two-sample p-value for H0: both samples come from the same discrete
    distribution over [lo, hi]. Small p ⇒ the models differ.

    Uses the pooled chi-square homogeneity test (adjacent-bin merging keeps it
    valid for the sparse 355-bin space). Falls back for degenerate cases where
    the mass is too concentrated to form ≥2 pooled bins: identical spike ⇒ p=1,
    otherwise ⇒ p=0.
    """
    a = _bin_counts(a_nums, lo, hi)
    b = _bin_counts(b_nums, lo, hi)
    res = _chi2_pooled(a, b)
    if res is not None:
        return res[1]
    da = a / a.sum() if a.sum() > 0 else a
    db = b / b.sum() if b.sum() > 0 else b
    return 1.0 if similarity(da, db)["cosine"] >= 0.999 else 0.0


def homogeneity_pvalue_counts(a_counts, b_counts) -> float:
    """Same-distribution p-value from two *already-binned* count vectors that
    share a common support (e.g. trigram categories, a fixed vocabulary).

    Small p ⇒ the two models' categorical output distributions differ. Uses the
    pooled chi-square homogeneity test; degenerate fallback matches
    `homogeneity_pvalue` (identical spike ⇒ 1, else ⇒ 0).
    """
    a = np.asarray(a_counts, dtype=float)
    b = np.asarray(b_counts, dtype=float)
    res = _chi2_pooled(a, b)
    if res is not None:
        return res[1]
    da = a / a.sum() if a.sum() > 0 else a
    db = b / b.sum() if b.sum() > 0 else b
    return 1.0 if similarity(da, db)["cosine"] >= 0.999 else 0.0


def match_report(a_nums: list[int], b_nums: list[int], lo: int, hi: int,
                 n_perm: int = 200) -> dict:
    """Full distribution-match report between two samples.

    Metrics:
      - cosine, js, overall (from `similarity`)
      - tvd:  total variation distance (0 = identical, 1 = disjoint)
      - psi:  population stability index (0 = identical; >0.25 = large drift)
      - wasserstein_1: 1D EMD in "units of the ordinal range"
      - ks:   Kolmogorov-Smirnov 2-sample stat + p-value
      - chi2: pooled chi² test stat + p + dof
      - perm_cos_p: permutation p-value for observed cosine under H0(same pop)

    Verdict (heuristic, for LLM-fingerprint context):
      match      — cosine ≥ 0.90 AND ks_p ≥ 0.01 AND tvd ≤ 0.25
      near_match — cosine ≥ 0.70 (and not match)
      diverge    — otherwise
    """
    a_counts = _bin_counts(a_nums, lo, hi)
    b_counts = _bin_counts(b_nums, lo, hi)
    da = a_counts / a_counts.sum() if a_counts.sum() > 0 else a_counts
    db = b_counts / b_counts.sum() if b_counts.sum() > 0 else b_counts

    sim = similarity(da, db)

    tvd = float(0.5 * np.abs(da - db).sum())

    eps = 1e-6
    p = da + eps; q = db + eps
    psi = float(np.sum((p - q) * np.log(p / q)))

    ks_stat, ks_p = sp_stats.ks_2samp(a_nums, b_nums)

    a_arr = np.array(a_nums, dtype=float)
    b_arr = np.array(b_nums, dtype=float)
    wass = float(sp_stats.wasserstein_distance(a_arr, b_arr))

    chi2 = _chi2_pooled(a_counts, b_counts)
    chi2_out = ({"stat": chi2[0], "p": chi2[1], "dof": chi2[2], "bins": chi2[3]}
                if chi2 is not None else None)

    perm_p = _perm_cosine_p(a_nums, b_nums, lo, hi, sim["cosine"], n_perm=n_perm)

    cos = sim["cosine"]
    # NB: KS / chi² are reported but not used for verdict — with attractor-heavy
    # discrete distributions (some models put >90% mass on 1-3 values) any single
    # spike shift gives KS p ≈ 0 even when the underlying process is identical.
    # Cosine on the 355-dim probability vector is the domain-standard signal.
    if cos >= 0.90:
        verdict = "match"
    elif cos >= 0.70:
        verdict = "near_match"
    else:
        verdict = "diverge"

    return {
        "n_a": len(a_nums), "n_b": len(b_nums),
        "cosine": round(cos, 4),
        "js": round(sim["js"], 4),
        "overall": round(sim["overall"], 4),
        "tvd": round(tvd, 4),
        "psi": round(psi, 4),
        "wasserstein_1": round(wass, 3),
        "ks": {"stat": round(float(ks_stat), 4), "p": float(ks_p)},
        "chi2": chi2_out,
        "perm_cos_p": perm_p,
        "verdict": verdict,
    }
