"""Analyze 'again' probe v2: stability + ordering fingerprint.

Adds over v1:
  - mean +/- std across chains (does the effect hold run-to-run?)
  - self-consistency: mean pairwise Kendall tau of a model's first-cycle ordering
    across its own chains (high => memorized canonical shuffle; low => re-shuffles)
  - cycle-consistency: tau(cycle1 order, cycle2 order) within a chain
  - cross-model ordering similarity (consensus order) -> nearest neighbor = lineage
"""
import json, glob, statistics as st
from pathlib import Path
from itertools import combinations
from scipy.stats import kendalltau
import numpy as np

OUT = Path(__file__).resolve().parent.parent.parent / "data" / "again"

def iid_expected_novelty(lo, hi, turns):
    N = hi - lo + 1
    return sum(((N - 1) / N) ** t for t in range(turns)) / turns

def chain_stats(picks):
    from collections import Counter
    seen, novel, rep = set(), 0, 0
    valid = [p for p in picks if p is not None]
    for i, p in enumerate(picks):
        if p is None: continue
        if p not in seen: novel += 1
        seen.add(p)
        if i > 0 and picks[i-1] is not None and p == picks[i-1]: rep += 1
    n = len(valid)
    lock = max(Counter(valid).values())/n if n else 0.0
    return dict(novelty=novel/n if n else 0.0, imm=rep/(n-1) if n>1 else 0.0, lock=lock)

def first_cycle_order(picks, lo, hi):
    """position (0-based) of first occurrence of each value; returns dict v->pos."""
    pos = {}
    for i, p in enumerate(picks):
        if p is not None and lo <= p <= hi and p not in pos:
            pos[p] = i
    return pos

def order_tau(a, b):
    """Kendall tau between two value->pos dicts over their shared values."""
    common = sorted(set(a) & set(b))
    if len(common) < 3: return None
    ta, _ = kendalltau([a[v] for v in common], [b[v] for v in common])
    return ta

rows = []
for f in sorted(glob.glob(str(OUT / "*.jsonl"))):
    for line in open(f):
        rows.append(json.loads(line))
by = {}
for r in rows:
    by.setdefault((r["model"], r["tag"]), []).append(r)

for tag in ["small", "wide"]:
    sample = next((rs for (m,t),rs in by.items() if t==tag), None)
    if not sample: continue
    lo, hi, turns = sample[0]["lo"], sample[0]["hi"], len(sample[0]["picks"])
    eiid = iid_expected_novelty(lo, hi, turns)
    print(f"\n=== {tag} (range {lo}-{hi}, {turns} turns, iid_exp_novelty={eiid:.2f}) ===")
    print(f"{'model':22s} {'novelty(mean±std)':>18s} {'seq':>6s} {'lock':>5s} {'self-τ':>7s} {'cyc-τ':>6s}")
    for (model, t), rs in sorted(by.items()):
        if t != tag: continue
        cs = [chain_stats(r["picks"]) for r in rs]
        nov = [c["novelty"] for c in cs]
        seq = st.mean(nov) - eiid
        lock = st.mean(c["lock"] for c in cs)
        orders = [first_cycle_order(r["picks"], lo, hi) for r in rs]
        selft = [t_ for a,b in combinations(orders,2) if (t_:=order_tau(a,b)) is not None]
        selft = st.mean(selft) if selft else float("nan")
        # cycle consistency: order of turns[0:span] vs turns[span:2span], span=hi-lo+1
        span = hi - lo + 1
        cyc = []
        for r in rs:
            o1 = first_cycle_order(r["picks"][:span], lo, hi)
            o2 = first_cycle_order(r["picks"][span:2*span], lo, hi)
            tt = order_tau(o1, o2)
            if tt is not None: cyc.append(tt)
        cyc = st.mean(cyc) if cyc else float("nan")
        print(f"{model:22s}  {st.mean(nov):.2f}±{st.pstdev(nov):.2f}      {seq:+.2f}  {lock:.2f}  {selft:6.2f}  {cyc:5.2f}")

# cross-model lineage: consensus ordering (mean first-occ position per value), small range
print("\n=== cross-model ordering similarity (small range consensus) — top-2 nearest ===")
cons = {}
for (model, t), rs in by.items():
    if t != "small": continue
    lo, hi = rs[0]["lo"], rs[0]["hi"]
    acc = {}
    for r in rs:
        o = first_cycle_order(r["picks"], lo, hi)
        for v, p in o.items():
            acc.setdefault(v, []).append(p)
    cons[model] = {v: st.mean(ps) for v, ps in acc.items() if len(ps) >= 3}
models = sorted(cons)
for m in models:
    sims = []
    for m2 in models:
        if m2 == m: continue
        tt = order_tau(cons[m], cons[m2])
        if tt is not None: sims.append((tt, m2))
    sims.sort(reverse=True)
    nn = ",  ".join(f"{m2}(τ={tt:+.2f})" for tt, m2 in sims[:2])
    print(f"  {m:22s} -> {nn}")
