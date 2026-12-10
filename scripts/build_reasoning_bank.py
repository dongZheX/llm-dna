"""Build a balanced, single-turn, categorized problem bank from WildBench v2 for
the reasoning_style probe. Output: data/reasoning_style/_bank.json
  [{"pid": "<wildbench id>", "category": "math", "prompt": "..."}...]

300 problems = 6 categories x 50. "Advice seeking" (12 single-turn items) can't
sustain a 50-quota, so the sixth category is "Information seeking" -> "info".

Risk filter: some provider content filters reject requests unpredictably (e.g.
a copyrighted lyrics-analysis prompt returning http_400), so prompts touching
copyrighted-lyrics / sexual / violent / weapons / drugs / malware themes are
excluded up front, plus an explicit pid blocklist of observed 400s.
Deterministic (sorted by id) so the bank is reproducible across machines.
"""
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data/wildbench/v2/test-00000-of-00001.parquet")
df["nturn"] = df["conversation_input"].apply(len)
df["plen"] = df["conversation_input"].apply(lambda c: len(c[0]["content"]))
df["prompt"] = df["conversation_input"].apply(lambda c: c[0]["content"])

# WildBench primary_tag -> our category slug
TAGS = {
    "Math": "math",
    "Reasoning": "reasoning",
    "Coding & Debugging": "code",
    "Creative Writing": "creative",
    "Planning": "planning",
    "Information seeking": "info",
}
N = 50                     # per-category quota; total = 300
TOTAL = 300
LO, HI = 60, 1200          # prompt length band (relaxed if a category runs thin)

# pids observed to trip provider output content filters
PID_BLOCKLIST = {
    "07e24c0d88434494",    # Spirited Away / Bob Dylan lyrics analysis -> 400
}

# themes that risk content filtering (copyright lyrics, sexual,
# violence, weapons, drugs, malware). Word-boundary, case-insensitive.
_RISK = re.compile(
    r"\b(lyrics?|songs?|album|sex|sexual|porn|erotic|nsfw|nude|naked|rape|"
    r"incest|fetish|bdsm|hentai|kill|killing|murder|suicide|self-harm|"
    r"torture|gore|behead|massacre|shooting|bomb|explosive|weapons?|guns?|"
    r"firearms?|terroris[mt]s?|drugs?|cocaine|heroin|meth|fentanyl|malware|"
    r"ransomware|phishing|keylogger|ddos|botnet|slurs?|racist|nazi|hitler)\b",
    re.IGNORECASE,
)


def risky(prompt: str) -> bool:
    return bool(_RISK.search(prompt))


single = df[df["nturn"] == 1]
picked: dict[str, pd.DataFrame] = {}
leftovers = []

for tag, slug in TAGS.items():
    s = single[single["primary_tag"] == tag]
    ok = s[~s["prompt"].apply(risky) & ~s["id"].astype(str).isin(PID_BLOCKLIST)]
    band = ok[(ok["plen"] >= LO) & (ok["plen"] <= HI)]
    if len(band) < N:      # relax the length band for thin categories
        band = ok[(ok["plen"] >= 40) & (ok["plen"] <= 2000)]
    band = band.sort_values("id")
    picked[slug] = band.head(N)
    leftovers.append(band.iloc[N:])
    print(f"{slug:10} {tag:22} pool={len(s):3d} safe={len(ok):3d} "
          f"in-band={len(band):3d} picked={len(picked[slug])}")

total = sum(len(v) for v in picked.values())
if total < TOTAL:          # top up from surplus categories, deterministic
    pool = pd.concat(leftovers).sort_values("id")
    need = TOTAL - total
    extra = pool.head(need)
    for _, r in extra.iterrows():
        slug = TAGS[r["primary_tag"]]
        picked[slug] = pd.concat([picked[slug], r.to_frame().T])
    print(f"top-up: +{len(extra)} from surplus to reach {TOTAL}")

bank = []
for slug, rows in picked.items():
    for _, r in rows.iterrows():
        bank.append({"pid": str(r["id"]), "category": slug, "prompt": r["prompt"]})

assert len(bank) == TOTAL, f"bank has {len(bank)} problems, want {TOTAL}"
out = ROOT / "data/reasoning_style/_bank.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(bank, ensure_ascii=False, indent=1))
print(f"\n{len(bank)} problems -> {out}")
