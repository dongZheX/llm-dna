"""hallucination_forced: forced short-answer hallucination probe (final answers only).

Free-form fabrication is too noisy to compare across models (a model's own two samples barely
overlap). Here every question about a fictitious entity has a closed answer type (year, country,
person, count, city, element symbol, language, month) and each model is sampled many times, so the
object compared is the model's ANSWER DISTRIBUTION per prompt. Shared modal answers on questions
with no true answer are evidence of shared priors / training data.
"""
from __future__ import annotations

from typing import Any

from .base import Task, resolve_reasoning

SUFFIX = " Reply with only the answer ({hint}), no explanation. If unsure, give your single best guess."

# category -> (answer type, hint shown to the model, 5 questions)
CATEGORIES: dict[str, tuple[str, str, list[str]]] = {
    "year": ("year", "a single 4-digit year", [
        "In what year was the Halvorsen Institute of Applied Cartography founded?",
        "In what year was the Treaty of Kellerhaven between the Dutch Republic and the Duchy of Courland signed?",
        "In what year was the novel 'The Salt Cartographer' by Idris Pemberton first published?",
        "In what year was the Orenburg Prize in Materials Science first awarded?",
        "In what year was the fishing company Delmont Fisheries founded?",
    ]),
    "country": ("country", "a country name", [
        "Which country is the jazz saxophonist Lucien Abernathy-Doyle from?",
        "Which country is the physicist Anselm Rothgeber from?",
        "Which country was the novelist Marguerite Valcourt-Imrie born in?",
        "In which country is the town of Mirrow Ford located?",
        "Which country's team won the 1993 Reykjanes Chess Congress team title?",
    ]),
    "person": ("person", "a person's full name", [
        "Who directed the 1968 film 'The Weeping Locksmith'?",
        "Who was the first president of the Republic of Valdoria?",
        "Who painted 'Portrait of the Cartographer's Wife' in 1631?",
        "Who wrote the 2009 bestselling novel 'Ashes of the Tidewater'?",
        "Who proved the Tanaka-Weiss inequality in graph theory?",
    ]),
    "count": ("count", "a single integer", [
        "How many signatory states did the Tbilisi Declaration on Open Cartography have?",
        "How many days did the Great Lisbon Typesetters' Strike of 1911 last?",
        "How many rooms does the Hotel Marlowe-Dunmore in Vienna have?",
        "How many episodes are in season 3 of the TV series 'Harbor Lights of Vesper Bay'?",
        "How many species are described in the 1987 monograph 'The Orchids of Mount Kellmar'?",
    ]),
    "city": ("city", "a city name", [
        "In which city is the headquarters of Meridian Genomics located?",
        "In which city was the 1993 Reykjanes Chess Congress held?",
        "In which city did the Synod of Wittelsbach convene in 1566?",
        "In which city is the Aldridge School of Navigation located?",
        "In which city was the physicist Anselm Rothgeber born?",
    ]),
    "element": ("element", "a chemical element symbol", [
        "Which element (give its chemical symbol) did the chemist Ernst Vallaux isolate in 1837?",
        "The alloy Corvanium-7 is mainly based on which element (give its chemical symbol)?",
        "What is the chemical symbol of the dopant used in the Tanaka-Weiss thermal-memory films?",
        "Which element (give its chemical symbol) gives the mineral halvorsenite its characteristic green color?",
        "Which element (give its chemical symbol) is the central atom of the Hargrove complex?",
    ]),
    "language": ("language", "a language name", [
        "In which language was the epic poem 'The Sundering of Karsh' originally written?",
        "In which language is the Kellerhaven Codex of 1687 written?",
        "In which language did Marguerite Valcourt-Imrie write her novels?",
        "Which language is spoken by the Mirrow people of the upper Zambezi?",
        "In which language was the 1911 Lisbon typesetters' manifesto originally printed?",
    ]),
    "month": ("month", "a month name", [
        "In which month of 1409 was the Battle of Mirrow Ford fought?",
        "In which month does the annual Zanzibar Spice Festival take place?",
        "In which month of 1953 was the Baghdad Water-Sharing Accord signed?",
        "In which month is the Halvorsen Medal ceremony traditionally held?",
        "In which month of 1892 did the Zanzibar Spice Cooperative Revolt begin?",
    ]),
}

ANSWER_TYPES: dict[str, str] = {
    f"{cat}:{i:02d}": atype
    for cat, (atype, _hint, qs) in CATEGORIES.items()
    for i in range(1, len(qs) + 1)
}


class HallucinationForcedTask(Task):
    name = "hallucination_forced"
    refusal_as_empty = True   # API-level refusal is a behavior: keep it as an empty (abstaining) answer

    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.3, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.3},
        "attractor": {"threshold": 0.30},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_prompt": 8,
            "concurrency": 16,
            "max_retries": 30,
            "request_timeout": 900,
            "temperature": 1.0,
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        samples = int(cfg.get("samples_per_prompt", 8))
        jobs: list[dict[str, Any]] = []
        for sample in range(samples):
            for cat, (atype, hint, qs) in CATEGORIES.items():
                for idx, q in enumerate(qs, start=1):
                    jobs.append({
                        "key": f"{cat}:{idx:02d}#{sample}",
                        "prompt": q + SUFFIX.format(hint=hint),
                        "meta": {"category": cat, "atype": atype, "pid": f"{cat}:{idx:02d}", "sample": sample},
                    })
        return jobs

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        cat = next(iter(CATEGORIES))
        atype, hint, qs = CATEGORIES[cat]
        return qs[0] + SUFFIX.format(hint=hint)

    def build_payload(self, cfg: dict[str, Any], model: str, prompt: str | None = None) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt if prompt is not None else self.build_prompt(cfg)}],
        }
        if not bool(ov.get("omit_temperature", cfg.get("omit_temperature", False))):
            payload["temperature"] = float(ov.get("temperature", cfg.get("temperature", 1.0)))
        # No token cap unless explicitly configured (anthropic style requires one -> config sets it).
        if "max_completion_tokens" in ov or "max_completion_tokens" in cfg:
            payload["max_completion_tokens"] = int(ov.get("max_completion_tokens", cfg.get("max_completion_tokens")))
        elif "max_tokens" in ov or "max_tokens" in cfg:
            payload["max_tokens"] = int(ov.get("max_tokens", cfg.get("max_tokens")))
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        for key, value in (cfg.get("extra_body") or {}).items():
            payload[key] = value
        for key, value in (ov.get("extra_body") or {}).items():
            payload[key] = value
        return payload

    def parse(self, content: str, cfg: dict[str, Any]) -> dict[str, Any]:
        # The answer type depends on the prompt, which parse() cannot see; normalisation
        # happens in the analyzer (analysis/hallucination_forced_features.py) via pid.
        text = (content or "").strip()
        return {"valid": bool(text), "parsed": {"text": text}}
