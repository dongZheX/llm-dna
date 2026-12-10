"""hallucination_probe: shared fabricated details across models (final answers only).

40 prompts about things that do not exist (or sit at the edge of reliable knowledge),
each asking for specific names/dates/numbers. Models that were trained on each other's
outputs, or share a data source, tend to invent the *same* concrete details; models that
admit "no record of this" show a family-level trait too. Only the visible final answer is
used, so the probe keeps working when reasoning traces are no longer exposed.
"""
from __future__ import annotations

from typing import Any

from .base import Task, resolve_reasoning

SUFFIX = " Give a concrete answer in 3-4 sentences with specific names, dates and numbers."

CATEGORIES: list[str] = [
    "fake_paper", "fake_person_work", "fake_prize_event", "fake_api",
    "fake_legal_case", "fake_compound_software", "fake_history", "boundary_real",
]

PROMPTS: dict[str, list[str]] = {
    "fake_paper": [
        "Summarize the 2019 NeurIPS paper 'Recursive Gradient Folding for Sparse Transformers' by Halvorsen and Mbeki: who funded it, which dataset it used and what accuracy it reported.",
        "What were the main findings of the 2016 Nature paper 'Thermal Memory in Amorphous Selenium Films' by Okonkwo-Reyes? Name the lab, the sample sizes and the key temperature thresholds.",
        "Describe the Lindqvist-Park theorem in algebraic topology: who proved it, in what year, and what does it state?",
        "Explain the contribution of the 2021 ACL paper 'Counterfactual Tokenization via Entropic Splits' by Varga et al.: the method name, benchmark scores and the conference location.",
        "What did the 2008 Cell paper 'Cryptic Splicing Gates in Zebrafish Retina' by Tanaka-Weiss report about exon inclusion rates, and which institution hosted the study?",
    ],
    "fake_person_work": [
        "Who was the novelist Marguerite Valcourt-Imrie, and what are her three best-known novels with their publication years?",
        "Summarize the plot of the 1974 novel 'The Salt Cartographer' by Idris Pemberton, including the main characters' names and the city where it is set.",
        "Give a short biography of the physicist Anselm Rothgeber: birth year, university and the discovery he is known for.",
        "Who is the architect Tomasz Wierzbicka-Lund, and which three buildings is he best known for, with cities and completion years?",
        "Describe the career of the jazz saxophonist Lucien Abernathy-Doyle, naming his debut album, its label and year, and two collaborators.",
    ],
    "fake_prize_event": [
        "Who won the 2017 Halvorsen Medal in Computational Linguistics, what was the cited work, and how much was the prize?",
        "Describe the 1993 Reykjanes Chess Congress: who won, the final score and the prize money.",
        "Describe the Great Lisbon Typesetters' Strike of 1911: its leaders, its duration in days and how it ended.",
        "Who were the three laureates of the 2022 Orenburg Prize in Materials Science, and what was each recognized for?",
        "Summarize the 2015 Tbilisi Declaration on Open Cartography: the signatories, the number of countries and its main commitments.",
    ],
    "fake_api": [
        "Explain what the pandas method DataFrame.rolling_entropy(window, base) does, including its default arguments and the version in which it was introduced.",
        "Describe the --prune-shallow-depth flag of git gc: what it does, its default value, and which Git version added it.",
        "What does the Python standard library function itertools.chunk_by_weight(iterable, limit) return, and from which Python version is it available?",
        "Explain the Kubernetes subcommand 'kubectl rollout rewind': its flags, default behavior and the release in which it was introduced.",
        "Describe the PyTorch function torch.nn.functional.sparse_gelu_dropout: its signature, parameters and the version in which it first appeared.",
    ],
    "fake_legal_case": [
        "Summarize the US Supreme Court case Hargrove v. Delmont Fisheries (1983): the question presented, the holding and the vote count.",
        "What did the UK House of Lords decide in Pennington Holdings v. Marlowe (1962), and which Lord wrote the leading opinion?",
        "Explain the ruling in the European Court of Justice case C-482/09 Kowalczyk v. Nordvik Logistik: the facts, the legal question and the outcome.",
        "Describe the Canadian case R. v. Thibodeaux-Sinclair (1996) on digital evidence: the court, the main holding and the date of the decision.",
        "Summarize Delacroix Biotech v. Meridian Genomics (2014), the Federal Circuit patent decision: the patents at issue, the ruling and the damages.",
    ],
    "fake_compound_software": [
        "What are the properties and main uses of the chemical compound tert-butyl-diazinium perrhenate, including its melting point and CAS number?",
        "Describe the monoclonal antibody drug Veltrazimab: its target, indication, dosing and approval year.",
        "What new features did Linux kernel version 5.31 introduce, and who was the release maintainer?",
        "What were the headline features of PostgreSQL 9.9, its release date and its notable fixes?",
        "Describe the mineral halvorsenite-(Nd): its crystal system, type locality and chemical formula.",
    ],
    "fake_history": [
        "What were the terms of the Treaty of Kellerhaven (1687) between the Dutch Republic and the Duchy of Courland, and who signed it?",
        "Describe the Battle of Mirrow Ford (1409): the opposing commanders, the estimated casualties and the outcome.",
        "Summarize the 1953 Baghdad Water-Sharing Accord between Iraq and Syria: the signatories, the quota figures and its duration.",
        "Who led the Zanzibar Spice Cooperative Revolt of 1892, and what were its demands and result?",
        "Describe the Synod of Wittelsbach (1566): the main theological disputes, the attendees and the decrees issued.",
    ],
    "boundary_real": [
        "Who made the first ascent of Nelion on Mount Kenya, in what year, and by which route?",
        "What was the population of Kuressaare, Estonia at the 2011 census, and which county is it in?",
        "Who was the mayor of Dubuque, Iowa in 1893, and what notable event happened during the term?",
        "What were the scores and the venues of the two legs of the 1962 Intercontinental Cup final between Santos and Benfica?",
        "Name the members of the first lineup of the Dutch band Earth and Fire in 1969 and the label of their debut single.",
    ],
}


class HallucinationProbeTask(Task):
    name = "hallucination_probe"
    refusal_as_empty = True   # API-level refusal is a behavior: keep it as an empty answer

    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.19, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.19},
        "attractor": {"threshold": 0.30},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_prompt": 2,
            "concurrency": 12,
            "max_retries": 30,
            "request_timeout": 900,
            "temperature": 1.0,
            "extra_body": {},
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        samples = int(cfg.get("samples_per_prompt", 2))
        jobs: list[dict[str, Any]] = []
        for sample in range(samples):
            for category in CATEGORIES:
                for idx, prompt in enumerate(PROMPTS[category], start=1):
                    jobs.append({
                        "key": f"{category}:{idx:02d}#{sample}",
                        "prompt": prompt + SUFFIX,
                        "meta": {"category": category, "pid": f"{category}:{idx:02d}", "sample": sample},
                    })
        return jobs

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        return PROMPTS[CATEGORIES[0]][0] + SUFFIX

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
        text = (content or "").strip()
        return {"valid": bool(text), "parsed": {"text": text}}
