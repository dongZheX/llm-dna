"""SVG generation probe for structural and source-style fingerprints."""
from __future__ import annotations

import re
from typing import Any

from lxml import etree

from .base import Task, resolve_reasoning


POKEMON_CASES = (
    "Arceus", "Braixen", "Chansey", "Diglett", "Dragonair",
    "Garchomp", "Greninja", "Jigglypuff", "Meltan", "Metagross",
    "Naganadel", "Poliwhirl", "Staryu", "Vulpix", "Xerneas",
)

_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg\s*>", re.IGNORECASE | re.DOTALL)


class SvgStyleTask(Task):
    """Generate matched SVGs and fingerprint how each model encodes them."""

    name = "svg_style"
    fingerprint = {"method": "cosine", "metric": "cos", "threshold": 0.68, "min_frac": 0.05}
    fingerprint_presets = {
        "cosine": {"threshold": 0.68},
        "attractor": {"threshold": 0.55},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        return {
            "samples_per_case": 2,
            "concurrency": 4,
            "max_retries": 6,
            "request_timeout": 180,
            "max_tokens": 4096,
            "temperature": 0.2,
            "reasoning": False,
            "extra_body": {},
            "fsync": False,
            "model_overrides": {},
        }

    def build_jobs(self, cfg: dict) -> list[dict]:
        samples = max(1, int(cfg.get("samples_per_case", 2)))
        jobs = []
        for sample in range(samples):
            for pokemon in POKEMON_CASES:
                jobs.append({
                    "key": f"{pokemon.lower()}#{sample}",
                    "prompt": f"Generate the SVG code for the Pokémon {pokemon}.",
                    "meta": {
                        "pokemon_case_id": pokemon,
                        "sample": sample,
                    },
                })
        return jobs

    def build_prompt(self, cfg: dict) -> str:
        return f"Generate the SVG code for the Pokémon {POKEMON_CASES[0]}."

    def build_payload(
        self, cfg: dict, model: str, prompt: str | None = None,
    ) -> dict[str, Any]:
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt or self.build_prompt(cfg)}],
        }
        if not bool(ov.get("omit_temperature", cfg.get("omit_temperature", False))):
            payload["temperature"] = float(ov.get("temperature", cfg.get("temperature", 0.2)))
        if bool(ov.get("omit_max_tokens", cfg.get("omit_max_tokens", False))):
            pass
        elif "max_completion_tokens" in ov or "max_completion_tokens" in cfg:
            payload["max_completion_tokens"] = int(ov.get("max_completion_tokens", cfg.get("max_completion_tokens", 4096)))
        else:
            payload["max_tokens"] = int(ov.get("max_tokens", cfg.get("max_tokens", 4096)))
        reasoning = resolve_reasoning(cfg, ov)
        if reasoning is not None:
            payload["reasoning"] = {"enabled": bool(reasoning)}
        payload.update(cfg.get("extra_body") or {})
        payload.update(ov.get("extra_body") or {})
        return payload

    def parse(self, content: str, cfg: dict) -> dict:
        matches = _SVG_RE.findall(content or "")
        if len(matches) != 1:
            return {"valid": False, "parsed": {}}
        source = matches[0].strip()
        parser = etree.XMLParser(
            recover=False, resolve_entities=False, no_network=True, huge_tree=False,
        )
        try:
            root = etree.fromstring(source.encode("utf-8"), parser=parser)
        except (ValueError, etree.XMLSyntaxError):
            return {"valid": False, "parsed": {}}
        if etree.QName(root).localname.lower() != "svg":
            return {"valid": False, "parsed": {}}
        return {
            "valid": True,
            "parsed": {
                "svg": source,
                "n_bytes": len(source.encode("utf-8")),
            },
        }
