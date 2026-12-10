"""Task ABC: probe definition (prompt / payload / parse)."""
from __future__ import annotations

from typing import Any


class Task:
    """A probe task. Subclasses define prompt, request payload, and response parser."""

    name: str = ""

    # --- fingerprint defaults + per-method presets (single source of truth) #
    # Every fingerprint can be read three ways and clustered three ways. Two
    # independent choices, tuned by two orthogonal metrics:
    #   metric   heatmap display value : "cos" | "js" | "attr"
    #            → picked by family-AUC (threshold-free ranking power; metric_eval)
    #   method   clustering algorithm  : "cosine" | "chi2" | "attractor"
    #            → picked by a vendor-ARI threshold sweep (penalizes over-merging)
    # These need NOT agree: family-AUC often favors 1−JS as the sharpest *ranking*
    # metric, while clustering runs on cosine/attractor. So `metric` (what heatmap
    # to show by default) and `method` (how to form families) are decoupled.
    #   threshold cut for `method`     : cosine sim / attractor overlap
    #   min_frac  attractor-only support floor (ignored by cosine/chi2)
    # `fingerprint` is the recommended DEFAULT loaded on task switch. All three
    # metrics and all three methods stay selectable in the monitor; switching
    # method auto-fills that method's tuned param from `fingerprint_presets`.
    # Scale note: thresholds are NOT scale-invariant across tasks — a transform
    # (e.g. story_style's lift) compresses the cosine range, so each task tunes
    # its own cut. Subclasses override both attrs with their tuned values.
    fingerprint: dict[str, Any] = {
        "method": "cosine",
        "metric": "cos",
        "threshold": 0.90,
        "min_frac": 0.05,
    }

    # Per clustering-method tuned operating point (vendor-ARI optimum). The
    # monitor reads this to auto-fill the threshold/alpha when the user flips the
    # method selector. Keys: "cosine"/"attractor" -> {"threshold"}, "chi2" ->
    # {"alpha"}. chi2 is offered but near-random on this data (kept for parity).
    fingerprint_presets: dict[str, dict[str, float]] = {
        "cosine": {"threshold": 0.90},
        "attractor": {"threshold": 0.55},
        "chi2": {"alpha": 0.05},
    }

    def default_config(self) -> dict[str, Any]:
        """Default per-task config; user yaml `tasks.<name>` is merged on top."""
        return {}

    def build_jobs(self, cfg: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Banked probes (a fixed set of distinct prompts) return one dict per call:
          {"key": <stable str>, "prompt": <str>, "meta": {<merged into record>}}
        `key` drives per-item resume; `meta` (e.g. pid/category/sample) is merged
        into the record. Classic single-fixed-prompt tasks return None (default),
        keeping the count-based collection loop.
        """
        return None

    def build_prompt(self, cfg: dict[str, Any]) -> str:
        raise NotImplementedError

    def build_payload(self, cfg: dict[str, Any], model: str,
                      prompt: str | None = None) -> dict[str, Any]:
        """Chat-completions payload minus provider-level headers.

        `prompt` (banked tasks) overrides `build_prompt`. Honors
        `cfg['model_overrides'][model]` for per-model tweaks:
          - max_tokens
          - reasoning: bool | None  (None = omit reasoning field)
        """
        raise NotImplementedError

    def parse(self, content: str, cfg: dict[str, Any]) -> dict[str, Any]:
        """Return {'valid': bool, 'parsed': {...}}. `content` is stripped message content."""
        raise NotImplementedError

    async def postprocess(self, session, store, spec, cfg: dict[str, Any]) -> None:
        """Optional pipeline step run once after a model's banked collection finishes,
        inside the shared aiohttp session (e.g. reasoning_style extracts thinking
        traces from raw responses and recomputes `valid`). Default no-op
        so classic tasks have no manual blocking step. `session` is the live
        aiohttp.ClientSession; `spec` the ModelSpec just collected."""
        return None

    def request_meta(self, cfg: dict[str, Any], model: str, prompt: str) -> dict[str, Any]:
        """Snapshot of request-level knobs for reproducibility (stored in DB)."""
        ov = (cfg.get("model_overrides") or {}).get(model, {})
        return {
            "prompt": prompt,
            "temperature": cfg.get("temperature", 1.0),
            "max_tokens": ov.get("max_tokens", cfg.get("max_tokens", 32)),
            "reasoning": resolve_reasoning(cfg, ov),
        }


def resolve_reasoning(cfg: dict, ov: dict) -> bool | None:
    """Resolve reasoning toggle: per-model override > task cfg.

    Accepts either `reasoning` (True/False/None) or legacy `reasoning_disabled` (True/False).
    Returns:
      True  -> send `reasoning: {"enabled": True}`
      False -> send `reasoning: {"enabled": False}`
      None  -> omit reasoning field (use provider default)
    """
    for src in (ov, cfg):
        if "reasoning" in src:
            v = src["reasoning"]
            if v is None:
                return None
            return bool(v)
        if "reasoning_disabled" in src:
            # legacy: True -> disable, False -> omit (matches original run.py behavior)
            return False if src["reasoning_disabled"] else None
    return None
