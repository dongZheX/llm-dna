"""Config: one YAML per model under configs/.

Each file only describes HOW TO REACH one model — connection info under an
`endpoint:` block (base_url / api_key / style / source) plus `name` / `model_id`.
Experiment/task params (range, samples_per_model, concurrency, timeout,
temperature, ...) do NOT live here: they come from the task's code defaults
(ai_fingerprint/tasks/*) and can be tweaked at run time via CLI flags
(--samples / --concurrency). A model may still carry an optional `overrides:`
block for the rare model-specific request tweak (e.g. grok needs reasoning=true).

A loaded model is a `ModelEntry(spec, task, task_cfg)`.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from .api.spec import ModelSpec
from .tasks import TASKS, get_task


@dataclass
class ModelEntry:
    spec: ModelSpec
    task: str
    task_cfg: dict
    overrides: dict = None  # raw per-model `overrides:` block (kept for --task re-targeting)


def _ignored(stem: str) -> bool:
    return stem.startswith("_") or stem.startswith(".") or stem == "example"


def load_one(path: str | Path) -> ModelEntry:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: 顶层必须是 mapping")

    raw.setdefault("name", path.stem)
    task_name = str(raw.get("task") or "random_number")

    spec = ModelSpec.from_dict(raw, {})

    task_cfg: dict = deepcopy(get_task(task_name).default_config()) if task_name in TASKS else {}
    overrides = raw.get("overrides") or {}
    task_cfg.update(overrides)
    return ModelEntry(spec=spec, task=task_name, task_cfg=task_cfg, overrides=deepcopy(overrides))


def load_configs(configs_dir: str | Path, only: list[str] | None = None) -> list[ModelEntry]:
    """Scan configs_dir/*.yaml (non-recursive). `only` filters by model name."""
    configs_dir = Path(configs_dir)
    if not configs_dir.exists():
        sys.exit(f"✗ 配置目录不存在: {configs_dir}")

    entries: list[ModelEntry] = []
    seen: dict[str, str] = {}
    for p in sorted(configs_dir.glob("*.yaml")):
        if _ignored(p.stem):
            continue
        try:
            e = load_one(p)
        except Exception as ex:
            sys.exit(f"✗ 解析 {p.name} 失败: {ex}")
        if e.spec.name in seen:
            sys.exit(f"✗ 模型名重复: {e.spec.name!r} ({p.name} 与 {seen[e.spec.name]})")
        seen[e.spec.name] = p.name
        entries.append(e)

    if not entries:
        sys.exit(f"✗ {configs_dir} 下没有可用的模型 yaml")

    if only:
        keep = set(only)
        entries = [e for e in entries if e.spec.name in keep]
        missing = keep - {e.spec.name for e in entries}
        if missing:
            sys.exit(f"✗ 未知模型: {sorted(missing)}")
    return entries
