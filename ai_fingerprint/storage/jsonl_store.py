"""JSONL storage: one file per (task, model) at data/{task}/{model}.jsonl.

Model name is the narrative unit — there is no provider concept here. Each line
is one request record. Writes are buffered per model and flushed to disk.
Collection is naturally resumable: on start we count how many valid lines a
model already has.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

try:  # optional: ~5x faster line parsing; data files are hundreds of MB
    import orjson as _fastjson
except ImportError:  # pragma: no cover
    _fastjson = None

_SANITIZE = re.compile(r"[^A-Za-z0-9._@-]")


def sanitize_model(name: str) -> str:
    return _SANITIZE.sub("_", name)


class JsonlStore:
    def __init__(self, data_dir: str | Path, batch_size: int = 25):
        self.data_dir = Path(data_dir)
        self.batch_size = max(1, batch_size)
        self._buf: dict[tuple[str, str], list[dict]] = {}

    # ---------- paths ----------
    def task_dir(self, task: str) -> Path:
        return self.data_dir / task

    def path_for(self, task: str, model: str) -> Path:
        return self.task_dir(task) / f"{sanitize_model(model)}.jsonl"

    # ---------- write ----------
    def append(self, rec: dict) -> None:
        key = (rec["task"], rec["model"])
        self._buf.setdefault(key, []).append(rec)
        if len(self._buf[key]) >= self.batch_size:
            self._flush_key(key)

    def _flush_key(self, key: tuple[str, str]) -> None:
        rows = self._buf.get(key)
        if not rows:
            return
        task, model = key
        path = self.path_for(task, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rows.clear()

    def flush(self) -> None:
        for key in list(self._buf):
            self._flush_key(key)

    def close(self) -> None:
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- read ----------
    def list_tasks(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        return sorted(
            p.name for p in self.data_dir.iterdir()
            if p.is_dir() and not self._is_ignored(p.name) and any(p.glob("*.jsonl"))
        )

    @staticmethod
    def _is_ignored(name: str) -> bool:
        # backups / archives are not live tasks
        return (name.startswith(".") or name == "archive"
                or name.startswith("legacy_") or name.startswith("backup_"))

    def list_models(self, task: str) -> list[str]:
        d = self.task_dir(task)
        if not d.exists():
            return []
        return sorted(p.stem for p in d.glob("*.jsonl") if not p.name.startswith("_"))

    def iter_records(self, task: str, model: str) -> Iterator[dict]:
        path = self.path_for(task, model)
        if not path.exists():
            return
        loads = _fastjson.loads if _fastjson is not None else json.loads
        with open(path, "rb") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield loads(line)
                    except ValueError:
                        continue

    def read_records(self, task: str, model: str) -> list[dict]:
        return list(self.iter_records(task, model))

    def count_valid(self, task: str, model: str) -> int:
        return sum(1 for r in self.iter_records(task, model) if r.get("valid"))

    def read_numbers(self, task: str, model: str) -> list[int]:
        out = []
        for r in self.iter_records(task, model):
            if r.get("valid"):
                n = (r.get("parsed") or {}).get("number")
                if n is None:
                    n = r.get("number")
                if n is not None:
                    out.append(int(n))
        return out
