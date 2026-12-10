"""Live rich table for multi-task / multi-model progress."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from rich.table import Table
from rich.text import Text


@dataclass
class Row:
    task: str
    provider: str
    model: str
    total: int
    existing: int = 0
    valid: int = 0
    submitted: int = 0
    in_flight: int = 0
    errors: int = 0
    last_err: str = ""
    status: str = "pending"        # pending / running / done / skipped / failed
    started: float = field(default_factory=time.time)
    ended: float | None = None


class ProgressTable:
    """Thread/async-safe registry of per-target progress rows."""

    def __init__(self):
        self._rows: dict[str, Row] = {}
        self._lock = threading.Lock()
        self._t0 = time.time()

    def key(self, task: str, provider: str, model: str) -> str:
        return f"{task}|{provider}|{model}"

    def add(self, task: str, provider: str, model: str, total: int, existing: int = 0) -> str:
        k = self.key(task, provider, model)
        with self._lock:
            self._rows[k] = Row(task=task, provider=provider, model=model,
                                total=total, existing=existing, valid=existing)
        return k

    def update(self, k: str, **fields):
        with self._lock:
            r = self._rows.get(k)
            if r is None:
                return
            for name, v in fields.items():
                setattr(r, name, v)

    def bump(self, k: str, *, valid_delta: int = 0, submitted_delta: int = 0,
             in_flight_delta: int = 0, error: str | None = None):
        with self._lock:
            r = self._rows.get(k)
            if r is None:
                return
            r.valid += valid_delta
            r.submitted += submitted_delta
            r.in_flight += in_flight_delta
            if error:
                r.errors += 1
                r.last_err = error[:40]

    def finish(self, k: str, status: str = "done"):
        with self._lock:
            r = self._rows.get(k)
            if r is None:
                return
            r.status = status
            r.ended = time.time()
            r.in_flight = 0

    def render(self) -> Table:
        with self._lock:
            rows = list(self._rows.values())

        t = Table(title=f"ai-fingerprint · elapsed {time.time() - self._t0:6.1f}s",
                  title_justify="left", expand=True)
        t.add_column("task",       style="cyan",    no_wrap=True)
        t.add_column("source",     style="magenta", no_wrap=True)
        t.add_column("model",      style="white",   no_wrap=True, overflow="fold")
        t.add_column("progress",   justify="right")
        t.add_column("bar")
        t.add_column("flight",     justify="right")
        t.add_column("submitted",  justify="right")
        t.add_column("err",        justify="right")
        t.add_column("rate/s",     justify="right")
        t.add_column("eta",        justify="right")
        t.add_column("status",     no_wrap=True)

        for r in rows:
            done = max(0, r.valid - r.existing)
            need = max(1, r.total - r.existing)
            frac = min(1.0, done / need) if need else 1.0
            bar = _bar(frac, width=20)
            elapsed = (r.ended or time.time()) - r.started
            rate = done / elapsed if elapsed > 0.01 else 0.0
            remaining = max(0, r.total - r.valid)
            eta = f"{remaining / rate:5.0f}s" if rate > 0 else "  -  "
            status_style = {
                "pending": "dim",
                "running": "yellow",
                "done":    "green",
                "skipped": "blue",
                "failed":  "red",
            }.get(r.status, "white")
            t.add_row(
                r.task, r.provider, r.model,
                f"{r.valid}/{r.total}",
                bar,
                str(r.in_flight),
                str(r.submitted),
                (f"[red]{r.errors}[/]" if r.errors else "0"),
                f"{rate:5.2f}",
                eta,
                Text(r.status, style=status_style),
            )
        return t


def _bar(frac: float, width: int = 20) -> Text:
    filled = int(round(frac * width))
    empty = width - filled
    t = Text()
    t.append("█" * filled, style="green")
    t.append("░" * empty, style="dim")
    t.append(f" {frac * 100:5.1f}%")
    return t
