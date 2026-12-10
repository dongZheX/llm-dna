"""Canonical category order for the reasoning_style probe (matches the WildBench
bank built by scripts/build_reasoning_bank.py). Kept as a fixed list so the
concatenated per-category feature vector has a stable, comparable layout across
models and runs."""

CATEGORIES = ["math", "reasoning", "code", "creative", "planning", "info"]
