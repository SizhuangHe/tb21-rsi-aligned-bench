#!/usr/bin/env python3
"""Shared rules for Harbor trial results (pure stdlib; imported by runner.py and snapshot_collector.py)."""
from __future__ import annotations


def harbor_task_id(name: str) -> str:
    """Harbor writes result.json task_name as '<dataset>/<id>' (e.g. 'terminal-bench/build-cython-ext'; every
    TB2.1 task.toml has name 'terminal-bench/<id>'). Task ids in tb21_split.json and in trial dir names are bare,
    so drop any '<dataset>/' prefix before grouping or matching."""
    return str(name).rsplit("/", 1)[-1]
