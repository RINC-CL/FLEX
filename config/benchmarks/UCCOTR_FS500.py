"""UCCOTR with per-task 500-sample train JSONs (paths resolved at runtime via ``utils.fs500_experiment``)."""

from __future__ import annotations

from .UCCOTR import UCCOTR_TASK_COUNT, build_uccotr_tasks

# Same task metadata / eval paths as UCCOTR; train_data_path is overridden in run.py.
UCCOTR_FS500_TASKS = build_uccotr_tasks()
