"""UCCOTR_TFP variant that retrains ACL_Math/ACL_VP with full train sets.

This keeps task ids identical to UCCOTR_TFP.  Only tasks 32 and 33 point to
``train_full.json``.  Task 32 imports the original UCCOTR_TFP Task31 checkpoint,
then task 33 continues from the full-task-32 checkpoint in this benchmark
namespace.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ..paths.common import CHECKPOINT_DIR
from .UCCOTR_TFP import TFP_PREPARED_ROOT, UCCOTR_TFP_TASKS


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/UCCOTR_TFP_ACL_FULL/Task{task_id}_llava"


def build_uccotr_tfp_acl_full_tasks() -> list[dict]:
    tasks = [copy.deepcopy(task) for task in UCCOTR_TFP_TASKS]
    for task in tasks:
        cur_task = int(task["cur_task"])
        task["output_dir"] = _checkpoint_stub(cur_task)
        if cur_task > 0:
            task["previous_task"] = _checkpoint_stub(cur_task - 1)

    acl_math = tasks[32]
    acl_math["train_data_path"] = str(
        TFP_PREPARED_ROOT / "instructions" / "ACL_Math" / "train_full.json"
    )
    acl_math["previous_task_import"] = {"benchmark": "uccotr_tfp", "cur_task": 31}

    acl_vp = tasks[33]
    acl_vp["train_data_path"] = str(
        TFP_PREPARED_ROOT / "instructions" / "ACL_VP" / "train_full.json"
    )
    acl_vp["previous_task"] = _checkpoint_stub(32)
    acl_vp.pop("previous_task_import", None)
    return tasks


UCCOTR_TFP_ACL_FULL_TASKS = build_uccotr_tfp_acl_full_tasks()
UCCOTR_TFP_ACL_FULL_TASK_COUNT = len(UCCOTR_TFP_ACL_FULL_TASKS)
