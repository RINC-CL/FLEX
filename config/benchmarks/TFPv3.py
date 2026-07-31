"""Formal 34-task TextFingerprintBench v3 (TFPv3).

TFPv3 keeps the first 32 TFPv2 tasks, removes the duplicated medical alias,
and canonicalizes the remaining tail:

- ``DCL_Med`` (PathVQA duplicate) -> removed
- ``DCL_Sci`` (mixed science bundle) -> ``TQA``
- ``DCL_Fin`` (FinVis rewrite) -> ``StockQA``
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .TFP import COIN_IMAGE_ROOT, _imagenet_eval_args
from .TFPv2 import (
    CAPTION_DATASETS,
    REMOVED_DATASETS as TFPV2_REMOVED_DATASETS,
    REPLACED_DATASETS as TFPV2_REPLACED_DATASETS,
    TFPV2_TASKS,
    V2_LOCAL_EVAL_DATASETS,
)
from .UCCOTR_TFP import TFP_EVAL_ARGS, TFP_IMAGE_ROOT, MLLM_CL_ROOT


TFPV3_ROOT = Path("/path/to/datasets/textfingerprintbench/TFPv3")
TFPV3_INSTRUCTION_ROOT = Path(
    os.environ.get("TFPV3_INSTRUCTION_ROOT", str(TFPV3_ROOT / "instructions"))
).expanduser()

TAIL_REPLACEMENTS = {
    "DCL_Sci": "TQA",
    "DCL_Fin": "StockQA",
}
REMOVED_TAIL_TASKS = {"DCL_Med"}

V3_LOCAL_EVAL_DATASETS = set(V2_LOCAL_EVAL_DATASETS) | {
    "TQA",
    "StockQA",
}

V3_IMAGE_FOLDERS = {
    "TQA": str(MLLM_CL_ROOT),
    "StockQA": str(MLLM_CL_ROOT),
}


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/TFPv3/Task{task_id}_llava"


def _set_eval_paths(task: dict[str, Any], name: str) -> None:
    ds_dir = TFPV3_INSTRUCTION_ROOT / name
    task["train_data_path"] = str(ds_dir / "train.json")
    task["test_data_path"] = str(ds_dir / "test_3000.json")
    if name == "ScienceQA":
        task["eval_annotation_path"] = str(ds_dir / "eval_annotation")
    elif name in CAPTION_DATASETS:
        task["eval_annotation_path"] = str(ds_dir / "val_coco_type_3000.json")
    else:
        task["eval_annotation_path"] = str(ds_dir / "test_3000.json")


def _normalize_task(raw: dict[str, Any], task_id: int) -> dict[str, Any]:
    old_name = str(raw["name"])
    if old_name in TFPV2_REMOVED_DATASETS:
        raise ValueError(f"Unexpected removed dataset in TFPv3 source task: {old_name}")
    name = TFPV2_REPLACED_DATASETS.get(old_name, old_name)
    name = TAIL_REPLACEMENTS.get(name, name)
    task = copy.deepcopy(raw)
    task["cur_task"] = task_id
    task["name"] = name
    task["source_task_name"] = old_name
    task["source_task_id"] = int(raw.get("cur_task", task_id))
    task["output_dir"] = _checkpoint_stub(task_id)
    task["previous_task"] = _checkpoint_stub(task_id - 1) if task_id > 0 else None
    task.pop("previous_task_import", None)
    _set_eval_paths(task, name)

    if name.startswith("ImageNet200_"):
        task["source_benchmark"] = "tfpv3_imagenet"
        task["image_folder"] = COIN_IMAGE_ROOT
        task["eval"] = _imagenet_eval_args()
    elif name in V3_LOCAL_EVAL_DATASETS:
        task["eval"] = {
            "inference_args": [],
            "eval_args": list(TFP_EVAL_ARGS),
            "needs_conversion": False,
        }

    if name in V3_IMAGE_FOLDERS:
        task["image_folder"] = V3_IMAGE_FOLDERS[name]
        if name == "TQA":
            task["source_benchmark"] = "tqa"
        elif name == "StockQA":
            task["source_benchmark"] = "stockqa"

    if task.get("batch_size") is None:
        task["batch_size"] = 4
    else:
        task["batch_size"] = min(int(task["batch_size"]), 4)
    return task


def build_tfpv3_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for raw in TFPV2_TASKS:
        if str(raw.get("name")) in REMOVED_TAIL_TASKS:
            continue
        tasks.append(_normalize_task(raw, len(tasks)))
    return tasks


TFPV3_TASKS = build_tfpv3_tasks()
TFPV3_TASK_COUNT = len(TFPV3_TASKS)
TFPV3_TRAIN_BATCH_SIZES = {
    int(task["cur_task"]): int(task.get("batch_size", 4))
    for task in TFPV3_TASKS
}
