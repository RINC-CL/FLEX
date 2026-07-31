"""TextFingerprintBench v2 (TFPv2).

TFPv2 keeps the TFP task order, removes saturated/problematic datasets, and
replaces repaired datasets with their ``_v2`` variants.  Its instruction files
live under ``/path/to/.../textfingerprintbench/TFPv2`` so v1 remains intact.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .TFP import COIN_IMAGE_ROOT, TFP_TASKS, _imagenet_eval_args
from .UCCOTR_TFP import TFP_EVAL_ARGS


TFPV2_ROOT = Path("/path/to/datasets/textfingerprintbench/TFPv2")
TFPV2_INSTRUCTION_ROOT = Path(
    os.environ.get("TFPV2_INSTRUCTION_ROOT", str(TFPV2_ROOT / "instructions"))
).expanduser()

REMOVED_DATASETS = {
    "Grounding",
    "FashionVQA",
    "FoodVQA",
    "DCL_RS",
    "DCL_AD",
}

REPLACED_DATASETS = {
    "DocVQA": "DocVQA_v2",
    "AI2D": "AI2D_v2",
    "MathVista": "MathVista_v2",
    "ACL_OCR": "ACL_OCR_v2",
}

CAPTION_DATASETS = {"Vizcap", "Flickr30k"}
V2_LOCAL_EVAL_DATASETS = set(REPLACED_DATASETS.values())


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/TFPv2/Task{task_id}_llava"


def _set_eval_paths(task: dict[str, Any], name: str) -> None:
    ds_dir = TFPV2_INSTRUCTION_ROOT / name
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
    name = REPLACED_DATASETS.get(old_name, old_name)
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
        task["source_benchmark"] = "tfpv2_imagenet"
        task["image_folder"] = COIN_IMAGE_ROOT
        task["eval"] = _imagenet_eval_args()
    elif name in V2_LOCAL_EVAL_DATASETS:
        task["eval"] = {
            "inference_args": [],
            "eval_args": list(TFP_EVAL_ARGS),
            "needs_conversion": False,
        }

    if task.get("batch_size") is None:
        task["batch_size"] = 4
    else:
        task["batch_size"] = min(int(task["batch_size"]), 4)
    return task


def build_tfpv2_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for raw in TFP_TASKS:
        if str(raw.get("name")) in REMOVED_DATASETS:
            continue
        tasks.append(_normalize_task(raw, len(tasks)))
    return tasks


TFPV2_TASKS = build_tfpv2_tasks()
TFPV2_TASK_COUNT = len(TFPV2_TASKS)
TFPV2_TRAIN_BATCH_SIZES = {
    int(task["cur_task"]): int(task.get("batch_size", 4))
    for task in TFPV2_TASKS
}
