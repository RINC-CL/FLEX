"""Formal TextFingerprintBench (TFP).

This formal version keeps the selected UCCOTR/TFP candidate tasks, removes
ImageNet-R, ACL_Math, ACL_VP, and RSVQA, prepends five disjoint ImageNet-1K
200-class classification-as-QA splits, and reads all formal instruction JSONs
from the unified tfp_formal instruction root.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .UCCOTR_TFP import TFP_EVAL_ARGS, TFP_IMAGE_ROOT, TFP_PREPARED_ROOT, UCCOTR_TFP_TASKS


TFP_FORMAL_ROOT = Path("/path/to/datasets/textfingerprintbench/tfp_formal")
TFP_FORMAL_INSTRUCTION_ROOT = TFP_FORMAL_ROOT / "instructions"
COIN_IMAGE_ROOT = "/path/to/datasets/CoIN"

REMOVED_DATASETS = {"ImageNet-R", "ACL_Math", "ACL_VP", "RSVQA"}
IMAGENET_SPLIT_NAMES = [f"ImageNet200_{i}" for i in range(1, 6)]
CAPTION_DATASETS = {"Vizcap", "Flickr30k"}


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/TFP/Task{task_id}_llava"


def _imagenet_eval_args() -> dict[str, Any]:
    return {
        "inference_args": [],
        "eval_args": [
            "--test-file",
            "{test_data_path}",
            "--result-file",
            "{result_file}",
            "--output-dir",
            "{output_dir}",
        ],
        "needs_conversion": False,
    }


def _imagenet_task(task_id: int, name: str) -> dict[str, Any]:
    ds_dir = TFP_FORMAL_INSTRUCTION_ROOT / name
    return {
        "cur_task": task_id,
        "name": name,
        "source_benchmark": "tfp_formal_imagenet",
        "train_data_path": str(ds_dir / "train.json"),
        "test_data_path": str(ds_dir / "test_3000.json"),
        "eval_annotation_path": str(ds_dir / "test_3000.json"),
        "image_folder": COIN_IMAGE_ROOT,
        "output_dir": _checkpoint_stub(task_id),
        "previous_task": _checkpoint_stub(task_id - 1) if task_id > 0 else None,
        "batch_size": 4,
        "eval": _imagenet_eval_args(),
    }


def _generic_tfp_eval(task: dict[str, Any]) -> dict[str, Any]:
    name = str(task["name"])
    test_path = task.get("eval_annotation_path") or task.get("test_data_path")
    return {
        "inference_args": [],
        "eval_args": [
            "--annotation-file",
            "{eval_annotation_path}",
            "--result-file",
            "{result_file}",
            "--output-dir",
            "{output_dir}",
            "--dataset",
            "{name}",
        ],
        "needs_conversion": False,
    } | {"_dataset": name, "_test": str(test_path)}


def _normalize_task(raw: dict[str, Any], task_id: int) -> dict[str, Any]:
    task = copy.deepcopy(raw)
    old_id = int(task.get("cur_task", task_id))
    name = str(task["name"])
    ds_dir = TFP_FORMAL_INSTRUCTION_ROOT / name
    task["cur_task"] = int(task_id)
    task["source_task_id"] = old_id
    task["train_data_path"] = str(ds_dir / "train.json")
    task["test_data_path"] = str(ds_dir / "test_3000.json")
    if name == "ScienceQA":
        task["eval_annotation_path"] = str(ds_dir / "eval_annotation")
    elif name in CAPTION_DATASETS:
        task["eval_annotation_path"] = str(ds_dir / "val_coco_type_3000.json")
    else:
        task["eval_annotation_path"] = str(ds_dir / "test_3000.json")
    task["output_dir"] = _checkpoint_stub(task_id)
    task["previous_task"] = _checkpoint_stub(task_id - 1) if task_id > 0 else None
    task.pop("previous_task_import", None)
    if task.get("batch_size") is None:
        task["batch_size"] = 4
    else:
        task["batch_size"] = min(int(task["batch_size"]), 4)
    # TFP prepared datasets use the local no-judge evaluator.  Existing UCCOTR
    # tasks keep their specialized evaluator blocks.
    if str(task.get("source_benchmark", "")).startswith(("tfp", "mllm_cl")):
        task["eval"] = {
            "inference_args": [],
            "eval_args": list(TFP_EVAL_ARGS),
            "needs_conversion": False,
        }
    return task


def build_tfp_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for name in IMAGENET_SPLIT_NAMES:
        tasks.append(_imagenet_task(len(tasks), name))

    for raw in UCCOTR_TFP_TASKS:
        if str(raw.get("name")) in REMOVED_DATASETS:
            continue
        tasks.append(_normalize_task(raw, len(tasks)))
    return tasks


TFP_TASKS = build_tfp_tasks()
TFP_TASK_COUNT = len(TFP_TASKS)
TFP_TRAIN_BATCH_SIZES = {
    int(task["cur_task"]): int(task.get("batch_size", 4))
    for task in TFP_TASKS
}
