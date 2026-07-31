"""UCCOTR + TextFingerprintBench continuation benchmark.

The first 19 tasks mirror UCCOTR.  Tasks 19-38 append the datasets selected for
the TFP pilot, using normalized train/test JSON files prepared by
a local data-preparation helper (not included in this anonymous release).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .UCCOTR import UCCOTR_TASKS


TFP_ROOT = Path("/path/to/datasets/textfingerprintbench")
TFP_PREPARED_ROOT = TFP_ROOT / "uccotr_tfp_prepared"
TFP_IMAGE_ROOT = TFP_ROOT / "images"
MLLM_CL_ROOT = Path("/path/to/datasets/MLLM-CL")

TFP_EVAL_ARGS = [
    "--annotation-file",
    "{eval_annotation_path}",
    "--result-file",
    "{result_file}",
    "--output-dir",
    "{output_dir}",
    "--dataset",
    "{name}",
]

TFP_APPEND_DATASETS: list[dict[str, Any]] = [
    {"name": "AI2D", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "AOKVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "OKVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "ArtVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "FashionVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "FoodVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 2},
    {"name": "MathVista", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 4},
    {"name": "PathVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "PlantVillageVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "RSVQA", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "SLAKE", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "VQARAD", "source_benchmark": "tfp", "image_folder": str(TFP_IMAGE_ROOT), "batch_size": 8},
    {"name": "ACL_OCR", "source_benchmark": "mllm_cl_acl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "ACL_Math", "source_benchmark": "mllm_cl_acl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 4},
    {"name": "ACL_VP", "source_benchmark": "mllm_cl_acl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "DCL_RS", "source_benchmark": "mllm_cl_dcl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "DCL_Med", "source_benchmark": "mllm_cl_dcl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "DCL_Sci", "source_benchmark": "mllm_cl_dcl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "DCL_Fin", "source_benchmark": "mllm_cl_dcl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 8},
    {"name": "DCL_AD", "source_benchmark": "mllm_cl_dcl", "image_folder": str(MLLM_CL_ROOT), "batch_size": 4},
]


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/UCCOTR_TFP/Task{task_id}_llava"


def _rechain_existing_uccotr_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for raw in UCCOTR_TASKS:
        task = copy.deepcopy(raw)
        cur_task = int(task["cur_task"])
        task["output_dir"] = _checkpoint_stub(cur_task)
        if cur_task == 0:
            task["previous_task"] = None
            task.pop("previous_task_import", None)
        else:
            task["previous_task"] = _checkpoint_stub(cur_task - 1)
        tasks.append(task)
    return tasks


def _build_appended_task(task_id: int, spec: dict[str, Any]) -> dict[str, Any]:
    name = str(spec["name"])
    ds_dir = TFP_PREPARED_ROOT / "instructions" / name
    test_path = ds_dir / "test_3000.json"
    return {
        "cur_task": task_id,
        "name": name,
        "source_benchmark": spec["source_benchmark"],
        "train_data_path": str(ds_dir / "train.json"),
        "test_data_path": str(test_path),
        "eval_annotation_path": str(test_path),
        "image_folder": str(spec["image_folder"]),
        "output_dir": _checkpoint_stub(task_id),
        "previous_task": _checkpoint_stub(task_id - 1),
        "batch_size": int(spec["batch_size"]),
        "eval": {
            "inference_args": [],
            "eval_args": list(TFP_EVAL_ARGS),
            "needs_conversion": False,
        },
    }


def build_uccotr_tfp_tasks() -> list[dict[str, Any]]:
    tasks = _rechain_existing_uccotr_tasks()
    start = len(tasks)
    for offset, spec in enumerate(TFP_APPEND_DATASETS):
        tasks.append(_build_appended_task(start + offset, spec))
    return tasks


UCCOTR_TFP_TASKS = build_uccotr_tfp_tasks()
UCCOTR_TFP_TASK_COUNT = len(UCCOTR_TFP_TASKS)
UCCOTR_TFP_TRAIN_BATCH_SIZES = {
    int(task["cur_task"]): int(task["batch_size"])
    for task in UCCOTR_TFP_TASKS
    if task.get("batch_size") is not None
}
