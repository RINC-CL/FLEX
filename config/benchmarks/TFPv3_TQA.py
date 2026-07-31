"""TFPv3 TQA replacement trial with stable PureLoRA expert-slot IDs.

Logical task 32 (VQAMed2019) is removed from train/eval and its existing expert
is masked through empty prototype boundaries.  Physical slot 32 remains as an
unused placeholder so the existing 35-expert checkpoint stays load-compatible.
TQA replaces MapQA in physical slot 33; StockQA remains in slot 34.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .TFPv2 import CAPTION_DATASETS, TFPV2_TASKS
from .UCCOTR_TFP import MLLM_CL_ROOT, TFP_EVAL_ARGS


TFPV3_TQA_ROOT = Path(
    "/path/to/datasets/textfingerprintbench/TFPv3_TQA"
)


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/TFPv3_TQA/Task{task_id}_llava"


def build_tfpv3_tqa_tasks() -> list[dict[str, Any]]:
    # Preserve the historical 35 physical slots used by the completed trial.
    tasks = copy.deepcopy(TFPV2_TASKS)
    for task_id, task in enumerate(tasks):
        name = str(task["name"])
        ds_dir = Path(
            "/path/to/datasets/textfingerprintbench/TFPv3"
        ) / "instructions" / name
        task["cur_task"] = task_id
        task["train_data_path"] = str(ds_dir / "train.json")
        task["test_data_path"] = str(ds_dir / "test_3000.json")
        task["eval_annotation_path"] = str(
            ds_dir
            / (
                "eval_annotation"
                if name == "ScienceQA"
                else "val_coco_type_3000.json"
                if name in CAPTION_DATASETS
                else "test_3000.json"
            )
        )
        task["output_dir"] = _checkpoint_stub(task_id)
        task["previous_task"] = (
            _checkpoint_stub(task_id - 1) if task_id > 0 else None
        )

    removed = tasks[32]
    removed["name"] = "_REMOVED_VQAMed2019_SLOT"
    removed["disabled"] = True
    removed["source_task_name"] = "VQAMed2019"

    tqa = tasks[33]
    tqa_dir = TFPV3_TQA_ROOT / "instructions" / "TQA"
    tqa.update(
        {
            "name": "TQA",
            "source_task_name": "MapQA",
            "train_data_path": str(tqa_dir / "train.json"),
            "test_data_path": str(tqa_dir / "test_3000.json"),
            "eval_annotation_path": str(tqa_dir / "test_3000.json"),
            "image_folder": str(MLLM_CL_ROOT),
            "source_benchmark": "tqa",
            "eval": {
                "inference_args": [],
                "eval_args": list(TFP_EVAL_ARGS),
                "needs_conversion": False,
            },
        }
    )

    stockqa = tasks[34]
    stockqa_dir = Path(
        "/path/to/datasets/textfingerprintbench/TFPv3"
    ) / "instructions" / "StockQA"
    stockqa.update(
        {
            "name": "StockQA",
            "source_task_name": "DCL_Fin",
            "train_data_path": str(stockqa_dir / "train.json"),
            "test_data_path": str(stockqa_dir / "test_3000.json"),
            "eval_annotation_path": str(stockqa_dir / "test_3000.json"),
            "image_folder": str(MLLM_CL_ROOT),
            "source_benchmark": "stockqa",
            "eval": {
                "inference_args": [],
                "eval_args": list(TFP_EVAL_ARGS),
                "needs_conversion": False,
            },
        }
    )
    return tasks


TFPV3_TQA_TASKS = build_tfpv3_tqa_tasks()
TFPV3_TQA_TASK_COUNT = len(TFPV3_TQA_TASKS)
