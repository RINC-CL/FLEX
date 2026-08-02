"""FLEX: 34-task multimodal continual instruction-tuning benchmark.

Paper name: **FLEX**.  CLI / config id: ``flex``.

Instruction JSON: download ``FLEX_instructions.zip`` from
https://huggingface.co/datasets/yhyet/FLEX
and set ``FLEX_INSTRUCTION_ROOT`` (see ``data/FLEX/``).  Images are obtained
separately; see ``data/FLEX/IMAGE_SOURCES.md``.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from ..paths.common import CHECKPOINT_DIR


FLEX_ROOT = Path(
    os.environ.get("FLEX_ROOT", "/path/to/datasets/FLEX")
).expanduser()
FLEX_INSTRUCTION_ROOT = Path(
    os.environ.get(
        "FLEX_INSTRUCTION_ROOT",
        str(FLEX_ROOT / "instructions"),
    )
).expanduser()

COIN_IMAGE_ROOT = Path(
    os.environ.get("PRISM_COIN_ROOT", "/path/to/datasets/CoIN")
).expanduser()
UCIT_IMAGE_ROOT = Path(
    os.environ.get("PRISM_UCIT_ROOT", "/path/to/datasets/UCIT/UCIT")
).expanduser()
TRIGAP_IMAGE_ROOT = Path(
    os.environ.get("PRISM_TRIGAP_IMAGE_ROOT", "/path/to/datasets/TriGap/images")
).expanduser()
MLLM_CL_ROOT = Path(
    os.environ.get("PRISM_MLLM_CL_ROOT", "/path/to/datasets/MLLM-CL")
).expanduser()

CAPTION_DATASETS = {"Vizcap", "Flickr30k"}
LOCAL_EVAL_DATASETS = {
    "DocVQA_v2",
    "AI2D_v2",
    "MathVista_v2",
    "ACL_OCR_v2",
    "TQA",
    "StockQA",
}

FLEX_EVAL_ARGS = [
    "--annotation-file",
    "{eval_annotation_path}",
    "--result-file",
    "{result_file}",
    "--output-dir",
    "{output_dir}",
    "--dataset",
    "{name}",
]

# (name, source_benchmark, image_kind, batch_size, source_task_name, source_task_id)
_FLEX_TASK_SPEC: list[tuple[str, str | None, str, int, str, int]] = [

    ('ImageNet200_1', 'flex_imagenet', 'coin', 4, 'ImageNet200_1', 0),
    ('ImageNet200_2', 'flex_imagenet', 'coin', 4, 'ImageNet200_2', 1),
    ('ImageNet200_3', 'flex_imagenet', 'coin', 4, 'ImageNet200_3', 2),
    ('ImageNet200_4', 'flex_imagenet', 'coin', 4, 'ImageNet200_4', 3),
    ('ImageNet200_5', 'flex_imagenet', 'coin', 4, 'ImageNet200_5', 4),
    ('ArxivQA', 'ucit', 'ucit', 4, 'ArxivQA', 5),
    ('Vizcap', 'ucit', 'coin', 4, 'Vizcap', 6),
    ('IconQA', 'ucit', 'ucit', 4, 'IconQA', 7),
    ('CLEVR', 'ucit', 'ucit', 4, 'CLEVR', 8),
    ('Flickr30k', 'ucit', 'ucit', 4, 'Flickr30k', 9),
    ('ScienceQA', 'coin', 'coin', 4, 'ScienceQA', 10),
    ('TextVQA', 'coin', 'coin', 4, 'TextVQA', 11),
    ('GQA', 'coin', 'coin', 4, 'GQA', 12),
    ('VQAv2', 'coin', 'coin', 4, 'VQAv2', 13),
    ('OCRVQA', 'coin', 'coin', 4, 'OCRVQA', 14),
    ('PMCVQA', 'trigap', 'trigap', 4, 'PMCVQA', 15),
    ('DocVQA_v2', 'trigap', 'trigap', 4, 'DocVQA_v2', 16),
    ('ChartQA', 'trigap', 'trigap', 4, 'ChartQA', 17),
    ('InfographicVQA', 'trigap', 'trigap', 4, 'InfographicVQA', 18),
    ('Roadside', 'trigap', 'trigap', 4, 'Roadside', 19),
    ('ChemVQA', 'trigap', 'trigap', 4, 'ChemVQA', 20),
    ('FloodNetVQA', 'trigap', 'trigap', 4, 'FloodNetVQA', 21),
    ('AI2D_v2', 'flex', 'coin', 4, 'AI2D_v2', 22),
    ('AOKVQA', 'flex', 'coin', 4, 'AOKVQA', 23),
    ('OKVQA', 'flex', 'coin', 4, 'OKVQA', 24),
    ('ArtVQA', 'flex', 'coin', 4, 'ArtVQA', 25),
    ('MathVista_v2', 'flex', 'coin', 4, 'MathVista_v2', 26),
    ('PathVQA', 'flex', 'coin', 4, 'PathVQA', 27),
    ('PlantVillageVQA', 'flex', 'coin', 4, 'PlantVillageVQA', 28),
    ('SLAKE', 'flex', 'coin', 4, 'SLAKE', 29),
    ('VQARAD', 'flex', 'coin', 4, 'VQARAD', 30),
    ('ACL_OCR_v2', 'mllm_cl_acl', 'mllm', 4, 'ACL_OCR_v2', 31),
    ('TQA', 'tqa', 'mllm', 4, 'DCL_Sci', 33),
    ('StockQA', 'stockqa', 'mllm', 4, 'DCL_Fin', 34),
]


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


def _checkpoint_stub(task_id: int) -> str:
    return f"{CHECKPOINT_DIR}/FLEX/Task{task_id}_llava"


def _image_folder(kind: str) -> str:
    return {
        "coin": str(COIN_IMAGE_ROOT),
        "ucit": str(UCIT_IMAGE_ROOT),
        "trigap": str(TRIGAP_IMAGE_ROOT),
        "mllm": str(MLLM_CL_ROOT),
    }[kind]


def _set_eval_paths(task: dict[str, Any], name: str) -> None:
    ds_dir = FLEX_INSTRUCTION_ROOT / name
    task["train_data_path"] = str(ds_dir / "train.json")
    task["test_data_path"] = str(ds_dir / "test_3000.json")
    if name == "ScienceQA":
        task["eval_annotation_path"] = str(ds_dir / "eval_annotation")
    elif name in CAPTION_DATASETS:
        task["eval_annotation_path"] = str(ds_dir / "val_coco_type_3000.json")
    else:
        task["eval_annotation_path"] = str(ds_dir / "test_3000.json")


def build_flex_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for task_id, (name, source_benchmark, image_kind, batch_size, src_name, src_id) in enumerate(
        _FLEX_TASK_SPEC
    ):
        task: dict[str, Any] = {
            "cur_task": task_id,
            "name": name,
            "source_task_name": src_name,
            "source_task_id": int(src_id),
            "batch_size": int(batch_size),
            "output_dir": _checkpoint_stub(task_id),
            "previous_task": _checkpoint_stub(task_id - 1) if task_id > 0 else None,
            "image_folder": _image_folder(image_kind),
        }
        if source_benchmark:
            task["source_benchmark"] = source_benchmark
        _set_eval_paths(task, name)

        if name.startswith("ImageNet200_"):
            task["source_benchmark"] = "flex_imagenet"
            task["image_folder"] = str(COIN_IMAGE_ROOT)
            task["eval"] = _imagenet_eval_args()
        else:
            task["eval"] = {
                "inference_args": [],
                "eval_args": list(FLEX_EVAL_ARGS),
                "needs_conversion": False,
            }
        tasks.append(task)
    return tasks


FLEX_TASKS = build_flex_tasks()
FLEX_TASK_COUNT = len(FLEX_TASKS)
FLEX_TRAIN_BATCH_SIZES = {
    int(task["cur_task"]): int(task.get("batch_size", 4)) for task in FLEX_TASKS
}
