"""UCCOTR: UCIT (6) + CoIN (6) + TriGap (7) = 19 continual tasks with deduplication."""
from __future__ import annotations

import copy
import re
from typing import Any

from ..paths.common import CHECKPOINT_DIR
from .CoIN import COIN_TASKS
from .TriGap import TRIGAP_TASKS
from .UCIT import COIN_IMAGE_DIR as UCIT_COIN_IMAGE_DIR
from .UCIT import UCIT_INSTRUCTION_DIR, UCIT_ROOT, UCIT_TASKS

# Map task names to a canonical dataset key for cross-benchmark dedup.
_CANONICAL_DATASET: dict[str, str] = {
    "Vizcap": "VizWiz",  # UCIT caption task uses VizWiz images
}
UCCOTR_EXCLUDED_DATASETS: set[str] = {
    "ImageNet",
}

# data2 layout (aligned with UCIT.py + user-confirmed CoIN / TriGap roots)
UCCOTR_COIN_INSTRUCTION_DIR = "/path/to/datasets/CoIN/playground/Instructions_Original"
UCCOTR_COIN_IMAGE_DIR = "/path/to/datasets/CoIN"
UCCOTR_TRIGAP_INSTRUCTION_DIR = "/path/to/datasets/TriGap/instructions"
UCCOTR_TRIGAP_IMAGE_DIR = "/path/to/datasets/TriGap/images"
UCCOTR_TEST_DIR = "/path/to/datasets/UCCOTR/test"
UCCOTR_TEST_CAP = 3000


def uccotr_test_basename(task_id: int, name: str) -> str:
    return f"{int(task_id):02d}_{name}"


def uccotr_task_dir(task_id: int, name: str) -> str:
    return f"{UCCOTR_TEST_DIR}/{uccotr_test_basename(task_id, name)}"


def uccotr_unified_test_path(task_id: int, name: str) -> str:
    if name in ("Vizcap", "Flickr30k"):
        return f"{uccotr_task_dir(task_id, name)}/test_3000.json"
    return f"{UCCOTR_TEST_DIR}/{uccotr_test_basename(task_id, name)}_test_3000.json"


def uccotr_unified_eval_coco_path(task_id: int, name: str) -> str:
    return f"{uccotr_task_dir(task_id, name)}/val_coco_type_3000.json"


def uccotr_scienceqa_eval_dir(task_id: int, name: str) -> str:
    return uccotr_task_dir(task_id, name)


def _dedup_key(name: str) -> str:
    return _CANONICAL_DATASET.get(name, name)


def _filter_duplicate_tasks(
    tasks: list[dict[str, Any]],
    seen: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    kept: list[dict[str, Any]] = []
    for task in tasks:
        name = str(task.get("name", ""))
        if name in UCCOTR_EXCLUDED_DATASETS:
            continue
        key = _dedup_key(name)
        if key in seen:
            continue
        seen.add(key)
        kept.append(task)
    return kept, seen


def _plan_uccotr_segments() -> dict[str, Any]:
    seen: set[str] = set()
    ucit = list(UCIT_TASKS)
    for task in ucit:
        seen.add(_dedup_key(str(task["name"])))

    coin, seen = _filter_duplicate_tasks(list(COIN_TASKS), seen)
    trigap, seen = _filter_duplicate_tasks(list(TRIGAP_TASKS), seen)

    kept_coin_names = {str(t["name"]) for t in coin}
    kept_trigap_names = {str(t["name"]) for t in trigap}
    skipped_coin = [t for t in COIN_TASKS if str(t["name"]) not in kept_coin_names]
    skipped_trigap = [t for t in TRIGAP_TASKS if str(t["name"]) not in kept_trigap_names]

    return {
        "ucit": ucit,
        "coin": coin,
        "trigap": trigap,
        "skipped_coin": skipped_coin,
        "skipped_trigap": skipped_trigap,
        "coin_source_task_ids": tuple(int(t["cur_task"]) for t in coin),
        "trigap_source_task_ids": tuple(int(t["cur_task"]) for t in trigap),
    }


_UCCOTR_PLAN = _plan_uccotr_segments()

UCCOTR_UCIT_SEG_LEN = len(_UCCOTR_PLAN["ucit"])
UCCOTR_COIN_SEG_LEN = len(_UCCOTR_PLAN["coin"])
UCCOTR_TRIGAP_SEG_LEN = len(_UCCOTR_PLAN["trigap"])
UCCOTR_TASK_COUNT = UCCOTR_UCIT_SEG_LEN + UCCOTR_COIN_SEG_LEN + UCCOTR_TRIGAP_SEG_LEN
UCCOTR_COIN_SOURCE_TASK_IDS: tuple[int, ...] = _UCCOTR_PLAN["coin_source_task_ids"]
UCCOTR_TRIGAP_SOURCE_TASK_IDS: tuple[int, ...] = _UCCOTR_PLAN["trigap_source_task_ids"]
UCCOTR_SKIPPED_COIN = _UCCOTR_PLAN["skipped_coin"]
UCCOTR_SKIPPED_TRIGAP = _UCCOTR_PLAN["skipped_trigap"]


def compose_train_batch_sizes(
    ucit: dict[int, int],
    coin: dict[int, int],
    trigap: dict[int, int],
) -> dict[int, int]:
    """Merge per-segment batch sizes into global UCCOTR task indices."""
    out: dict[int, int] = {}
    offset = 0
    for i in range(UCCOTR_UCIT_SEG_LEN):
        out[offset + i] = int(ucit[i])
    offset += UCCOTR_UCIT_SEG_LEN
    for i, src in enumerate(UCCOTR_COIN_SOURCE_TASK_IDS):
        out[offset + i] = int(coin[src])
    offset += UCCOTR_COIN_SEG_LEN
    for i in range(UCCOTR_TRIGAP_SEG_LEN):
        src = UCCOTR_TRIGAP_SOURCE_TASK_IDS[i]
        # Accept either trigap_batch_slice output (keys 0..SEG-1) or full TriGap dict (keys = source id).
        if i in trigap:
            out[offset + i] = int(trigap[i])
        else:
            out[offset + i] = int(trigap[src])
    return out


def _replace_path_prefix(path: str, old_prefix: str, new_prefix: str) -> str:
    if not path or not isinstance(path, str):
        return path
    if path.startswith(old_prefix):
        return new_prefix + path[len(old_prefix) :]
    return path


def _patch_coin_paths(task: dict[str, Any]) -> dict[str, Any]:
    """Rewrite CoIN template paths to data2 Instructions_Original + image root."""
    t = copy.deepcopy(task)
    old_inst = "/root/autodl-tmp/MCIT/instructions/Instructions_Original_0.1"
    old_img = "/root/autodl-tmp/MCIT/datasets"
    for key in ("train_data_path", "test_data_path", "eval_annotation_path"):
        if key in t and t[key]:
            t[key] = _replace_path_prefix(str(t[key]), old_inst, UCCOTR_COIN_INSTRUCTION_DIR)
            t[key] = _replace_path_prefix(str(t[key]), old_img, UCCOTR_COIN_IMAGE_DIR)
    if "image_folder" in t:
        t["image_folder"] = UCCOTR_COIN_IMAGE_DIR
    return t


def _patch_trigap_paths(task: dict[str, Any]) -> dict[str, Any]:
    """Rewrite TriGap paths to data2 train.json / test.json."""
    t = copy.deepcopy(task)
    name = str(t.get("name", ""))
    inst = UCCOTR_TRIGAP_INSTRUCTION_DIR
    t["train_data_path"] = f"{inst}/{name}/train.json"
    t["test_data_path"] = f"{inst}/{name}/test.json"
    t["eval_annotation_path"] = t["test_data_path"]
    t["image_folder"] = UCCOTR_TRIGAP_IMAGE_DIR
    return t


def _patch_ucit_paths(task: dict[str, Any]) -> dict[str, Any]:
    """Ensure UCIT segment uses canonical data2 roots (Vizcap keeps COIN image dir)."""
    t = copy.deepcopy(task)
    name = str(t.get("name", ""))
    if name == "Vizcap":
        t["image_folder"] = UCIT_COIN_IMAGE_DIR
    else:
        t["image_folder"] = UCIT_ROOT
    for key in ("train_data_path", "test_data_path", "eval_annotation_path"):
        if key not in t or not t[key]:
            continue
        p = str(t[key])
        p = re.sub(r"^.*?/UCIT/UCIT", UCIT_INSTRUCTION_DIR, p)
        t[key] = p
    return t


def _rechain_tasks(
    segment_tasks: list[dict[str, Any]],
    *,
    start_idx: int,
    source_benchmark: str,
    patch_fn,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for local_i, raw in enumerate(segment_tasks):
        global_idx = start_idx + local_i
        t = patch_fn(raw)
        t["cur_task"] = global_idx
        t["source_benchmark"] = source_benchmark
        t["source_task_id"] = int(raw.get("cur_task", local_i))
        t["output_dir"] = f"{CHECKPOINT_DIR}/UCCOTR/Task{global_idx}_llava"
        if global_idx == 0:
            t["previous_task"] = None
            t.pop("previous_task_import", None)
        else:
            t["previous_task"] = f"{CHECKPOINT_DIR}/UCCOTR/Task{global_idx - 1}_llava"
            t.pop("previous_task_import", None)
        out.append(t)
    return out


def trigap_batch_slice(trigap: dict[int, int] | None, *, fallback: int = 8) -> dict[int, int]:
    """TriGap batch sizes for the deduplicated UCCOTR TriGap segment."""
    base = trigap or {}
    return {
        i: int(base.get(UCCOTR_TRIGAP_SOURCE_TASK_IDS[i], fallback))
        for i in range(UCCOTR_TRIGAP_SEG_LEN)
    }


def _apply_unified_test_paths(task: dict[str, Any]) -> dict[str, Any]:
    """Point test (and matching eval JSON) to unified UCCOTR/test splits."""
    task_id = int(task["cur_task"])
    name = str(task.get("name", ""))
    task["test_data_path"] = uccotr_unified_test_path(task_id, name)
    if name == "ScienceQA":
        task["eval_annotation_path"] = uccotr_scienceqa_eval_dir(task_id, name)
    elif name in ("Vizcap", "Flickr30k"):
        task["eval_annotation_path"] = uccotr_unified_eval_coco_path(task_id, name)
    elif task.get("eval_annotation_path") and str(task["eval_annotation_path"]).endswith(".json"):
        task["eval_annotation_path"] = task["test_data_path"]
    return task


def build_uccotr_tasks(*, apply_unified_test: bool = True) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    tasks.extend(
        _rechain_tasks(
            _UCCOTR_PLAN["ucit"],
            start_idx=0,
            source_benchmark="ucit",
            patch_fn=_patch_ucit_paths,
        )
    )
    coin_start = UCCOTR_UCIT_SEG_LEN
    tasks.extend(
        _rechain_tasks(
            _UCCOTR_PLAN["coin"],
            start_idx=coin_start,
            source_benchmark="coin",
            patch_fn=_patch_coin_paths,
        )
    )
    tasks.extend(
        _rechain_tasks(
            _UCCOTR_PLAN["trigap"],
            start_idx=coin_start + UCCOTR_COIN_SEG_LEN,
            source_benchmark="trigap",
            patch_fn=_patch_trigap_paths,
        )
    )
    # First CoIN task: allow resume from standalone UCIT Task5 checkpoint.
    tasks[coin_start]["previous_task_import"] = {"benchmark": "ucit", "cur_task": 5}
    if apply_unified_test:
        return [_apply_unified_test_paths(t) for t in tasks]
    return tasks


UCCOTR_TASKS = build_uccotr_tasks()
