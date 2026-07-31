"""UCCOTR 500-sample balanced training experiment helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FS500_ROOT = PROJECT_ROOT / "data" / "experiments" / "uccotr_fs500"
DEFAULT_SAMPLE_SIZE = 500
DEFAULT_TRAIN_SEEDS = (42, 123, 456)
INFER_SPLIT_COUNT = 3
INFER_SPLIT_SIZE = 8


def fs500_checkpoint_root(root: Path | None = None) -> Path:
    """Return directory containing ``Task*_llava`` for ``same_fs500`` (supports legacy layout)."""
    base = root or PROJECT_ROOT
    preferred = base / "checkpoints" / "UCCOTR" / "same_fs500"
    legacy = base / "checkpoints" / "uccotr_fs500" / "same_fs500"
    for candidate in (preferred, legacy):
        if candidate.is_dir() and any(candidate.glob("Task*_llava")):
            return candidate
    return preferred


def fs500_task18_checkpoint(root: Path | None = None, *, suffix: str = "_llava") -> Path:
    return fs500_checkpoint_root(root) / f"Task18{suffix}"


def full_task18_checkpoint(root: Path | None = None, *, suffix: str = "_llava") -> Path:
    base = root or PROJECT_ROOT
    return base / "checkpoints" / "UCCOTR" / "same" / f"Task18{suffix}"


def fs500_seed_from_env(default: int = 42) -> int:
    raw = os.environ.get("PRISM_FS500_SEED", "").strip()
    if not raw:
        return int(default)
    return int(raw)


def seed_dir(seed: int) -> Path:
    return FS500_ROOT / f"seed{int(seed)}"


def manifest_path(seed: int) -> Path:
    return seed_dir(seed) / "manifest.json"


def infer_splits_path(seed: int) -> Path:
    return seed_dir(seed) / "infer_splits.json"


def load_manifest(seed: int) -> dict[str, Any]:
    path = manifest_path(seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing FS500 manifest: {path}. "
            f"Generate FS500 sampling manifests under data/experiments/uccotr_fs500/seed{seed} before use"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_infer_splits(seed: int) -> list[dict[str, Any]]:
    path = infer_splits_path(seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing FS500 infer splits: {path}. "
            f"Generate FS500 sampling manifests under data/experiments/uccotr_fs500/seed{seed} before use"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = data.get("splits")
    if not isinstance(splits, list) or not splits:
        raise ValueError(f"Invalid infer splits file: {path}")
    return splits


def get_infer_split(seed: int, split_id: int) -> dict[str, Any]:
    splits = load_infer_splits(seed)
    sid = int(split_id)
    if sid < 0 or sid >= len(splits):
        raise ValueError(f"split_id must be in [0, {len(splits) - 1}], got {sid}")
    split = splits[sid]
    fs500_tasks = [int(x) for x in split.get("fs500_checkpoint_tasks", [])]
    if len(fs500_tasks) != INFER_SPLIT_SIZE:
        raise ValueError(
            f"Expected {INFER_SPLIT_SIZE} fs500_checkpoint_tasks in split {sid}, got {len(fs500_tasks)}"
        )
    return split


def apply_fs500_train_path(task: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """Replace ``train_data_path`` with the 500-sample JSON for this task."""
    seed = fs500_seed_from_env() if seed is None else int(seed)
    manifest = load_manifest(seed)
    task_id = int(task["cur_task"])
    entries = manifest.get("tasks")
    if not isinstance(entries, list):
        raise ValueError(f"Invalid manifest for seed {seed}: missing tasks list")
    match = next((row for row in entries if int(row.get("task_id", -1)) == task_id), None)
    if match is None:
        raise KeyError(f"Task {task_id} not found in FS500 manifest (seed={seed})")
    train_path = str(match["train_500_path"])
    if not Path(train_path).is_file():
        raise FileNotFoundError(f"FS500 train JSON missing for task {task_id}: {train_path}")
    out = dict(task)
    out["train_data_path"] = train_path
    out["fs500_seed"] = seed
    out["fs500_sample_size"] = int(match.get("sample_size", DEFAULT_SAMPLE_SIZE))
    out["fs500_source_train_path"] = str(match.get("source_train_path", ""))
    return out


def _load_json_list(path: Path) -> list[Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}, got {type(data).__name__}")
    return data


def generate_sampling_table(
    seed: int,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    infer_split_count: int = INFER_SPLIT_COUNT,
    infer_split_size: int = INFER_SPLIT_SIZE,
) -> dict[str, Any]:
    from config.benchmarks.UCCOTR import UCCOTR_TASKS

    rng = random.Random(int(seed))
    out_dir = seed_dir(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_rows: list[dict[str, Any]] = []
    for task in UCCOTR_TASKS:
        task_id = int(task["cur_task"])
        name = str(task["name"])
        source_path = Path(str(task["train_data_path"]))
        if not source_path.is_file():
            raise FileNotFoundError(f"Task {task_id} ({name}) train file missing: {source_path}")

        samples = _load_json_list(source_path)
        n_total = len(samples)
        k = min(int(sample_size), n_total)
        if k < n_total:
            indices = rng.sample(range(n_total), k=k)
            picked = [samples[i] for i in sorted(indices)]
        else:
            indices = list(range(n_total))
            picked = list(samples)
        if k < int(sample_size):
            print(
                f"[fs500] warning: task {task_id} ({name}) has only {n_total} samples; using all.",
                flush=True,
            )

        task_dir = out_dir / f"{task_id:02d}_{name}"
        task_dir.mkdir(parents=True, exist_ok=True)
        train_500_path = task_dir / "train_500.json"
        indices_path = task_dir / "sample_indices.json"
        train_500_path.write_text(json.dumps(picked, ensure_ascii=False, indent=2), encoding="utf-8")
        indices_path.write_text(json.dumps(indices, ensure_ascii=False, indent=2), encoding="utf-8")

        task_rows.append(
            {
                "task_id": task_id,
                "name": name,
                "source_train_path": str(source_path),
                "source_train_size": n_total,
                "sample_size": k,
                "sample_indices_path": str(indices_path),
                "train_500_path": str(train_500_path),
            }
        )

    manifest = {
        "experiment": "uccotr_fs500",
        "seed": int(seed),
        "sample_size": int(sample_size),
        "tasks": task_rows,
    }
    manifest_path(seed).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    all_task_ids = [int(row["task_id"]) for row in task_rows]
    splits: list[dict[str, Any]] = []
    for split_id in range(int(infer_split_count)):
        split_rng = random.Random(int(seed) + 10_000 + split_id)
        fs500_tasks = sorted(split_rng.sample(all_task_ids, k=int(infer_split_size)))
        full_tasks = sorted(set(all_task_ids) - set(fs500_tasks))
        splits.append(
            {
                "split_id": split_id,
                "seed": int(seed),
                "split_seed": int(seed) + 10_000 + split_id,
                "fs500_checkpoint_tasks": fs500_tasks,
                "full_checkpoint_tasks": full_tasks,
                "description": (
                    f"Eval tasks {fs500_tasks} with same_fs500 Task18 checkpoint; "
                    f"others with full same Task18 checkpoint."
                ),
            }
        )
    infer_payload = {"seed": int(seed), "splits": splits}
    infer_splits_path(seed).write_text(json.dumps(infer_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"manifest": manifest, "infer_splits": infer_payload}
