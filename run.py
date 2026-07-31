#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import shlex
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional


PROJECT_ROOT = Path(__file__).resolve().parent

from config.backbone.registry import (
    apply_checkpoint_suffix_to_task,
    get_backbone_id,
    get_checkpoint_suffix,
    get_default_conv_mode,
    get_paths,
    get_train_backbone_flags,
    resolve_backbone_id,
)

DEFAULT_CONV_MODE = get_default_conv_mode()


def _run_stamp() -> str:
    # month/day/hour/min/sec to distinguish runs and match nohup log names
    return datetime.now().strftime("%m-%d-%H-%M-%S")


def _progress_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _wandb_run_name(*, dataset: str, method: str, task_id: int, stamp: str | None = None) -> str:
    """Human-readable W&B run name: ``{dataset}_{method}_task{id}_{stamp}``."""
    ts = stamp or _run_stamp()
    safe_ds = re.sub(r"[^\w\-]+", "_", str(dataset).strip())
    safe_method = re.sub(r"[^\w\-]+", "", str(method).strip().lower())
    return f"{safe_ds}_{safe_method}_task{int(task_id)}_{ts}"


def _train_env_with_wandb_name(base_env: dict[str, str], run_name: str | None) -> dict[str, str]:
    """Copy env and set ``WANDB_NAME`` when W&B is enabled."""
    if not run_name:
        return base_env
    cfg = _load_run_config()
    if not cfg.get("WANDB_ENABLED", False):
        return base_env
    env = dict(base_env)
    env["WANDB_NAME"] = run_name
    return env


def _eval_strategy_cli_args(value: str = "no") -> list[str]:
    try:
        from transformers import TrainingArguments

        fields = getattr(TrainingArguments, "__dataclass_fields__", {})
        if "eval_strategy" in fields:
            return ["--eval_strategy", value]
    except Exception:
        pass
    return ["--evaluation_strategy", value]


def _load_run_config() -> dict:
    try:
        from config import run_config  # type: ignore

        return {
            "TRAIN_DEFAULTS": getattr(run_config, "TRAIN_DEFAULTS", {}) or {},
            "TRAIN_FLAG_OVERRIDES": getattr(run_config, "TRAIN_FLAG_OVERRIDES", {}) or {},
            "TRAIN_EXTRA_ARGS": getattr(run_config, "TRAIN_EXTRA_ARGS", []) or [],
            "INFER_DEFAULTS": getattr(run_config, "INFER_DEFAULTS", {}) or {},
            "WANDB_ENABLED": getattr(run_config, "WANDB_ENABLED", False),
            "WANDB_PROJECT": getattr(run_config, "WANDB_PROJECT", "prism"),
            "WANDB_ENTITY": getattr(run_config, "WANDB_ENTITY", None),
        }
    except Exception:
        return {
            "TRAIN_DEFAULTS": {},
            "TRAIN_FLAG_OVERRIDES": {},
            "TRAIN_EXTRA_ARGS": [],
            "INFER_DEFAULTS": {},
        }


def _load_method_config(method: str) -> dict:
    try:
        mod = __import__(f"config.methods.{method}", fromlist=["*"])
        return {
            "TRAIN_FLAG_OVERRIDES": getattr(mod, "TRAIN_FLAG_OVERRIDES", {}) or {},
            "TRAIN_EXTRA_ARGS": getattr(mod, "TRAIN_EXTRA_ARGS", []) or [],
            "INFER_DEFAULTS": getattr(mod, "INFER_DEFAULTS", {}) or {},
            "TRAIN_BATCH_SIZES": getattr(mod, "TRAIN_BATCH_SIZES", {}) or {},
            "TRAIN_GRADIENT_ACCUMULATION_STEPS": getattr(
                mod, "TRAIN_GRADIENT_ACCUMULATION_STEPS", None
            ),
            "TRAIN_GLOBAL_BATCH_SIZE": getattr(mod, "TRAIN_GLOBAL_BATCH_SIZE", {}) or {},
        }
    except Exception:
        return {
            "TRAIN_FLAG_OVERRIDES": {},
            "TRAIN_EXTRA_ARGS": [],
            "INFER_DEFAULTS": {},
            "TRAIN_BATCH_SIZES": {},
            "TRAIN_GRADIENT_ACCUMULATION_STEPS": None,
            "TRAIN_GLOBAL_BATCH_SIZE": {},
        }


def _count_gpus(gpus: str) -> int:
    ids = [p.strip() for p in str(gpus).split(",") if p.strip()]
    return max(1, len(ids))


def _lookup_benchmark_task_value(
    table: int | dict | None,
    *,
    benchmark: str,
    task_id: int,
) -> int | None:
    """Resolve scalar or ``{benchmark: int|{task_id: int}}`` tables."""
    if table is None:
        return None
    if isinstance(table, int):
        return int(table)
    if not isinstance(table, dict):
        return None
    raw = table.get(benchmark)
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, dict):
        val = raw.get(task_id)
        return int(val) if val is not None else None
    return None


def _resolve_gradient_accumulation_steps(
    *,
    gas_spec: int | dict | None,
    global_batch_spec: int | dict | None,
    benchmark: str,
    task_id: int,
    per_device_batch_size: int,
    num_gpus: int,
    task_fallback_global_batch: int | None,
    method: str,
) -> int:
    """
    Resolve ``--gradient_accumulation_steps`` from method config.

    - Direct int (>0): use as-is.
    - ``-1``: ``global_batch // actual_batch`` where
      ``actual_batch = per_device_train_batch_size * num_gpus``.
    """
    gas = _lookup_benchmark_task_value(gas_spec, benchmark=benchmark, task_id=task_id)
    if gas is None:
        gas = 1
    if gas != -1:
        if gas < 1:
            raise SystemExit(
                f"Invalid TRAIN_GRADIENT_ACCUMULATION_STEPS={gas!r} for "
                f"benchmark={benchmark!r} task_id={task_id!r} (method={method!r}). "
                "Use a positive integer or -1 for auto."
            )
        return int(gas)

    global_batch = _lookup_benchmark_task_value(
        global_batch_spec, benchmark=benchmark, task_id=task_id
    )
    if global_batch is None:
        global_batch = task_fallback_global_batch
    if global_batch is None:
        raise SystemExit(
            f"TRAIN_GRADIENT_ACCUMULATION_STEPS=-1 requires TRAIN_GLOBAL_BATCH_SIZE in "
            f"config/methods/{method}.py or 'batch_size' on the benchmark task "
            f"(benchmark={benchmark!r} task_id={task_id!r})."
        )

    actual_batch = int(per_device_batch_size) * int(num_gpus)
    if actual_batch <= 0:
        raise SystemExit(
            f"Invalid actual batch size {actual_batch} "
            f"(per_device={per_device_batch_size}, gpus={num_gpus})."
        )
    if global_batch % actual_batch != 0:
        raise SystemExit(
            f"TRAIN_GLOBAL_BATCH_SIZE={global_batch} is not divisible by actual batch "
            f"{actual_batch} (= per_device {per_device_batch_size} × {num_gpus} gpus) "
            f"for benchmark={benchmark!r} task_id={task_id!r} (method={method!r})."
        )
    return global_batch // actual_batch


def _parse_task_ids(values: Iterable[str]) -> list[int]:
    ids: list[int] = []
    for v in values:
        try:
            ids.append(int(v))
        except ValueError as e:
            raise SystemExit(f"Invalid task id: {v}") from e
    if not ids:
        raise SystemExit("No tasks specified.")
    return ids


def _resolve_post_eval_task_ids(
    trained_task_ids: list[int],
    explicit: list[str] | None,
) -> list[int]:
    """Default CL eval: all tasks from 0 through the last trained task id."""
    if explicit:
        return _parse_task_ids(explicit)
    hi = max(int(t) for t in trained_task_ids)
    return list(range(0, hi + 1))


def _run_post_eval_if_requested(
    train_args: argparse.Namespace,
    *,
    trained_task_ids: list[int],
    train_rc: int,
) -> int:
    """Run infer+eval after a successful training job when ``--post-eval`` is set."""
    if train_rc != 0:
        return train_rc
    if not bool(getattr(train_args, "post_eval", False)):
        return 0

    cfg = _load_run_config()
    infer_defaults = dict(cfg.get("INFER_DEFAULTS", {}))
    eval_task_ids = _resolve_post_eval_task_ids(
        trained_task_ids,
        getattr(train_args, "post_eval_tasks", None),
    )
    checkpoint_task = str(max(int(t) for t in trained_task_ids))

    post_eval_accel = getattr(train_args, "post_eval_accel", None)
    if post_eval_accel is None:
        post_eval_accel = bool(infer_defaults.get("accel_eval", False))

    print(
        "[post-eval] Training finished successfully. "
        f"Starting infer+eval on tasks {eval_task_ids} "
        f"with checkpoint_task={checkpoint_task}.",
        flush=True,
    )

    infer_args = argparse.Namespace(
        tasks=[str(t) for t in eval_task_ids],
        benchmark=str(train_args.benchmark),
        gpus=str(train_args.gpus),
        checkpoint_task=checkpoint_task,
        checkpoint_suffix=get_checkpoint_suffix(
            _resolve_backbone_context(getattr(train_args, "backbone", None))[0]
        ),
        model_path="",
        stage=str(infer_defaults.get("stage", "last")),
        temperature=str(infer_defaults.get("temperature", "0")),
        conv_mode=DEFAULT_CONV_MODE,
        method=str(train_args.method),
        backbone=getattr(train_args, "backbone", None),
        batch_size=None,
        use_sub_dataset=bool(getattr(train_args, "use_sub_dataset", False)),
        load_4bit=None,
        load_8bit=None,
        accel_eval=bool(post_eval_accel),
        debug=bool(getattr(train_args, "debug", False)),
    )
    return cmd_infer(infer_args)


def _benchmark_dir_name(benchmark: str) -> str:
    benchmark = benchmark.lower()
    if benchmark == "coin":
        return "CoIN"
    elif benchmark == "coin_diverse":
        return "CoIN_Diverse"
    elif benchmark == "coin_10type":
        return "CoIN_10Type"
    elif benchmark == "coin_10type_gqa_instr_eval":
        return "CoIN_10Type_GQAInstrEval"
    elif benchmark == "coin_10type_textvqa_instr_eval":
        return "CoIN_10Type_TextVQAInstrEval"
    elif benchmark == "ucit":
        return "UCIT"
    elif benchmark == "tfp":
        return "TFP"
    elif benchmark == "tfpv2":
        return "TFPv2"
    elif benchmark == "tfpv3":
        return "TFPv3"
    elif benchmark == "tfpv3_tqa":
        return "TFPv3_TQA"
    elif benchmark.lower() in ("uccotr", "uccotr_fs500"):
        return "UCCOTR"
    elif benchmark.lower() == "uccotr_tfp":
        return "UCCOTR_TFP"
    elif benchmark.lower() == "uccotr_tfp_acl_50k":
        return "UCCOTR_TFP_ACL_50K"
    elif benchmark.lower() == "uccotr_tfp_acl_full":
        return "UCCOTR_TFP_ACL_FULL"
    else:
        return benchmark


def _benchmark_family(benchmark: str) -> str:
    """Resolve a data variant to the family that owns method hyperparameters."""
    name = str(benchmark).strip().lower()
    try:
        from config.benchmarks import BENCHMARK_FAMILIES

        return str(BENCHMARK_FAMILIES.get(name, name))
    except Exception:
        return name


def _method_dir_name(method: str) -> str:
    # keep dir names stable and simple
    return str(method).strip().lower()


def _result_task_dir_name(benchmark: str, task: dict) -> str:
    """Result folder name; UCCOTR uses ``{task_id:02d}_{name}`` for ordered browsing."""
    if str(benchmark).lower() in (
        "tfp",
        "tfpv2",
        "tfpv3",
        "tfpv3_tqa",
        "uccotr",
        "uccotr_tfp",
        "uccotr_tfp_acl_50k",
        "uccotr_tfp_acl_full",
    ):
        return f"{int(task['cur_task']):02d}_{task['name']}"
    return str(task["name"]).strip()


def _format_task_id_range(task_ids: list[int]) -> str:
    """Compact task-id range for log folder names, e.g. ``0-19`` or ``0_2_5``."""
    ids = sorted(set(int(i) for i in task_ids))
    if len(ids) == 1:
        return str(ids[0])
    if ids == list(range(ids[0], ids[-1] + 1)):
        return f"{ids[0]}-{ids[-1]}"
    return "_".join(str(i) for i in ids)


def _infer_output_log_dir(
    *,
    backbone_id: str,
    benchmark: str,
    method: str,
) -> Path:
    return (
        PROJECT_ROOT
        / "output"
        / get_backbone_id(backbone_id)
        / "infer"
        / str(benchmark).strip().lower()
        / _method_dir_name(method)
    )


def _resolve_infer_log_path(
    *,
    backbone_id: str,
    benchmark: str,
    method: str,
    y: str,
    task_id: int,
    task_ids: list[int],
    stamp: str,
    is_zeroshot: bool,
) -> Path:
    """
    Infer run log path.

    UCCOTR multi-task runs: ``{y}_to_{range}_{stamp}/{y}_to_{task}.txt``
    Single-task (or non-UCCOTR): flat ``{y}_to_{task}_{stamp}.txt``
    """
    base = _infer_output_log_dir(backbone_id=backbone_id, benchmark=benchmark, method=method)
    if is_zeroshot:
        single_name = f"to_{task_id}_{stamp}.txt"
        multi_dir = f"to_{_format_task_id_range(task_ids)}_{stamp}"
        multi_file = f"to_{task_id}.txt"
    else:
        single_name = f"{y}_to_{task_id}_{stamp}.txt"
        multi_dir = f"{y}_to_{_format_task_id_range(task_ids)}_{stamp}"
        multi_file = f"{y}_to_{task_id}.txt"

    if str(benchmark).lower() in ("uccotr", "uccotr_tfp") and len(task_ids) > 1:
        log_dir = base / multi_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / multi_file
    return base / single_name


def _infer_result_dir(
    paths: dict,
    *,
    benchmark: str,
    method: str,
    task_name: str,
    stage: str,
    backbone_id: str,
    run_stamp: str | None = None,
) -> Path:
    """
    Inference / eval result directory::

        RESULT_DIR/<BACKBONE_ID>/<Benchmark>/<method>/<run_stamp>/<dataset_task>/<stage>/
    """
    base = (
        Path(paths["RESULT_DIR"])
        / get_backbone_id(backbone_id)
        / _benchmark_dir_name(benchmark)
        / _method_dir_name(method)
    )
    if run_stamp:
        base = base / str(run_stamp).strip()
    return base / str(task_name).strip() / str(stage).strip()


def _method_checkpoint_path(checkpoint_dir: str, benchmark: str, method: str, ckpt_name: str) -> Path:
    """
    New layout:
      CHECKPOINT_DIR/<Benchmark>/<method>/<TaskX_suffix>

    Backward compatible with old layout:
      CHECKPOINT_DIR/<Benchmark>/<TaskX_suffix>
    """
    benchmark_dir = _benchmark_dir_name(benchmark)
    method_dir = _method_dir_name(method)
    return Path(checkpoint_dir) / benchmark_dir / method_dir / ckpt_name


def _legacy_checkpoint_path(checkpoint_dir: str, benchmark: str, ckpt_name: str) -> Path:
    benchmark_dir = _benchmark_dir_name(benchmark)
    return Path(checkpoint_dir) / benchmark_dir / ckpt_name


def _resolve_paths(backbone: str | None = None) -> dict[str, str]:
    return get_paths(backbone)


def _resolve_backbone_context(backbone: str | None = None) -> tuple[str, dict[str, str]]:
    bid = resolve_backbone_id(backbone)
    paths = get_paths(bid)
    return bid, paths


def _resolve_method_checkpoint(
    checkpoint_dir: str, benchmark: str, method: str, ckpt_basename: str, *, suffix: str | None = None
) -> Path:
    """Pick first existing checkpoint among method layout + legacy layout."""
    active_suffix = suffix or get_checkpoint_suffix()
    candidates: list[Path] = []
    candidates.append(_method_checkpoint_path(checkpoint_dir, benchmark, method, ckpt_basename))
    if ckpt_basename.endswith(f"{active_suffix}_lora"):
        strip_lora = ckpt_basename[: -len("_lora")]
        candidates.append(_method_checkpoint_path(checkpoint_dir, benchmark, method, strip_lora))
    elif ckpt_basename.endswith(active_suffix) and "_lora" not in ckpt_basename:
        legacy_name = ckpt_basename.replace(active_suffix, f"{active_suffix}_lora")
        candidates.append(_method_checkpoint_path(checkpoint_dir, benchmark, method, legacy_name))
    candidates.append(_legacy_checkpoint_path(checkpoint_dir, benchmark, ckpt_basename))
    if ckpt_basename.endswith(f"{active_suffix}_lora"):
        strip_lora = ckpt_basename[: -len("_lora")]
        candidates.append(_legacy_checkpoint_path(checkpoint_dir, benchmark, strip_lora))
    elif ckpt_basename.endswith(active_suffix) and "_lora" not in ckpt_basename:
        legacy_name = ckpt_basename.replace(active_suffix, f"{active_suffix}_lora")
        candidates.append(_legacy_checkpoint_path(checkpoint_dir, benchmark, legacy_name))
    seen: set[str] = set()
    unique: list[Path] = []
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Checkpoint path does not exist. Tried:\n  "
        + "\n  ".join(str(p) for p in unique)
        + f"\n(benchmark={benchmark!r}, method={method!r}, basename={ckpt_basename!r})"
    )


def _resolve_previous_task_checkpoint(
    task: dict,
    *,
    benchmark: str,
    method: str,
    ckpt_root: str,
    suffix: str | None = None,
) -> str:
    """Resolve ``previous_task`` for training; honor ``previous_task_import`` fallback."""
    prev_name = Path(str(task["previous_task"])).name
    try:
        return str(
            _resolve_method_checkpoint(
                ckpt_root, benchmark, method, prev_name, suffix=suffix
            )
        )
    except FileNotFoundError:
        import_spec = task.get("previous_task_import")
        if not isinstance(import_spec, dict):
            raise
        fb_bm = str(import_spec.get("benchmark", "")).strip().lower()
        fb_task = import_spec.get("cur_task")
        if not fb_bm or fb_task is None:
            raise
        fb_name = f"Task{int(fb_task)}{suffix or get_checkpoint_suffix()}"
        return str(
            _resolve_method_checkpoint(
                ckpt_root, fb_bm, method, fb_name, suffix=suffix
            )
        )


def _ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _log_line(msg: str, *, log_file: Path, mirror: bool, lock: threading.Lock | None = None) -> None:
    _ensure_parent(log_file)
    line = msg if msg.endswith("\n") else msg + "\n"
    if lock:
        with lock:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line)
            if mirror:
                sys.stdout.write(line)
                sys.stdout.flush()
    else:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line)
        if mirror:
            sys.stdout.write(line)
            sys.stdout.flush()


def _apply_flag_overrides(cmd: list[str], overrides: dict) -> list[str]:
    """
    Override flags in a flat argv list.

    - For "--flag value": replace value if flag exists, else append.
    - For value==True: ensure flag exists (no value).
    - For value==False/None: do nothing.
    """
    out = list(cmd)
    for flag, value in (overrides or {}).items():
        if value is False or value is None:
            continue
        if value is True:
            if flag not in out:
                out.append(str(flag))
            continue

        value_s = str(value)
        try:
            i = out.index(str(flag))
        except ValueError:
            out.extend([str(flag), value_s])
            continue

        if i + 1 >= len(out):
            out.append(value_s)
        else:
            out[i + 1] = value_s
    return out


def _append_args(cmd: list[str], extra: list[str]) -> list[str]:
    if not extra:
        return cmd
    return [*cmd, *[str(x) for x in extra]]


def _tee_run(cmd: list[str], *, cwd: Path, env: dict[str, str], log_file: Path, mirror: bool) -> int:
    """
    Run a command and tee *all* stdout/stderr into log_file.

    For multi-process launchers (e.g. deepspeed), piping at the OS level is more reliable
    than capturing via Python's stdout=PIPE.
    """
    _ensure_parent(log_file)
    cmd_str = " ".join(shlex.quote(str(x)) for x in cmd)
    log_str = shlex.quote(str(log_file))
    if mirror:
        bash_cmd = f"set -o pipefail; ({cmd_str}) 2>&1 | tee -a {log_str}"
    else:
        bash_cmd = f"set -o pipefail; ({cmd_str}) >> {log_str} 2>&1"

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("COMMAND: " + cmd_str + "\n\n")

    proc = subprocess.run(
        ["bash", "-lc", bash_cmd],
        cwd=str(cwd),
        env=env,
    )
    return int(proc.returncode)


def _stream_run(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    log_file: Path,
    lock: threading.Lock | None = None,
    mirror: bool = False,
) -> int:
    """
    Stream a subprocess' stdout/stderr to both console and log_file.

    This is used for python inference/eval subprocesses where stdout=PIPE is reliable.
    """
    _ensure_parent(log_file)
    cmd_str = " ".join(shlex.quote(str(x)) for x in cmd)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\nCOMMAND: " + cmd_str + "\n\n")
        f.flush()

        proc = subprocess.Popen(
            [str(x) for x in cmd],
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if lock:
                with lock:
                    if mirror:
                        sys.stdout.write(line)
                    f.write(line)
                    f.flush()
            else:
                if mirror:
                    sys.stdout.write(line)
                f.write(line)
                f.flush()
        return int(proc.wait())


def _load_dotenv_into(env: dict[str, str], dotenv_path: Path) -> None:
    """Load KEY=VALUE lines from `.env` without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in env:
            env[key] = value


def _apply_wandb_env(env: dict[str, str]) -> None:
    cfg = _load_run_config()
    if not cfg.get("WANDB_ENABLED", False):
        return
    env.setdefault("WANDB_PROJECT", str(cfg.get("WANDB_PROJECT", "prism")))
    entity = cfg.get("WANDB_ENTITY")
    if entity:
        env.setdefault("WANDB_ENTITY", str(entity))


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    _load_dotenv_into(env, PROJECT_ROOT / ".env")
    _apply_wandb_env(env)
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

    raw_threads = str(env.get("PRISM_TRAIN_CPU_THREADS", "1")).strip() or "1"
    try:
        train_cpu_threads = max(1, int(raw_threads))
    except ValueError:
        train_cpu_threads = 1
    thread_value = str(train_cpu_threads)
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "MAX_JOBS",
    ):
        env[name] = thread_value
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def _resolve_fs500_seed(args: argparse.Namespace) -> int | None:
    raw = getattr(args, "fs500_seed", None)
    if raw is not None:
        return int(raw)
    env = os.environ.get("PRISM_FS500_SEED", "").strip()
    return int(env) if env else None


def _apply_fs500_seed_env(args: argparse.Namespace) -> None:
    seed = _resolve_fs500_seed(args)
    if seed is not None:
        os.environ["PRISM_FS500_SEED"] = str(int(seed))


def _get_task_config(
    benchmark: str,
    task_id: int,
    *,
    use_sub_dataset: bool,
    backbone: str | None = None,
    fs500_seed: int | None = None,
) -> dict:
    from config.benchmarks import BENCHMARKS  # type: ignore
    from utils.sub_dataset import apply_use_sub_dataset_to_task  # type: ignore

    if benchmark not in BENCHMARKS:
        raise SystemExit(f"Benchmark '{benchmark}' not found. Available: {list(BENCHMARKS.keys())}")
    tasks = BENCHMARKS[benchmark]
    if task_id < 0 or task_id >= len(tasks):
        raise SystemExit(f"Task {task_id} not in benchmark '{benchmark}' (0-{len(tasks)-1})")
    raw = dict(tasks[task_id])
    raw = apply_checkpoint_suffix_to_task(raw, get_checkpoint_suffix(backbone))
    raw = apply_use_sub_dataset_to_task(raw, use_sub_dataset=use_sub_dataset, benchmark=benchmark)
    if str(benchmark).strip().lower() == "uccotr_fs500":
        from utils.fs500_experiment import apply_fs500_train_path, fs500_seed_from_env

        seed = int(fs500_seed) if fs500_seed is not None else fs500_seed_from_env()
        raw = apply_fs500_train_path(raw, seed=seed)
    if raw.get("cur_task") == 0 and raw.get("previous_task") is None:
        raw["pretrain_mm_mlp_adapter"] = get_paths(backbone)["PRETRAIN_MM_PROJECTOR"]
    return raw


def _task_image_folder(task: dict) -> str:
    folder = task.get("image_folder")
    if not folder:
        raise SystemExit(
            f"Task {task.get('name', task.get('cur_task'))!r} missing 'image_folder'. "
            "Set it in config/benchmarks/<benchmark>.py."
        )
    return str(folder)


def _apply_question_file_override(task: dict, override: str | None) -> dict:
    if not override:
        return task
    path = Path(os.path.expanduser(str(override))).resolve()
    if not path.exists():
        raise SystemExit(f"--question-file-override does not exist: {path}")
    out = dict(task)
    out["test_data_path"] = str(path)
    out["question_file_override"] = str(path)
    return out


def _build_train_command(
    task: dict,
    *,
    gpus: str,
    port: int,
    method: str,
    paths: dict,
    batch_size: int,
    gradient_accumulation_steps: int,
    benchmark: str,
    backbone: str,
    train_precision: str | None = None,
    run_name: str | None = None,
    accel_in_memory_carryover: bool = False,
) -> list[str]:
    from config.backbone.registry import train_precision_cli_args
    from config.benchmarks import BENCHMARK_TASK_NUM  # type: ignore

    bm = (benchmark or "coin").strip().lower()
    task_num_override = str(os.environ.get("PRISM_TRAIN_TASK_NUM_OVERRIDE", "")).strip()
    task_num = int(task_num_override) if task_num_override else BENCHMARK_TASK_NUM.get(bm)
    if task_num is None:
        raise SystemExit(f"Unknown benchmark {bm!r} for task_num (not in BENCHMARK_TASK_NUM).")

    bb_flags = get_train_backbone_flags(backbone)

    deepspeed_bin = str(Path(sys.executable).parent / "deepspeed")
    cmd = [
        deepspeed_bin,
        f"--include=localhost:{gpus}",
        f"--master_port={port}",
        "backbone/shared/train/train_mem.py",
        "--deepspeed",
        paths["DEEPSPEED_CONFIG"],
        "--lora_enable",
        "True",
        "--backbone",
        resolve_backbone_id(backbone),
        "--benchmark",
        bm,
        "--task_num",
        str(int(task_num)),
        "--model_name_or_path",
        paths["BASE_MODEL_PATH"],
        "--freeze_mm_mlp_adapter",
        "True",
        "--version",
        bb_flags.get("version", "v1"),
        "--data_path",
        str(task["train_data_path"]),
        "--image_folder",
        _task_image_folder(task),
        "--vision_tower",
        paths["VISION_TOWER_PATH"],
        "--routing_vision_tower",
        paths["ROUTING_VISION_TOWER_PATH"],
        "--text_tower",
        paths["CLIP_PATH"],
        "--cur_task",
        str(task["cur_task"]),
        "--mm_projector_type",
        bb_flags.get("mm_projector_type", "mlp2x_gelu"),
        "--mm_vision_select_layer",
        bb_flags.get("mm_vision_select_layer", "-2"),
        "--mm_use_im_start_end",
        bb_flags.get("mm_use_im_start_end", "False"),
        "--mm_use_im_patch_token",
        bb_flags.get("mm_use_im_patch_token", "False"),
        "--image_aspect_ratio",
        bb_flags.get("image_aspect_ratio", "pad"),
        "--group_by_modality_length",
        "True",
        *train_precision_cli_args(precision=train_precision),
        "--output_dir",
        str(task["output_dir"]),
        "--num_train_epochs",
        "1",
        "--per_device_train_batch_size",
        str(int(batch_size)),
        "--per_device_eval_batch_size",
        str(int(batch_size)),
        "--gradient_accumulation_steps",
        str(int(gradient_accumulation_steps)),
        *_eval_strategy_cli_args("no"),
        "--save_strategy",
        "epoch",
        "--learning_rate",
        bb_flags.get("learning_rate", "2e-4"),
        "--weight_decay",
        "0.",
        "--warmup_ratio",
        "0.03",
        "--lr_scheduler_type",
        "cosine",
        "--logging_steps",
        "1",
        "--tf32",
        "True",
        "--model_max_length",
        "2048",
        "--gradient_checkpointing",
        "True",
        "--dataloader_num_workers",
        "4",
        "--lazy_preprocess",
        "True",
        "--report_to",
        "none",
        "--method",
        method,
    ]
    if run_name:
        cmd.extend(["--run_name", str(run_name)])

    # Task0 uses pretrain projector; others load previous task checkpoint.
    # accel_in_memory_carryover: later tasks in one --accel-train job reuse GPU weights.
    if accel_in_memory_carryover:
        pass
    elif "pretrain_mm_mlp_adapter" in task:
        cmd.extend(["--pretrain_mm_mlp_adapter", str(task["pretrain_mm_mlp_adapter"])])
    elif task.get("previous_task"):
        cmd.extend(["--previous_task_model_path", str(task["previous_task"])])
    else:
        raise SystemExit("Task config missing 'pretrain_mm_mlp_adapter' or 'previous_task'.")

    return [str(x) for x in cmd]


def _train_script_args_from_command(cmd: list[str]) -> list[str]:
    """Return argv passed to the train script from a DeepSpeed command."""
    for i, part in enumerate(cmd):
        if str(part).endswith("backbone/shared/train/train_mem.py"):
            return [str(x) for x in cmd[i + 1 :]]
    raise ValueError("Could not locate backbone/shared/train/train_mem.py in train command")


def _validate_accel_train_sequence(task_specs: list[dict]) -> None:
    """Persistent training can skip reloads only for contiguous CL tasks."""
    if not task_specs:
        raise SystemExit("No tasks specified for --accel-train.")
    prev = int(task_specs[0]["cur_task"])
    for spec in task_specs[1:]:
        cur = int(spec["cur_task"])
        if cur != prev + 1:
            raise SystemExit(
                "--accel-train requires contiguous task order because later tasks reuse "
                f"in-memory weights. Got cur_task sequence break: {prev} -> {cur}. "
                "Use the old path without --accel-train for non-contiguous training."
            )
        prev = cur


def _run_accel_train(
    *,
    args: argparse.Namespace,
    task_ids: list[int],
    env: dict[str, str],
    backbone_id: str,
    paths: dict,
    ckpt_suffix: str,
    stamp: str,
    flag_overrides: dict,
    extra_args: list[str],
    batch_sizes: dict,
    gas_spec,
    global_batch_spec,
    num_gpus: int,
    mirror: bool,
) -> int:
    """Launch one DeepSpeed job that trains all tasks sequentially in-process."""
    from config.backbone.registry import resolve_train_precision

    train_prec = getattr(args, "train_precision", None) or resolve_train_precision()
    task_specs: list[dict] = []
    ckpt_root = paths["CHECKPOINT_DIR"]

    for task_id in task_ids:
        task = _get_task_config(
            args.benchmark,
            task_id,
            use_sub_dataset=bool(args.use_sub_dataset),
            backbone=backbone_id,
            fs500_seed=_resolve_fs500_seed(args),
        )
        bs = None
        bench_bs: dict = {}
        if isinstance(batch_sizes, dict):
            raw_bs = batch_sizes.get(_benchmark_family(args.benchmark))
            if isinstance(raw_bs, dict):
                bench_bs = raw_bs
                bs = bench_bs.get(task_id)
        if bs is None:
            bs = task.get("batch_size")
        if bs is None:
            try:
                from config.benchmarks import BENCHMARKS

                n_tasks = len(BENCHMARKS.get(args.benchmark, []))
            except Exception:
                n_tasks = 0
            keys_hint = sorted(bench_bs.keys()) if bench_bs else []
            idx_range = f"0..{n_tasks - 1}" if n_tasks > 0 else "?"
            raise SystemExit(
                f"Missing batch_size for benchmark={args.benchmark!r} task_id={task_id!r} "
                f"(method={args.method!r}). "
                f"Define TRAIN_BATCH_SIZES['{args.benchmark}'][{task_id}] in "
                f"config/methods/{args.method}.py "
                f"(this benchmark has {n_tasks} tasks, indices {idx_range}; "
                f"configured keys for this benchmark: {keys_hint}). "
                f"Alternatively set 'batch_size' on the task in config/benchmarks/*."
            )

        ckpt_name = f"Task{task['cur_task']}{ckpt_suffix}"
        task = dict(task)
        task["output_dir"] = str(
            _method_checkpoint_path(ckpt_root, args.benchmark, args.method, ckpt_name)
        )
        accel_carryover = task_id != task_ids[0]
        if accel_carryover:
            # Same DeepSpeed job already holds weights from the prior task in this plan.
            task.pop("previous_task", None)
            task.pop("previous_task_import", None)
        elif task.get("previous_task"):
            task["previous_task"] = _resolve_previous_task_checkpoint(
                task,
                benchmark=args.benchmark,
                method=args.method,
                ckpt_root=ckpt_root,
                suffix=ckpt_suffix,
            )

        grad_acc = _resolve_gradient_accumulation_steps(
            gas_spec=gas_spec,
            global_batch_spec=global_batch_spec,
            benchmark=args.benchmark,
            task_id=task_id,
            per_device_batch_size=int(bs),
            num_gpus=num_gpus,
            task_fallback_global_batch=task.get("batch_size"),
            method=args.method,
        )
        actual_batch = int(bs) * num_gpus
        global_batch = actual_batch * grad_acc

        run_name = _wandb_run_name(
            dataset=str(task.get("name", task_id)),
            method=args.method,
            task_id=task_id,
            stamp=stamp,
        )
        cmd = _build_train_command(
            task,
            gpus=args.gpus,
            port=args.port,
            method=args.method,
            paths=paths,
            batch_size=int(bs),
            gradient_accumulation_steps=grad_acc,
            benchmark=args.benchmark,
            backbone=backbone_id,
            train_precision=train_prec,
            run_name=run_name,
            accel_in_memory_carryover=accel_carryover,
        )
        cmd = _apply_flag_overrides(cmd, flag_overrides)
        cmd = _append_args(cmd, extra_args)

        task_specs.append(
            {
                "task_id": int(task_id),
                "cur_task": int(task["cur_task"]),
                "name": str(task.get("name", task_id)),
                "output_dir": str(task["output_dir"]),
                "train_data_path": str(task["train_data_path"]),
                "image_folder": _task_image_folder(task),
                "batch_size": int(bs),
                "gradient_accumulation_steps": int(grad_acc),
                "actual_batch": int(actual_batch),
                "global_batch": int(global_batch),
                "wandb_run_name": run_name,
                "accel_in_memory_carryover": bool(accel_carryover),
                "train_args": _train_script_args_from_command(cmd),
            }
        )

    _validate_accel_train_sequence(task_specs)

    log_path = (
        PROJECT_ROOT
        / "output"
        / get_backbone_id(backbone_id)
        / "train"
        / args.benchmark
        / args.method
        / "accel_train"
        / f"run_{stamp}.txt"
    )
    plan_path = log_path.with_name(f"run_{stamp}_plan.json")
    _ensure_parent(plan_path)
    plan = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "benchmark": str(args.benchmark),
        "method": str(args.method),
        "backbone": str(backbone_id),
        "gpus": str(args.gpus),
        "port": int(args.port),
        "train_precision": str(train_prec),
        "task_count": len(task_specs),
        "tasks": task_specs,
        "log_path": str(log_path),
    }
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    _log_line(
        f"ACCEL_TRAIN method={args.method} benchmark={args.benchmark} tasks={task_ids}",
        log_file=log_path,
        mirror=mirror,
    )
    _log_line(f"TRAIN_PRECISION={train_prec}", log_file=log_path, mirror=mirror)
    _log_line(f"plan: {plan_path}", log_file=log_path, mirror=mirror)
    for spec in task_specs:
        _log_line(
            "TASK "
            f"{spec['task_id']} {spec['name']} cur_task={spec['cur_task']} "
            f"per_device_batch={spec['batch_size']} grad_acc={spec['gradient_accumulation_steps']} "
            f"actual_batch={spec['actual_batch']} global_batch={spec['global_batch']} "
            f"output={spec['output_dir']} wandb={spec.get('wandb_run_name', '-')}",
            log_file=log_path,
            mirror=mirror,
        )

    deepspeed_bin = str(Path(sys.executable).parent / "deepspeed")
    cmd = [
        deepspeed_bin,
        f"--include=localhost:{args.gpus}",
        f"--master_port={args.port}",
        "backbone/shared/train/accel_train.py",
        "--accel-train-plan",
        str(plan_path),
    ]
    # W&B name is per-task via --run_name inside the plan; avoid a single global WANDB_NAME.
    return _tee_run(cmd, cwd=PROJECT_ROOT, env=env, log_file=log_path, mirror=mirror)


# ===== Inference/Evaluation (ported from tools/eval_task.py) =====
INFERENCE_METHOD_MAP = {"ScienceQA": "scienceqa"}
EVAL_TASK_MAP = {
    "ScienceQA": "scienceqa",
    "TextVQA": "textvqa",
    "ImageNet": "imagenet",
    "ImageNet200_1": "imagenet",
    "ImageNet200_2": "imagenet",
    "ImageNet200_3": "imagenet",
    "ImageNet200_4": "imagenet",
    "ImageNet200_5": "imagenet",
    "GQA": "gqa_coin",
    "VizWiz": "vizwiz",
    "Grounding": "grounding",
    "VQAv2": "vqav2",
    "OCRVQA": "ocrvqa",
    "ImageNet-R": "imagenetr",
    "ArxivQA": "arxivqa",
    "IconQA": "iconqa",
    "CLEVR": "clevr",
    "Flickr30k": "flickr30k",
    "Vizcap": "vizcap",
    "ChartQA": "chartqa",
    "DocVQA": "docvqa",
    "DocVQA_v2": "tfp",
    "InfographicVQA": "infographicvqa",
    "PMCVQA": "pmcvqa",
    "Roadside": "roadside",
    "ChemVQA": "chemvqa",
    "FloodNetVQA": "floodnetvqa",
    "AI2D": "tfp",
    "AI2D_v2": "tfp",
    "AOKVQA": "tfp",
    "OKVQA": "tfp",
    "ArtVQA": "tfp",
    "FashionVQA": "tfp",
    "FoodVQA": "tfp",
    "MathVista": "tfp",
    "MathVista_v2": "tfp",
    "PathVQA": "tfp",
    "PlantVillageVQA": "tfp",
    "RSVQA": "tfp",
    "SLAKE": "tfp",
    "VQARAD": "tfp",
    "ACL_OCR": "tfp",
    "ACL_OCR_v2": "tfp",
    "ACL_Math": "tfp",
    "ACL_VP": "tfp",
    "DCL_RS": "tfp",
    "DCL_Med": "tfp",
    "DCL_Sci": "tfp",
    "DCL_Fin": "tfp",
    "DCL_AD": "tfp",
    "VQAMed2019": "tfp",
    "MapQA": "tfp",
    "StockQA": "tfp",
    "TQA": "tfp",
}


def _format_args(template: list, **kwargs) -> list[str]:
    formatted: list[str] = []
    for arg in template:
        if isinstance(arg, str) and "{" in arg and "}" in arg:
            try:
                formatted.append(arg.format(**{k: str(v) for k, v in kwargs.items()}))
            except KeyError:
                formatted.append(arg)
        else:
                formatted.append(str(arg))
    return formatted


def _method_collects_lora_match(method: str) -> bool:
    m = str(method).strip().lower()
    if m.startswith("purelora"):
        return True
    return m in {
        "disco",
        "disco_base_0715",
        "disco_hc",
        "disco_fecam",
        "disco_ranpac",
        "disco_hcsoinn",
        "disco_purelora_stage1",
        "disco_ddas",
        "same",
        "same_fs500",
        "same_hc",
        "same_ranpac",
        "same_hcsoinn",
        "same_ddas",
        "hide_llava",
        "hide_llava_hc",
        "hide_llava_ranpac",
        "hide_llava_hcsoinn",
        "hide_llava_ddas",
        "hide_ddas",
        "hide",
        "hide_hc",
        "purelora",
        "purelora_hc",
        "purelora_ranpac",
        "purelora_ffn",
        "purelora_ffn_hc",
        "purelora_ffn_ranpac",
        "purelora_ffn_hcsoinn",
        "purelora_ffn_ddas",
        "purelora_hcsoinn",
        "purelora_ddas",
    }


def _lora_match_log_prefix(method: str) -> str:
    m = str(method).strip().lower()
    if m in {"same", "same_fs500", "same_hc", "same_ranpac", "same_hcsoinn", "same_ddas"}:
        return "[SAME-LoRA-match]"
    if m in {
        "hide_llava",
        "hide_llava_hc",
        "hide_llava_ranpac",
        "hide_llava_hcsoinn",
        "hide_llava_ddas",
        "hide_ddas",
        "hide",
        "hide_hc",
    }:
        return "[HiDe-LoRA-match]"
    if m.startswith("purelora"):
        return "[PureLoRA-match]"
    if m in {
        "disco",
        "disco_base_0715",
        "disco_hc",
        "disco_fecam",
        "disco_ranpac",
        "disco_hcsoinn",
        "disco_purelora_stage1",
        "disco_ddas",
    }:
        return "[DisCo-LoRA-match]"
    return "[LoRA-match]"


def _merge_routing_match_stats(
    result_dir: Path,
    *,
    chunks: int,
    eval_task_id: int,
    task_name: str,
    method: str = "disco",
) -> dict | None:
    """Merge per-chunk routing-match stats written during inference."""
    total_correct = 0
    total_n = 0
    mask_sum: list[float] = []
    for idx in range(chunks):
        chunk_stats = result_dir / f"{chunks}_{idx}.jsonl.routing_match.json"
        if not chunk_stats.is_file():
            continue
        try:
            data = json.loads(chunk_stats.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        chunk_n = int(data.get("total", 0))
        total_correct += int(data.get("correct", 0))
        total_n += chunk_n
        avg_mask = data.get("average_mask_signal") or data.get("mask_signal")
        if isinstance(avg_mask, list) and chunk_n > 0:
            if len(mask_sum) < len(avg_mask):
                mask_sum.extend([0.0] * (len(avg_mask) - len(mask_sum)))
            for i, value in enumerate(avg_mask):
                try:
                    mask_sum[i] += float(value) * chunk_n
                except (TypeError, ValueError):
                    pass
    if total_n <= 0:
        return None
    acc = total_correct / total_n
    average_mask_signal = [value / total_n for value in mask_sum] if mask_sum else []
    predicted_task_id = (
        int(max(range(len(average_mask_signal)), key=average_mask_signal.__getitem__))
        if average_mask_signal
        else None
    )
    top1_lora_weight = (
        float(average_mask_signal[predicted_task_id])
        if predicted_task_id is not None
        else None
    )
    gt_lora_weight = (
        float(average_mask_signal[int(eval_task_id)])
        if 0 <= int(eval_task_id) < len(average_mask_signal)
        else None
    )
    merged = {
        "method": str(method),
        "eval_task_id": int(eval_task_id),
        "task_name": str(task_name),
        "match_definition": "argmax(mask_signal) == eval_task_id",
        "correct": total_correct,
        "total": total_n,
        "accuracy": acc,
        "predicted_task_id": predicted_task_id,
        "top1_lora_weight": top1_lora_weight,
        "gt_lora_weight": gt_lora_weight,
        "mask_signal": average_mask_signal,
        "average_mask_signal": average_mask_signal,
    }
    (result_dir / "routing_match.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    gt_w = merged.get("gt_lora_weight")
    gt_part = (
        f", gt_lora_weight={float(gt_w):.4f}"
        if gt_w is not None
        else ""
    )
    print(
        f"{_lora_match_log_prefix(method)} {task_name} (task {eval_task_id}): "
        f"{total_correct}/{total_n} ({acc:.2%}){gt_part}",
        flush=True,
    )
    return merged


def _write_disco_eval_routing_report(
    result_dir: Path,
    *,
    task: dict,
    route_stats: dict | None,
    benchmark: str | None = None,
) -> None:
    """Write dataset-level DisCo LoRA routing report and append summary to Result.text."""
    from config.benchmarks import BENCHMARK_TASK_NUM
    from method.custom.disco.routing_log import (
        append_routing_summary_to_result_text,
        build_training_lora_report,
        write_json_report,
    )

    eval_task_id = int(task["cur_task"])
    task_name = str(task["name"])
    bm = str(benchmark or task.get("benchmark") or "")
    task_num = int(BENCHMARK_TASK_NUM.get(bm, eval_task_id + 1))
    report: dict = {
        "dataset": task_name,
        "eval_task_id": eval_task_id,
        "task_num": task_num,
        "training_lora": build_training_lora_report(
            task_id=eval_task_id,
            task_num=task_num,
            dataset_name=task_name,
        )["training_lora"],
    }
    if route_stats:
        report["eval_routing_match"] = route_stats

    write_json_report(str(result_dir / "disco_routing_report.json"), report)

    result_text = result_dir / "Result.text"
    if result_text.is_file():
        append_routing_summary_to_result_text(
            str(result_text),
            dataset_name=task_name,
            eval_task_id=eval_task_id,
            route_stats=route_stats,
        )


def _parse_eval_result_text(result_text: Path) -> dict:
    text = result_text.read_text(encoding="utf-8", errors="replace") if result_text.is_file() else ""
    samples = None
    for key in ("Samples", "Total"):
        m = re.search(rf"\b{key}:\s*(\d+)", text)
        if m:
            samples = int(m.group(1))
            break
    metric = None
    score = None
    for key in ("Accuracy", "ANLS", "Average"):
        m = re.search(rf"\b{key}:\s*([0-9.]+)\s*%?", text)
        if m:
            metric = key
            score = float(m.group(1))
            break
    return {"samples": samples, "metric": metric, "score": score}


def _dedupe_merged_jsonl_for_eval(result_dir: Path, merged_file: Path) -> Path:
    """Create a deduplicated merge for evaluators when accel logs duplicated chunks."""
    rows_by_id: dict[str, str] = {}
    fallback_idx = 0
    with merged_file.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
                key = str(row.get("question_id") or row.get("id") or fallback_idx)
            except json.JSONDecodeError:
                key = str(fallback_idx)
            rows_by_id.setdefault(key, text)
            fallback_idx += 1

    deduped_file = result_dir / "merge.dedup.jsonl"
    with deduped_file.open("w", encoding="utf-8") as out:
        for text in rows_by_id.values():
            out.write(text + "\n")
    return deduped_file


def _ensure_eval_result_text(task: dict, result_dir: Path) -> None:
    """Backfill Result.text from chunk jsonl files so summary rows are complete."""
    result_text = result_dir / "Result.text"
    if result_text.is_file():
        return

    chunk_files = sorted(
        p for p in result_dir.glob("*.jsonl") if p.name not in {"merge.jsonl", "merge.dedup.jsonl"}
    )
    if not chunk_files:
        return

    merged_file = result_dir / "merge.jsonl"
    with merged_file.open("w", encoding="utf-8") as out:
        for chunk_file in chunk_files:
            out.write(chunk_file.read_text(encoding="utf-8"))

    eval_file = _dedupe_merged_jsonl_for_eval(result_dir, merged_file)
    try:
        _run_evaluation(task, result_file=eval_file, output_dir=result_dir)
    except Exception as exc:
        print(
            f"[eval-summary] warning: failed to backfill Result.text for "
            f"{task.get('name')} at {result_dir}: {exc}",
            flush=True,
        )


def _write_eval_run_summary(
    completed: list[tuple[dict, Path]],
    *,
    method: str,
    requested_task_ids: Optional[list[int]] = None,
    failed_task_ids: Optional[list[int]] = None,
    run_root: Path | None = None,
) -> None:
    if not completed:
        return
    run_root = run_root or completed[0][1].parent.parent
    rows: list[dict] = []

    def _routing_soft_metrics(mask_signal: list, task_id: int) -> dict:
        values = [float(v) for v in (mask_signal or [])]
        gt_weight = values[task_id] if 0 <= int(task_id) < len(values) else None
        top1_weight = max(values) if values else None
        entropy = None
        effective_experts = None
        if values:
            entropy = -sum(v * math.log(v) for v in values if v > 0.0)
            effective_experts = math.exp(entropy)
        return {
            "gt_lora_weight": gt_weight,
            "top1_lora_weight": top1_weight,
            "routing_entropy": entropy,
            "effective_experts": effective_experts,
        }

    for task, result_dir in sorted(completed, key=lambda item: int(item[0]["cur_task"])):
        _ensure_eval_result_text(task, result_dir)
        parsed = _parse_eval_result_text(result_dir / "Result.text")
        route_path = result_dir / "routing_match.json"
        route = {}
        if route_path.is_file():
            try:
                route = json.loads(route_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                route = {}
        correct = route.get("correct")
        total = route.get("total")
        accuracy = route.get("accuracy")
        mask_signal = route.get("average_mask_signal") or route.get("mask_signal") or []
        soft_metrics = _routing_soft_metrics(mask_signal, int(task["cur_task"]))
        rows.append(
            {
                "task": int(task["cur_task"]),
                "dataset": str(task["name"]),
                "metric": parsed.get("metric"),
                "score": parsed.get("score"),
                "samples": parsed.get("samples"),
                "lora_match_correct": correct,
                "lora_match_total": total,
                "lora_match_rate": (float(accuracy) * 100.0 if accuracy is not None else None),
                **soft_metrics,
                "mask_signal": mask_signal,
                "result_dir": str(result_dir),
            }
        )

    summary_json = run_root / "summary.json"
    summary_csv = run_root / "summary.csv"
    summary_md = run_root / "summary.md"
    scores = [float(r["score"]) for r in rows if r.get("score") is not None]
    match_total = sum(int(r["lora_match_total"] or 0) for r in rows)
    match_correct = sum(int(r["lora_match_correct"] or 0) for r in rows)
    gt_weights = [float(r["gt_lora_weight"]) for r in rows if r.get("gt_lora_weight") is not None]
    summary = {
        "method": str(method),
        "status": (
            "complete"
            if not failed_task_ids
            and (
                requested_task_ids is None
                or len(rows) == len(set(int(t) for t in requested_task_ids))
            )
            else "partial"
        ),
        "requested_tasks": [int(t) for t in requested_task_ids] if requested_task_ids is not None else None,
        "completed_tasks": [int(r["task"]) for r in rows],
        "failed_tasks": [int(t) for t in failed_task_ids] if failed_task_ids else [],
        "num_tasks": len(rows),
        "macro_score": (sum(scores) / len(scores) if scores else None),
        "macro_gt_lora_weight": (sum(gt_weights) / len(gt_weights) if gt_weights else None),
        "overall_lora_match": (
            {
                "correct": match_correct,
                "total": match_total,
                "accuracy": match_correct / match_total,
            }
            if match_total
            else None
        ),
        "rows": rows,
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "dataset",
                "metric",
                "score",
                "samples",
                "lora_match_rate",
                "lora_match_correct",
                "lora_match_total",
                "gt_lora_weight",
                "top1_lora_weight",
                "effective_experts",
                "routing_entropy",
                "mask_signal",
                "result_dir",
            ],
        )
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if out.get("score") is not None:
                out["score"] = f"{float(out['score']):.2f}"
            if out.get("lora_match_rate") is not None:
                out["lora_match_rate"] = f"{float(out['lora_match_rate']):.2f}"
            for key in ("gt_lora_weight", "top1_lora_weight", "effective_experts", "routing_entropy"):
                if out.get(key) is not None:
                    out[key] = f"{float(out[key]):.6f}"
            out["mask_signal"] = json.dumps(out.get("mask_signal") or [], ensure_ascii=False)
            writer.writerow(out)

    md_lines = [
        f"# Eval Summary ({method})",
        "",
        "| Task | Dataset | Metric | Score | Top-1 LoRA match | GT LoRA weight | Top-1 weight | Eff. experts |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        score = "" if row.get("score") is None else f"{float(row['score']):.2f}"
        if row.get("lora_match_rate") is None:
            match = ""
        else:
            match = (
                f"{float(row['lora_match_rate']):.2f}% "
                f"({row.get('lora_match_correct')}/{row.get('lora_match_total')})"
            )
        gt_weight = "" if row.get("gt_lora_weight") is None else f"{float(row['gt_lora_weight']) * 100.0:.2f}%"
        top1_weight = "" if row.get("top1_lora_weight") is None else f"{float(row['top1_lora_weight']) * 100.0:.2f}%"
        eff_experts = "" if row.get("effective_experts") is None else f"{float(row['effective_experts']):.2f}"
        md_lines.append(
            f"| {row['task']} | {row['dataset']} | {row.get('metric') or ''} | "
            f"{score} | {match} | {gt_weight} | {top1_weight} | {eff_experts} |"
        )
    md_lines.append("")
    if scores:
        md_lines.append(f"- Macro score: {sum(scores) / len(scores):.2f}")
    if gt_weights:
        md_lines.append(f"- Macro GT LoRA weight: {sum(gt_weights) / len(gt_weights) * 100.0:.2f}%")
    if match_total:
        md_lines.append(f"- Overall LoRA match: {match_correct / match_total * 100.0:.2f}% ({match_correct}/{match_total})")
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval-summary] wrote {summary_json}, {summary_csv}, {summary_md}", flush=True)


def _append_infer_backbone_args(
    cmd: list[str],
    paths: dict,
    backbone_id: str,
    *,
    train_method: str | None = None,
    load_4bit: bool | None = None,
    load_8bit: bool | None = None,
) -> list[str]:
    from config.backbone.registry import infer_precision_flags
    from utils.infer_paths import (
        resolve_method_infer_tower_paths,
        should_load_routing_vision_tower,
    )

    bid = resolve_backbone_id(backbone_id)
    cmd.extend(["--backbone", bid])
    mllm_vision = paths.get("VISION_TOWER_PATH")
    if mllm_vision:
        cmd.extend(["--vision-tower", mllm_vision])

    method_paths = resolve_method_infer_tower_paths(train_method)
    routing = method_paths.get("routing_vision_tower")
    if routing and should_load_routing_vision_tower(routing, mllm_vision):
        cmd.extend(["--routing-vision-tower", routing])
    text = method_paths.get("text_tower")
    if text:
        cmd.extend(["--text-tower", text])

    use_8bit, use_4bit, _ = infer_precision_flags(load_4bit=load_4bit, load_8bit=load_8bit)
    if use_4bit:
        cmd.append("--load-4bit")
    elif use_8bit:
        cmd.append("--load-8bit")
    return cmd


def _append_infer_same_flags(
    cmd: list[str],
    *,
    top1_expert_routing: bool | None,
    oracle_expert_routing: bool | None = None,
    optimal_oracle_weights_path: str | None = None,
) -> list[str]:
    if top1_expert_routing is True:
        cmd.append("--top1-expert-routing")
    elif top1_expert_routing is False:
        cmd.append("--no-top1-expert-routing")
    if oracle_expert_routing is True:
        cmd.append("--oracle-expert-routing")
    elif oracle_expert_routing is False:
        cmd.append("--no-oracle-expert-routing")
    if optimal_oracle_weights_path:
        cmd.extend(["--optimal-oracle-weights", str(optimal_oracle_weights_path)])
    return cmd


def _append_infer_task_num(cmd: list[str], task_num: int | None) -> list[str]:
    if task_num is not None:
        cmd.extend(["--task-num", str(int(task_num))])
    return cmd


def _run_inference_one_chunk(
    task: dict,
    *,
    model_path: str,
    paths: dict,
    gpu_id: int,
    chunks: int,
    chunk_idx: int,
    output_file: Path,
    train_method: str,
    temperature: str,
    conv_mode: str,
    batch_size: int,
    benchmark: str,
    backbone_id: str,
    load_4bit: bool | None = None,
    load_8bit: bool | None = None,
    eval_task_id: int | None = None,
    cl_task_num: int | None = None,
    top1_expert_routing: bool | None = None,
    oracle_expert_routing: bool | None = None,
    optimal_oracle_weights_path: str | None = None,
):
    eval_config = task["eval"]
    ui_method = INFERENCE_METHOD_MAP.get(task["name"], "default")

    cmd = [
        sys.executable,
        "-m",
        "backbone.shared.eval.model_unified",
        ui_method,
        "--method",
        str(train_method),
        "--model-path",
        str(model_path),
        "--model-base",
        paths["BASE_MODEL_PATH"],
        "--question-file",
        str(task["test_data_path"]),
        "--image-folder",
        _task_image_folder(task),
        "--answers-file",
        str(output_file),
        "--batch-size",
        str(int(batch_size)),
        "--num-chunks",
        str(chunks),
        "--chunk-idx",
        str(chunk_idx),
        "--temperature",
        str(temperature),
        "--conv-mode",
        str(conv_mode),
        "--benchmark",
        str(benchmark),
    ]
    if eval_task_id is not None:
        cmd.extend(["--eval-task-id", str(int(eval_task_id))])
    cmd = _append_infer_task_num(cmd, cl_task_num)
    cmd = _append_infer_backbone_args(
        cmd,
        paths,
        backbone_id,
        train_method=train_method,
        load_4bit=load_4bit,
        load_8bit=load_8bit,
    )
    cmd = _append_infer_same_flags(
        cmd,
        top1_expert_routing=top1_expert_routing,
        oracle_expert_routing=oracle_expert_routing,
        optimal_oracle_weights_path=optimal_oracle_weights_path,
    )

    if eval_config.get("inference_args"):
        cmd.extend(_format_args(eval_config["inference_args"], **task))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Note: output capture happens at caller level via _stream_run.
    subprocess.run([str(x) for x in cmd], env=env, cwd=str(PROJECT_ROOT), check=True)


def _run_inference_parallel(
    task: dict,
    *,
    model_path: str,
    paths: dict,
    gpus: list[int],
    result_dir: Path,
    train_method: str,
    temperature: str,
    conv_mode: str,
    batch_size: int,
    benchmark: str,
    backbone_id: str,
    load_4bit: bool | None = None,
    load_8bit: bool | None = None,
    eval_task_id: int | None = None,
    cl_task_num: int | None = None,
    accel_pool=None,
    task_id: int | None = None,
    on_chunk_done=None,
    top1_expert_routing: bool | None = None,
    oracle_expert_routing: bool | None = None,
    optimal_oracle_weights_path: str | None = None,
):
    if accel_pool is not None:
        ui_method = INFERENCE_METHOD_MAP.get(task["name"], "default")
        eval_config = task.get("eval") or {}
        inference_args = eval_config.get("inference_args") or []
        formatted = _format_args(inference_args, **task) if inference_args else []
        if top1_expert_routing is True:
            formatted = list(formatted) + ["--top1-expert-routing"]
        elif top1_expert_routing is False:
            formatted = list(formatted) + ["--no-top1-expert-routing"]
        if oracle_expert_routing is True:
            formatted = list(formatted) + ["--oracle-expert-routing"]
        elif oracle_expert_routing is False:
            formatted = list(formatted) + ["--no-oracle-expert-routing"]
        if optimal_oracle_weights_path:
            formatted = list(formatted) + ["--optimal-oracle-weights", str(optimal_oracle_weights_path)]
        failed = accel_pool.run_task_chunks(
            task=task,
            task_id=int(task_id if task_id is not None else task["cur_task"]),
            result_dir=result_dir,
            ui_method=ui_method,
            image_folder=_task_image_folder(task),
            eval_task_id=int(eval_task_id if eval_task_id is not None else task["cur_task"]),
            inference_args=_append_infer_task_num(formatted, cl_task_num),
            on_chunk_done=on_chunk_done,
        )
        if failed:
            raise RuntimeError(f"Failed chunks: {failed}")
        return

    chunks = len(gpus)
    print_lock = threading.Lock()
    failed: list[int] = []

    def run_chunk(idx: int) -> bool:
        output_file = result_dir / f"{chunks}_{idx}.jsonl"
        try:
            # Build the same command as _run_inference_one_chunk but stream its output.
            eval_config = task["eval"]
            ui_method = INFERENCE_METHOD_MAP.get(task["name"], "default")
            cmd = [
                sys.executable,
                "-m",
                "backbone.shared.eval.model_unified",
                ui_method,
                "--method",
                str(train_method),
                "--model-path",
                str(model_path),
                "--model-base",
                paths["BASE_MODEL_PATH"],
                "--question-file",
                str(task["test_data_path"]),
                "--image-folder",
                _task_image_folder(task),
                "--answers-file",
                str(output_file),
                "--batch-size",
                str(int(batch_size)),
                "--num-chunks",
                str(chunks),
                "--chunk-idx",
                str(idx),
                "--temperature",
                str(temperature),
                "--conv-mode",
                str(conv_mode),
                "--benchmark",
                str(benchmark),
            ]
            if eval_task_id is not None:
                cmd.extend(["--eval-task-id", str(int(eval_task_id))])
            cmd = _append_infer_task_num(cmd, cl_task_num)
            cmd = _append_infer_backbone_args(
                cmd,
                paths,
                backbone_id,
                train_method=train_method,
                load_4bit=load_4bit,
                load_8bit=load_8bit,
            )
            cmd = _append_infer_same_flags(
                cmd,
                top1_expert_routing=top1_expert_routing,
                oracle_expert_routing=oracle_expert_routing,
                optimal_oracle_weights_path=optimal_oracle_weights_path,
            )
            if eval_config.get("inference_args"):
                cmd.extend(_format_args(eval_config["inference_args"], **task))

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpus[idx])

            rc = _stream_run(
                cmd,
                cwd=PROJECT_ROOT,
                env=env,
                log_file=result_dir / "_infer_process_log.txt",
                lock=print_lock,
            )
            if rc != 0:
                raise RuntimeError(f"inference subprocess failed with code {rc}")
            with print_lock:
                print(f"  Chunk {idx} completed on GPU {gpus[idx]}")
            return True
        except Exception as e:
            with print_lock:
                print(f"  Chunk {idx} failed on GPU {gpus[idx]}: {e}")
            return False

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=chunks) as ex:
        futs = {ex.submit(run_chunk, i): i for i in range(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                ok = fut.result()
                if not ok:
                    failed.append(idx)
            except Exception:
                failed.append(idx)

    if failed:
        raise RuntimeError(f"Failed chunks: {failed}")


def _run_evaluation(task: dict, *, result_file: Path, output_dir: Path):
    eval_config = task["eval"]
    eval_task = EVAL_TASK_MAP.get(task["name"])
    if eval_task is None:
        raise SystemExit(f"No evaluation task mapping for {task['name']}")

    if eval_task == "tfp":
        from scripts.experiments.textfingerprintbench.eval_tfp import DATASET_METRIC, evaluate

        dataset = str(task["name"])
        annotation_file = Path(str(task.get("eval_annotation_path") or task.get("test_data_path")))
        metric = DATASET_METRIC.get(dataset, "exact")
        result = evaluate(annotation_file, result_file, metric)
        acc = float(result.get("score", 0.0))
        result["accuracy"] = acc
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = (
            f"Dataset: {dataset}\n"
            f"Metric: {metric}\n"
            f"Samples: {int(result.get('samples', 0))}\n"
            f"Accuracy: {acc:.2f}%\n"
            f"Missing predictions: {int(result.get('missing_predictions', 0))}\n"
        )
        print(summary)
        (output_dir / "Result.text").write_text(summary, encoding="utf-8")
        (output_dir / "tfp_eval.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    cmd = [sys.executable, "-m", "backbone.shared.eval.eval_unified", eval_task]
    if eval_task != "gqa":
        cmd.extend(["--result-file", str(result_file), "--output-dir", str(output_dir)])

    if eval_config.get("eval_args"):
        task_copy = dict(task)
        task_copy.pop("output_dir", None)
        task_copy.pop("result_file", None)
        cmd.extend(
            _format_args(
                eval_config["eval_args"],
                result_file=str(result_file),
                output_dir=str(output_dir),
                **task_copy,
            )
        )

    print("Evaluation command:", " ".join(map(str, cmd)))
    subprocess.run([str(x) for x in cmd], cwd=str(PROJECT_ROOT), check=True)


def _infer_y_label(model_path: str, checkpoint_task: str) -> str:
    return checkpoint_task if model_path == "" else "custom"


def cmd_train(args: argparse.Namespace) -> int:
    _apply_fs500_seed_env(args)
    if str(getattr(args, "method", "") or "").strip().lower() == "zeroshot":
        raise SystemExit(
            "method 'zeroshot' is inference-only (plain LLaVA baseline, no CL training). "
            "Use infer/eval with --method zeroshot, or choose another --method for train."
        )
    # benchmark configs are imported in *this* process
    env = _build_env()
    # Default logging level for subprocesses
    env["PYPRISM_LOG_LEVEL"] = "DEBUG" if bool(args.debug) else "TRAIN"
    backbone_id, paths = _resolve_backbone_context(getattr(args, "backbone", None))
    ckpt_suffix = get_checkpoint_suffix(backbone_id)
    task_ids = _parse_task_ids(args.tasks)
    stamp = _run_stamp()
    cfg = _load_run_config()
    method_cfg = _load_method_config(args.method)
    mirror = False

    flag_overrides = dict(cfg.get("TRAIN_FLAG_OVERRIDES", {}))
    flag_overrides.update(method_cfg.get("TRAIN_FLAG_OVERRIDES", {}))
    if getattr(args, "num_train_epochs", None) is not None:
        flag_overrides["--num_train_epochs"] = str(args.num_train_epochs)
    extra_args = list(cfg.get("TRAIN_EXTRA_ARGS", [])) + list(method_cfg.get("TRAIN_EXTRA_ARGS", []))
    batch_sizes = method_cfg.get("TRAIN_BATCH_SIZES", {})
    gas_spec = method_cfg.get("TRAIN_GRADIENT_ACCUMULATION_STEPS")
    global_batch_spec = method_cfg.get("TRAIN_GLOBAL_BATCH_SIZE", {})
    num_gpus = _count_gpus(args.gpus)

    if bool(getattr(args, "accel_train", False)):
        if len(task_ids) < 2:
            _log_line(
                "[accel-train] only one task requested; using the standard training path.",
                log_file=(
                    PROJECT_ROOT
                    / "output"
                    / get_backbone_id(backbone_id)
                    / "train"
                    / args.benchmark
                    / args.method
                    / f"task{task_ids[0]:02d}"
                    / f"run_{stamp}.txt"
                ),
                mirror=mirror,
            )
        else:
            rc = _run_accel_train(
                args=args,
                task_ids=task_ids,
                env=env,
                backbone_id=backbone_id,
                paths=paths,
                ckpt_suffix=ckpt_suffix,
                stamp=stamp,
                flag_overrides=flag_overrides,
                extra_args=extra_args,
                batch_sizes=batch_sizes,
                gas_spec=gas_spec,
                global_batch_spec=global_batch_spec,
                num_gpus=num_gpus,
                mirror=mirror,
            )
            return _run_post_eval_if_requested(
                args, trained_task_ids=task_ids, train_rc=rc
            )

    for task_id in task_ids:
        task = _get_task_config(
            args.benchmark,
            task_id,
            use_sub_dataset=bool(args.use_sub_dataset),
            backbone=backbone_id,
            fs500_seed=_resolve_fs500_seed(args),
        )
        bs = None
        bench_bs: dict = {}
        if isinstance(batch_sizes, dict):
            raw_bs = batch_sizes.get(_benchmark_family(args.benchmark))
            if isinstance(raw_bs, dict):
                bench_bs = raw_bs
                bs = bench_bs.get(task_id)
        if bs is None:
            bs = task.get("batch_size")
        if bs is None:
            try:
                from config.benchmarks import BENCHMARKS

                n_tasks = len(BENCHMARKS.get(args.benchmark, []))
            except Exception:
                n_tasks = 0
            keys_hint = sorted(bench_bs.keys()) if bench_bs else []
            idx_range = f"0..{n_tasks - 1}" if n_tasks > 0 else "?"
            raise SystemExit(
                f"Missing batch_size for benchmark={args.benchmark!r} task_id={task_id!r} "
                f"(method={args.method!r}). "
                f"Define TRAIN_BATCH_SIZES['{args.benchmark}'][{task_id}] in "
                f"config/methods/{args.method}.py "
                f"(this benchmark has {n_tasks} tasks, indices {idx_range}; "
                f"configured keys for this benchmark: {keys_hint}). "
                f"Alternatively set 'batch_size' on the task in config/benchmarks/*."
            )
        # ==== Method-aware checkpoint layout ====
        # Override task output_dir / previous_task to include method subdir.
        ckpt_root = paths["CHECKPOINT_DIR"]
        ckpt_name = f"Task{task['cur_task']}{ckpt_suffix}"
        new_out = _method_checkpoint_path(ckpt_root, args.benchmark, args.method, ckpt_name)
        task = dict(task)
        task["output_dir"] = str(new_out)

        if task.get("previous_task"):
            task["previous_task"] = _resolve_previous_task_checkpoint(
                task,
                benchmark=args.benchmark,
                method=args.method,
                ckpt_root=ckpt_root,
                suffix=ckpt_suffix,
            )
        # ==============================

        # output/<backbone>/train/<benchmark>/<method>/taskXX/run_*.txt
        log_path = (
            PROJECT_ROOT
            / "output"
            / get_backbone_id(backbone_id)
            / "train"
            / args.benchmark
            / args.method
            / f"task{task_id:02d}"
            / f"run_{stamp}.txt"
        )

        # Write header to file; mirror only if requested
        from config.backbone.registry import resolve_train_precision

        train_prec = getattr(args, "train_precision", None) or resolve_train_precision()
        grad_acc = _resolve_gradient_accumulation_steps(
            gas_spec=gas_spec,
            global_batch_spec=global_batch_spec,
            benchmark=args.benchmark,
            task_id=task_id,
            per_device_batch_size=int(bs),
            num_gpus=num_gpus,
            task_fallback_global_batch=task.get("batch_size"),
            method=args.method,
        )
        actual_batch = int(bs) * num_gpus
        global_batch = actual_batch * grad_acc

        _log_line(f"TRAIN method={args.method} benchmark={args.benchmark} task={task_id}", log_file=log_path, mirror=mirror)
        _log_line(f"TRAIN_PRECISION={train_prec} (config/run_config.TRAIN_PRECISION)", log_file=log_path, mirror=mirror)
        _log_line(
            f"per_device_batch={int(bs)} gpus={num_gpus} grad_acc={grad_acc} "
            f"actual_batch={actual_batch} global_batch={global_batch}",
            log_file=log_path,
            mirror=mirror,
        )
        _log_line(f"log: {log_path}", log_file=log_path, mirror=mirror)
        if str(args.method).strip().lower() in {
            "disco",
            "disco_base_0715",
            "disco_hc",
            "disco_fecam",
            "disco_ranpac",
            "disco_hcsoinn",
            "disco_ddas",
        }:
            from method.custom.disco.routing_log import format_training_lora_log_line

            _log_line(
                format_training_lora_log_line(
                    dataset_name=str(task["name"]),
                    task_id=int(task["cur_task"]),
                ),
                log_file=log_path,
                mirror=mirror,
            )

        try:
            run_name = _wandb_run_name(
                dataset=str(task.get("name", task_id)),
                method=args.method,
                task_id=task_id,
                stamp=_run_stamp(),
            )
            cmd = _build_train_command(
                task,
                gpus=args.gpus,
                port=args.port,
                method=args.method,
                paths=paths,
                batch_size=int(bs),
                gradient_accumulation_steps=grad_acc,
                benchmark=args.benchmark,
                backbone=backbone_id,
                train_precision=train_prec,
                run_name=run_name,
            )
            cmd = _apply_flag_overrides(cmd, flag_overrides)
            cmd = _append_args(cmd, extra_args)

            _log_line(f"wandb run_name: {run_name}", log_file=log_path, mirror=mirror)
            train_env = _train_env_with_wandb_name(env, run_name)
            rc = _tee_run(cmd, cwd=PROJECT_ROOT, env=train_env, log_file=log_path, mirror=mirror)
            if rc != 0:
                return rc
        except Exception as e:
            import traceback

            _log_line("\nFailed before launching training subprocess.", log_file=log_path, mirror=mirror)
            _log_line(f"Exception: {type(e).__name__}: {e}", log_file=log_path, mirror=mirror)
            tb = traceback.format_exc()
            for line in tb.splitlines():
                _log_line(line, log_file=log_path, mirror=mirror)
            return 1

    return _run_post_eval_if_requested(args, trained_task_ids=task_ids, train_rc=0)


def cmd_infer(args: argparse.Namespace) -> int:
    _apply_fs500_seed_env(args)
    # benchmark configs are imported in *this* process
    env = _build_env()
    env["PYPRISM_LOG_LEVEL"] = "DEBUG" if bool(getattr(args, "debug", False)) else "INFER"
    backbone_id, paths = _resolve_backbone_context(getattr(args, "backbone", None))
    ckpt_suffix = get_checkpoint_suffix(backbone_id)
    args.checkpoint_suffix = ckpt_suffix
    task_ids = _parse_task_ids(args.tasks)
    question_file_override = str(getattr(args, "question_file_override", "") or "").strip()
    if question_file_override and len(task_ids) != 1:
        raise SystemExit("--question-file-override is only supported when evaluating exactly one task.")
    stamp = str(getattr(args, "run_stamp", "") or "").strip() or _run_stamp()
    mirror = False

    method_cfg = _load_method_config(args.method)
    _is_zeroshot_infer = str(getattr(args, "method", "") or "").strip().lower() == "zeroshot"

    # Inference batch size (for backbone.shared.eval.model_unified -> InferenceEngine)
    infer_bs = getattr(args, "batch_size", None)
    if infer_bs is None:
        infer_bs = method_cfg.get("INFER_DEFAULTS", {}).get("batch_size", 1)
    infer_bs = int(infer_bs)

    if _is_zeroshot_infer:
        # Zeroshot: no checkpoint path; weights only from BASE_MODEL_PATH (--model-base)
        model_path = ""
        checkpoint_task = args.checkpoint_task
    elif args.model_path:
        model_path = args.model_path
        checkpoint_task = args.checkpoint_task
    else:
        checkpoint_dir = paths["CHECKPOINT_DIR"]
        ckpt_name = f"Task{args.checkpoint_task}{args.checkpoint_suffix}"
        model_path = str(
            _resolve_method_checkpoint(
                checkpoint_dir, args.benchmark, args.method, ckpt_name, suffix=ckpt_suffix
            )
        )
        checkpoint_task = args.checkpoint_task

    y = _infer_y_label(args.model_path, checkpoint_task)
    failed: list[int] = []
    completed_results: list[tuple[dict, Path]] = []
    routing_match_total = {"correct": 0, "total": 0}
    eval_task_id_override = getattr(args, "eval_task_id_override", None)

    _infer_display_model = str(paths["BASE_MODEL_PATH"]) if _is_zeroshot_infer else model_path

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
    if not gpus:
        raise SystemExit("Invalid --gpus. Example: --gpus 0,1")

    use_accel_eval = bool(getattr(args, "accel_eval", False))
    accel_pool = None
    if use_accel_eval:
        from backbone.shared.eval.accel_eval import AccelEvalPool, build_accel_model_config

        accel_cfg = build_accel_model_config(
            model_path=model_path or paths["BASE_MODEL_PATH"],
            paths=paths,
            train_method=args.method,
            benchmark=args.benchmark,
            backbone_id=backbone_id,
            batch_size=infer_bs,
            temperature=args.temperature,
            conv_mode=args.conv_mode,
            load_4bit=getattr(args, "load_4bit", None),
            load_8bit=getattr(args, "load_8bit", None),
            top1_expert_routing=getattr(args, "top1_expert_routing", None),
            oracle_expert_routing=getattr(args, "oracle_expert_routing", None),
            optimal_oracle_weights_path=getattr(args, "optimal_oracle_weights_path", None),
        )
        accel_pool = AccelEvalPool(gpus, accel_cfg)
        accel_pool.start()
        print(
            "[accel-eval] 加速测评已启用：每 GPU 常驻 worker，checkpoint 只加载一次，"
            "task 间仅切换数据集与 eval_task_id",
            flush=True,
        )

    try:
        for task_id in task_ids:
            task = _get_task_config(
                args.benchmark,
                task_id,
                use_sub_dataset=bool(args.use_sub_dataset),
                backbone=backbone_id,
                fs500_seed=_resolve_fs500_seed(args),
            )
            task = _apply_question_file_override(task, question_file_override)
            eval_task_id_for_routing = (
                int(eval_task_id_override)
                if eval_task_id_override is not None
                else int(task["cur_task"])
            )

            # output/<backbone>/infer/<benchmark>/<method>/
            # UCCOTR multi-task: logs under {y}_to_{range}_{stamp}/; single-task stays flat.
            log_path = _resolve_infer_log_path(
                backbone_id=backbone_id,
                benchmark=args.benchmark,
                method=args.method,
                y=y,
                task_id=task_id,
                task_ids=task_ids,
                stamp=stamp,
                is_zeroshot=_is_zeroshot_infer,
            )

            def _do_infer_eval() -> int:
                result_dir = _infer_result_dir(
                    paths,
                    benchmark=args.benchmark,
                    method=args.method,
                    task_name=_result_task_dir_name(args.benchmark, task),
                    stage=args.stage,
                    backbone_id=backbone_id,
                    run_stamp=stamp,
                )
                result_dir.mkdir(parents=True, exist_ok=True)

                _run_inference_parallel(
                    task,
                    model_path=model_path,
                    paths=paths,
                    gpus=gpus,
                    result_dir=result_dir,
                    train_method=args.method,
                    temperature=args.temperature,
                    conv_mode=args.conv_mode,
                    batch_size=infer_bs,
                    benchmark=args.benchmark,
                    backbone_id=backbone_id,
                    load_4bit=getattr(args, "load_4bit", None),
                    load_8bit=getattr(args, "load_8bit", None),
                    eval_task_id=eval_task_id_for_routing,
                    cl_task_num=getattr(args, "cl_task_num", None),
                    accel_pool=accel_pool,
                    task_id=task_id,
                    top1_expert_routing=getattr(args, "top1_expert_routing", None),
                    oracle_expert_routing=getattr(args, "oracle_expert_routing", None),
                    optimal_oracle_weights_path=getattr(args, "optimal_oracle_weights_path", None),
                )

                print("\nMerging results...")
                merged_file = result_dir / "merge.jsonl"
                with open(merged_file, "w", encoding="utf-8") as out:
                    chunks = len(gpus)
                    for idx in range(chunks):
                        chunk_file = result_dir / f"{chunks}_{idx}.jsonl"
                        if chunk_file.exists():
                            out.write(chunk_file.read_text(encoding="utf-8"))
                        else:
                            print(f"Warning: {chunk_file} not found")

                if _method_collects_lora_match(args.method):
                    route_stats = _merge_routing_match_stats(
                        result_dir,
                        chunks=len(gpus),
                        eval_task_id=eval_task_id_for_routing,
                        task_name=str(task["name"]),
                        method=str(args.method),
                    )
                    if route_stats:
                        routing_match_total["correct"] += int(route_stats["correct"])
                        routing_match_total["total"] += int(route_stats["total"])
                else:
                    route_stats = None

                print("\nRunning evaluation...")
                eval_file = _dedupe_merged_jsonl_for_eval(result_dir, merged_file)
                _run_evaluation(task, result_file=eval_file, output_dir=result_dir)

                if str(args.method).strip().lower() in {
                    "disco",
                    "disco_base_0715",
                    "disco_hc",
                    "disco_fecam",
                    "disco_ranpac",
                    "disco_hcsoinn",
                    "disco_ddas",
                }:
                    _write_disco_eval_routing_report(
                        result_dir,
                        task=task,
                        route_stats=route_stats,
                        benchmark=args.benchmark,
                    )
                return 0

            _ensure_parent(log_path)
            _disco_eval_lora_line: str | None = None
            if str(args.method).strip().lower() in {
                "disco",
                "disco_base_0715",
                "disco_hc",
                "disco_fecam",
                "disco_ranpac",
                "disco_hcsoinn",
                "disco_ddas",
            }:
                from method.custom.disco.routing_log import format_expected_eval_lora_log_line

                _disco_eval_lora_line = format_expected_eval_lora_log_line(
                    dataset_name=str(task["name"]),
                    eval_task_id=eval_task_id_for_routing,
                )
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(f"MODEL: {_infer_display_model}\n")
                f.write(f"BENCHMARK: {args.benchmark}\n")
                f.write(f"TASK: {task_id}\n")
                f.write(f"GPUS: {args.gpus}\n")
                f.write(f"STAGE: {args.stage}\n")
                if task.get("question_file_override"):
                    f.write(f"QUESTION_FILE_OVERRIDE: {task['question_file_override']}\n")
                if use_accel_eval:
                    f.write("ACCEL_EVAL: true\n")
                if getattr(args, "top1_expert_routing", None) is True:
                    f.write("TOP1_EXPERT_ROUTING: true\n")
                elif getattr(args, "top1_expert_routing", None) is False:
                    f.write("TOP1_EXPERT_ROUTING: false\n")
                if getattr(args, "oracle_expert_routing", None) is True:
                    f.write("ORACLE_EXPERT_ROUTING: true\n")
                elif getattr(args, "oracle_expert_routing", None) is False:
                    f.write("ORACLE_EXPERT_ROUTING: false\n")
                if getattr(args, "optimal_oracle_weights_path", None):
                    f.write(f"OPTIMAL_ORACLE_WEIGHTS: {args.optimal_oracle_weights_path}\n")
                if _disco_eval_lora_line:
                    f.write(f"{_disco_eval_lora_line}\n")
                f.write("\n")

            # Dedicated lock for this task's logging (avoid interleaving across chunks).
            # Use RLock because some logging helpers may be called in contexts that already hold the lock.
            log_lock = threading.RLock()

            try:
                _log_line("=" * 60, log_file=log_path, mirror=mirror, lock=log_lock)
                _infer_hdr = (
                    f"INFER benchmark={args.benchmark} method={args.method} -> x={task_id}"
                    if _is_zeroshot_infer
                    else f"INFER benchmark={args.benchmark} method={args.method} y={y} -> x={task_id}"
                )
                _log_line(
                    _infer_hdr,
                    log_file=log_path,
                    mirror=mirror,
                    lock=log_lock,
                )
                _log_line(f"model: {_infer_display_model}", log_file=log_path, mirror=mirror, lock=log_lock)
                _log_line(f"log: {log_path}", log_file=log_path, mirror=mirror, lock=log_lock)
                if task.get("question_file_override"):
                    _log_line(
                        f"question_file_override: {task['question_file_override']}",
                        log_file=log_path,
                        mirror=mirror,
                        lock=log_lock,
                    )
                _log_line(f"infer batch_size={infer_bs}", log_file=log_path, mirror=mirror, lock=log_lock)
                if _disco_eval_lora_line:
                    _log_line(_disco_eval_lora_line, log_file=log_path, mirror=mirror, lock=log_lock)
                _log_line("=" * 60, log_file=log_path, mirror=mirror, lock=log_lock)

                result_dir = _infer_result_dir(
                    paths,
                    benchmark=args.benchmark,
                    method=args.method,
                    task_name=_result_task_dir_name(args.benchmark, task),
                    stage=args.stage,
                    backbone_id=backbone_id,
                    run_stamp=stamp,
                )
                result_dir.mkdir(parents=True, exist_ok=True)

                infer_label = (
                    "[accel-eval] Running inference (GPU resident workers)..."
                    if use_accel_eval
                    else "Running inference in parallel..."
                )
                _log_line(infer_label, log_file=log_path, mirror=mirror, lock=log_lock)

                chunk_progress = {
                    "done": 0,
                    "total": len(gpus),
                    "started_at": time.monotonic(),
                }

                def _on_infer_chunk(chunk_idx: int, ok: bool, err: str | None) -> None:
                    chunk_progress["done"] += 1
                    done = int(chunk_progress["done"])
                    total = int(chunk_progress["total"])
                    elapsed = time.monotonic() - float(chunk_progress["started_at"])
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else None
                    progress = (
                        f"[{_progress_timestamp()}] chunks {done}/{total} "
                        f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}"
                    )
                    if ok:
                        _log_line(
                            f"  {progress} - chunk {chunk_idx} completed on GPU {gpus[chunk_idx]}",
                            log_file=log_path,
                            mirror=mirror,
                            lock=log_lock,
                        )
                    else:
                        _log_line(
                            f"  {progress} - chunk {chunk_idx} failed on GPU {gpus[chunk_idx]}",
                            log_file=log_path,
                            mirror=mirror,
                            lock=log_lock,
                        )
                        if err:
                            for line in str(err).splitlines()[-30:]:
                                _log_line(f"    {line}", log_file=log_path, mirror=mirror, lock=log_lock)

                if not use_accel_eval:
                    # Legacy path: subprocess per chunk with streamed logs.
                    def _run_infer_chunks():
                        chunks = len(gpus)
                        failed_chunks: list[int] = []

                        def run_chunk(idx: int) -> bool:
                            output_file = result_dir / f"{chunks}_{idx}.jsonl"
                            try:
                                eval_config = task["eval"]
                                ui_method = INFERENCE_METHOD_MAP.get(task["name"], "default")

                                cmd = [
                                    sys.executable,
                                    "-m",
                                    "backbone.shared.eval.model_unified",
                                    ui_method,
                                    "--method",
                                    str(args.method),
                                    "--model-path",
                                    str(model_path),
                                    "--model-base",
                                    paths["BASE_MODEL_PATH"],
                                    "--question-file",
                                    str(task["test_data_path"]),
                                    "--image-folder",
                                    _task_image_folder(task),
                                    "--answers-file",
                                    str(output_file),
                                    "--batch-size",
                                    str(int(infer_bs)),
                                    "--num-chunks",
                                    str(chunks),
                                    "--chunk-idx",
                                    str(idx),
                                    "--temperature",
                                    str(args.temperature),
                                    "--conv-mode",
                                    str(args.conv_mode),
                                    "--benchmark",
                                    str(args.benchmark),
                                ]
                                cmd = _append_infer_backbone_args(
                                    cmd,
                                    paths,
                                    backbone_id,
                                    train_method=args.method,
                                    load_4bit=getattr(args, "load_4bit", None),
                                    load_8bit=getattr(args, "load_8bit", None),
                                )
                                cmd = _append_infer_same_flags(
                                    cmd,
                                    top1_expert_routing=getattr(args, "top1_expert_routing", None),
                                    oracle_expert_routing=getattr(args, "oracle_expert_routing", None),
                                    optimal_oracle_weights_path=getattr(args, "optimal_oracle_weights_path", None),
                                )
                                cmd.extend(["--eval-task-id", str(eval_task_id_for_routing)])
                                cmd = _append_infer_task_num(cmd, getattr(args, "cl_task_num", None))
                                if eval_config.get("inference_args"):
                                    cmd.extend(_format_args(eval_config["inference_args"], **task))

                                env = os.environ.copy()
                                env["CUDA_VISIBLE_DEVICES"] = str(gpus[idx])
                                rc = _stream_run(
                                    cmd, cwd=PROJECT_ROOT, env=env, log_file=log_path, lock=log_lock, mirror=mirror
                                )
                                return rc == 0
                            except Exception as e:
                                import traceback

                                _log_line(
                                    f"  Chunk {idx} crashed before/while launching subprocess: {e}",
                                    log_file=log_path,
                                    mirror=mirror,
                                    lock=log_lock,
                                )
                                tb = traceback.format_exc()
                                for line in tb.splitlines():
                                    _log_line(f"    {line}", log_file=log_path, mirror=mirror, lock=log_lock)
                                return False

                        import concurrent.futures

                        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
                            futs = {ex.submit(run_chunk, i): i for i in range(len(gpus))}
                            for fut in concurrent.futures.as_completed(futs):
                                idx = futs[fut]
                                ok = False
                                try:
                                    ok = fut.result()
                                except Exception:
                                    ok = False
                                _on_infer_chunk(idx, ok, None)
                                if not ok:
                                    failed_chunks.append(idx)

                        if failed_chunks:
                            raise RuntimeError(f"Failed chunks: {failed_chunks}")

                    _run_infer_chunks()
                else:
                    _run_inference_parallel(
                        task,
                        model_path=model_path,
                        paths=paths,
                        gpus=gpus,
                        result_dir=result_dir,
                        train_method=args.method,
                        temperature=args.temperature,
                        conv_mode=args.conv_mode,
                        batch_size=infer_bs,
                        benchmark=args.benchmark,
                        backbone_id=backbone_id,
                        load_4bit=getattr(args, "load_4bit", None),
                        load_8bit=getattr(args, "load_8bit", None),
                        eval_task_id=eval_task_id_for_routing,
                        cl_task_num=getattr(args, "cl_task_num", None),
                        accel_pool=accel_pool,
                        task_id=task_id,
                        on_chunk_done=_on_infer_chunk,
                        top1_expert_routing=getattr(args, "top1_expert_routing", None),
                        oracle_expert_routing=getattr(args, "oracle_expert_routing", None),
                        optimal_oracle_weights_path=getattr(args, "optimal_oracle_weights_path", None),
                    )

                _log_line("\nMerging results...", log_file=log_path, mirror=mirror, lock=log_lock)
                merged_file = result_dir / "merge.jsonl"
                with open(merged_file, "w", encoding="utf-8") as out:
                    chunks = len(gpus)
                    for idx in range(chunks):
                        chunk_file = result_dir / f"{chunks}_{idx}.jsonl"
                        if chunk_file.exists():
                            out.write(chunk_file.read_text(encoding="utf-8"))
                        else:
                            _log_line(f"Warning: {chunk_file} not found", log_file=log_path, mirror=mirror, lock=log_lock)

                route_stats = None
                if _method_collects_lora_match(args.method):
                    route_stats = _merge_routing_match_stats(
                        result_dir,
                        chunks=len(gpus),
                        eval_task_id=eval_task_id_for_routing,
                        task_name=str(task["name"]),
                        method=str(args.method),
                    )
                    if route_stats:
                        routing_match_total["correct"] += int(route_stats["correct"])
                        routing_match_total["total"] += int(route_stats["total"])
                        gt_w = route_stats.get("gt_lora_weight")
                        gt_part = (
                            f", gt_lora_weight={float(gt_w):.4f}"
                            if gt_w is not None
                            else ""
                        )
                        _log_line(
                            f"{_lora_match_log_prefix(args.method)} {task['name']} (task {task['cur_task']}): "
                            f"{route_stats['correct']}/{route_stats['total']} "
                            f"({route_stats['accuracy']:.2%}){gt_part}",
                            log_file=log_path,
                            mirror=mirror,
                            lock=log_lock,
                        )

                _log_line("\nRunning evaluation...", log_file=log_path, mirror=mirror, lock=log_lock)
                eval_file = _dedupe_merged_jsonl_for_eval(result_dir, merged_file)
                eval_task = EVAL_TASK_MAP.get(task["name"])
                if eval_task is None:
                    raise RuntimeError(f"No evaluation task mapping for {task['name']}")
                if eval_task == "tfp":
                    _run_evaluation(task, result_file=eval_file, output_dir=result_dir)
                    rc = 0
                else:
                    eval_cmd = [sys.executable, "-m", "backbone.shared.eval.eval_unified", eval_task]
                    if eval_task != "gqa":
                        eval_cmd.extend(["--result-file", str(eval_file), "--output-dir", str(result_dir)])
                    if task["eval"].get("eval_args"):
                        task_copy = dict(task)
                        task_copy.pop("output_dir", None)
                        task_copy.pop("result_file", None)
                        eval_cmd.extend(
                            _format_args(
                                task["eval"]["eval_args"],
                                result_file=str(eval_file),
                                output_dir=str(result_dir),
                                **task_copy,
                            )
                        )
                    rc = _stream_run(eval_cmd, cwd=PROJECT_ROOT, env=os.environ.copy(), log_file=log_path, lock=log_lock, mirror=mirror)
                if rc != 0:
                    raise RuntimeError(f"evaluation subprocess failed with code {rc}")

                if str(args.method).strip().lower() in {
                    "disco",
                    "disco_base_0715",
                    "disco_hc",
                    "disco_fecam",
                    "disco_ranpac",
                    "disco_hcsoinn",
                    "disco_ddas",
                }:
                    _write_disco_eval_routing_report(
                        result_dir,
                        task=task,
                        route_stats=route_stats,
                        benchmark=args.benchmark,
                    )
                completed_results.append((dict(task), result_dir))

                rc = 0
            except Exception as e:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"\nTask {task_id} failed: {e}\n")
                if mirror:
                    print(f"Task {task_id} failed: {e}")
                rc = 1

            if rc != 0:
                failed.append(task_id)

    finally:
        if accel_pool is not None:
            accel_pool.shutdown()

    _write_eval_run_summary(
        completed_results,
        method=str(args.method),
        requested_task_ids=task_ids,
        failed_task_ids=failed,
    )

    if routing_match_total["total"] > 0 and _method_collects_lora_match(args.method):
        overall_acc = routing_match_total["correct"] / routing_match_total["total"]
        print(
            f"{_lora_match_log_prefix(args.method)} OVERALL all test samples: "
            f"{routing_match_total['correct']}/{routing_match_total['total']} ({overall_acc:.2%})",
            flush=True,
        )

    if failed:
        if mirror:
            print(f"Failed tasks: {failed}")
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="run.py", description="Single entrypoint: train / infer")
    sub = parser.add_subparsers(dest="command", required=True)

    cfg = _load_run_config()

    p_train = sub.add_parser("train", help="Train tasks")
    p_train.add_argument("tasks", nargs="*", help="Task IDs to train (e.g. 0 1 2)")
    p_train.add_argument("--benchmark", default="coin")
    p_train.add_argument("--gpus", default="0,1")
    p_train.add_argument("--port", type=int, default=29601)
    p_train.add_argument("--debug", action="store_true")
    p_train.add_argument("--method", default="hide_llava")
    p_train.add_argument(
        "--backbone",
        default=None,
        choices=["llava", "internvl"],
        help="MLLM backbone (default: config/run_config.py BACKBONE_DEFAULT or llava)",
    )
    p_train.add_argument(
        "--use-sub-dataset",
        action=argparse.BooleanOptionalAction,
        help="UCIT: append _sub to *.json data paths (default: config/run_config.py TRAIN_DEFAULTS)",
    )
    p_train.add_argument(
        "--train-precision",
        default=None,
        choices=["bf16", "fp16", "8bit", "4bit"],
        help="Training precision (default: config/run_config.py TRAIN_PRECISION, currently 8bit QLoRA).",
    )
    p_train.add_argument(
        "--num-train-epochs",
        default=None,
        help="Override --num_train_epochs for this run (overrides config/methods/<method>.py).",
    )
    p_train.add_argument(
        "--accel-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "训练加速：一次 DeepSpeed 启动内顺序训练多个连续 task，"
            "base/checkpoint/tower/PEFT 只加载一次，task 间只切数据集与 DISCO LoRA 专家。"
        ),
    )
    p_train.add_argument(
        "--post-eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "训练全部成功后自动 infer+eval；"
            "默认 eval task 0..max(训练 task)，checkpoint 取最后一个训练 task。"
        ),
    )
    p_train.add_argument(
        "--post-eval-tasks",
        nargs="*",
        default=None,
        help="--post-eval 时要测评的 task id（默认 0..max(训练 task)）。",
    )
    p_train.add_argument(
        "--post-eval-accel",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--post-eval 是否启用 --accel-eval（默认跟 config/run_config.py INFER_DEFAULTS）。",
    )
    p_train.set_defaults(**{k: v for k, v in cfg["TRAIN_DEFAULTS"].items() if k != "handler"})
    p_train.set_defaults(train_flag_overrides=cfg["TRAIN_FLAG_OVERRIDES"])
    p_train.set_defaults(train_extra_args=cfg["TRAIN_EXTRA_ARGS"])
    p_train.add_argument(
        "--fs500-seed",
        type=int,
        default=None,
        help="FS500 experiment: sampling seed (sets PRISM_FS500_SEED; used with --benchmark uccotr_fs500).",
    )
    p_train.set_defaults(handler=cmd_train)

    p_infer = sub.add_parser("infer", help="Infer+eval tasks")
    p_infer.add_argument("tasks", nargs="*", help="Task IDs to evaluate (e.g. 0 1 2)")
    p_infer.add_argument("--benchmark", default="coin")
    p_infer.add_argument("--gpus", default="0,1")
    p_infer.add_argument("--checkpoint-task", default="7")
    p_infer.add_argument("--checkpoint-suffix", default="_llava")
    p_infer.add_argument("--model-path", default="")
    p_infer.add_argument("--stage", default="MoELoRA")
    p_infer.add_argument(
        "--run-stamp",
        default="",
        help="Optional result/log run stamp, useful for matching nohup file names.",
    )
    p_infer.add_argument("--temperature", default="0")
    p_infer.add_argument("--conv-mode", default=DEFAULT_CONV_MODE)
    p_infer.add_argument("--method", default="hide_llava")
    p_infer.add_argument(
        "--backbone",
        default=None,
        choices=["llava", "internvl"],
        help="MLLM backbone (default: config/run_config.py BACKBONE_DEFAULT or llava)",
    )
    p_infer.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Inference batch size for backbone.shared.eval.model_unified (overrides config/methods/<method>.py INFER_DEFAULTS.batch_size)",
    )
    p_infer.add_argument(
        "--question-file-override",
        default="",
        help=(
            "Override the task question JSON for inference only. "
            "The task image_folder, eval_annotation_path, and eval_task_id still come from the benchmark task."
        ),
    )
    p_infer.add_argument(
        "--cl-task-num",
        dest="cl_task_num",
        type=int,
        default=None,
        help="Explicit CL task_num passed to model_unified --task-num, useful when a checkpoint was trained with a different task count.",
    )
    p_infer.add_argument(
        "--eval-task-id-override",
        type=int,
        default=None,
        help=(
            "Override the routing ground-truth eval_task_id only. "
            "Useful when a checkpoint uses legacy LoRA ids while the benchmark task ids changed."
        ),
    )
    p_infer.add_argument(
        "--use-sub-dataset",
        action=argparse.BooleanOptionalAction,
        help="UCIT: append _sub to *.json data paths (default: config/run_config.py INFER_DEFAULTS)",
    )
    p_infer.add_argument(
        "--load-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="4-bit LLM inference (overrides config/run_config.py INFER_PRECISION when set).",
    )
    p_infer.add_argument(
        "--load-8bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="8-bit LLM inference (overrides INFER_PRECISION; takes precedence over --load-4bit).",
    )
    p_infer.add_argument(
        "--accel-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "加速测评：每 GPU 启动常驻 worker，checkpoint/base/CLIP 只加载一次，"
            "多 task 顺序 eval 时仅切换数据集与 eval_task_id（不重载模型）。"
        ),
    )
    p_infer.add_argument(
        "--top1-expert-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "SAME 推理 Top-1 Expert Routing：原型相似度 softmax 后仅保留 argmax expert（one-hot）。"
            "默认关闭；也可用 config/methods/same.py 的 top1_expert_routing。"
        ),
    )
    p_infer.add_argument(
        "--oracle-expert-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "SAME 推理 Oracle Routing：强制使用 ground-truth task 对应 expert（one-hot，数据泄露上界）。"
            "默认关闭；也可用 config/methods/same.py 的 oracle_expert_routing。"
        ),
    )
    p_infer.add_argument(
        "--optimal-oracle-weights",
        dest="optimal_oracle_weights_path",
        default=None,
        help=(
            "SAME optimal-oracle：读取 task_id -> task-end router mixture 的 JSON，"
            "按 eval_task_id 固定 mixture 进行推理。"
        ),
    )
    p_infer.add_argument(
        "--fs500-seed",
        type=int,
        default=None,
        help="FS500 experiment: sampling seed (sets PRISM_FS500_SEED).",
    )
    p_infer.set_defaults(**{k: v for k, v in cfg["INFER_DEFAULTS"].items() if k != "handler"})
    p_infer.set_defaults(handler=cmd_infer)

    args = parser.parse_args()
    rc = int(args.handler(args))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
