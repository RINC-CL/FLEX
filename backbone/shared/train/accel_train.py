"""Persistent multi-task training runner.

This entrypoint is launched once by DeepSpeed and trains contiguous CL tasks in
sequence while keeping the base model resident on each rank.
"""
import argparse
import gc
import json
import os
import pathlib
import shutil
import sys
import time
from datetime import datetime
from typing import Any


def _configure_thread_env() -> None:
    raw_threads = str(os.environ.get("PRISM_TRAIN_CPU_THREADS", "1")).strip() or "1"
    try:
        train_cpu_threads = max(1, int(raw_threads))
    except ValueError:
        train_cpu_threads = 1
    thread_value = str(train_cpu_threads)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "MAX_JOBS",
    ):
        os.environ[key] = thread_value
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


_configure_thread_env()

# Keep the same memory patch behavior as train_mem.py.
from backbone.shared.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn

replace_llama_attn_with_flash_attn()

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch

try:
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
except Exception:
    pass

from backbone.shared.train.trainer import MLLMTrainer
from core import (
    load_config,
    load_model_for_train,
    make_supervised_data_module,
    save_model,
)
from core.config_loader import merge_benchmark_task_num_into, merge_method_config_into
from method.base.callback import CLTrainerCallback
from utils.truncated_image_stats import (
    format_truncated_image_report,
    init_truncated_image_stats,
)


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    for key in ("RANK", "LOCAL_RANK"):
        try:
            return int(os.environ.get(key, "-1"))
        except ValueError:
            continue
    return -1


def _is_rank0() -> bool:
    r = _rank()
    return r in (-1, 0)


def _rank0_print(*args, **kwargs) -> None:
    if _is_rank0():
        print(*args, **kwargs, flush=True)


def _cleanup_lingering_child_processes(label: str) -> None:
    """Terminate direct child processes left after a task's Trainer is released.

    DataLoader workers should normally exit when the trainer/dataloader objects are
    dropped.  In persistent multi-task training, a stale worker from one task can
    otherwise survive into the next task and silently accumulate.
    """
    try:
        import psutil
    except Exception:
        return
    try:
        current = psutil.Process()
        children = current.children(recursive=False)
    except Exception:
        return
    killable = []
    skipped = []
    for child in children:
        try:
            name = child.name().lower()
            cmdline = " ".join(child.cmdline()).lower()
        except Exception:
            name = ""
            cmdline = ""
        descriptor = f"{name} {cmdline}"
        if "wandb" in descriptor:
            skipped.append(child)
            continue
        killable.append(child)
    if not killable:
        if skipped and _is_rank0():
            _rank0_print(
                f"[accel-train-workers] {label}: skipped {len(skipped)} non-worker child processes"
            )
        return
    if _is_rank0():
        summaries = []
        for child in killable[:8]:
            try:
                summaries.append(f"{child.pid}:{child.name()}")
            except Exception:
                summaries.append(str(getattr(child, "pid", "?")))
        more = "" if len(killable) <= 8 else f" ... +{len(killable) - 8}"
        skip = "" if not skipped else f"; skipped={len(skipped)}"
        _rank0_print(
            f"[accel-train-workers] {label}: cleaning {len(killable)} direct child processes "
            f"({', '.join(summaries)}{more}){skip}"
        )
    for child in killable:
        try:
            child.terminate()
        except Exception:
            pass
    try:
        gone, alive = psutil.wait_procs(killable, timeout=5)
    except Exception:
        alive = []
    for child in alive:
        try:
            child.kill()
        except Exception:
            pass
    if _is_rank0():
        _rank0_print(
            f"[accel-train-workers] {label}: cleaned={len(killable) - len(alive)} killed={len(alive)}"
        )


def _dist_barrier(label: str) -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        if _is_rank0():
            print(f"[accel-train] barrier passed: {label}", flush=True)


def _fmt_seconds(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    mins, sec = divmod(seconds, 60.0)
    hours, mins = divmod(int(mins), 60)
    if hours:
        return f"{hours}h{mins:02d}m{sec:05.2f}s"
    if mins:
        return f"{mins}m{sec:05.2f}s"
    return f"{sec:.2f}s"


def _fmt_mib(num_bytes: int | float) -> str:
    return f"{float(num_bytes) / (1024 ** 2):.1f}MiB"


def _log_cuda_memory(label: str) -> None:
    if not _is_rank0() or not torch.cuda.is_available():
        return
    try:
        idx = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(idx)
        reserved = torch.cuda.memory_reserved(idx)
        max_allocated = torch.cuda.max_memory_allocated(idx)
        max_reserved = torch.cuda.max_memory_reserved(idx)
        _rank0_print(
            "[accel-train-mem] "
            f"{label} device=cuda:{idx} "
            f"allocated={_fmt_mib(allocated)} reserved={_fmt_mib(reserved)} "
            f"max_allocated={_fmt_mib(max_allocated)} max_reserved={_fmt_mib(max_reserved)}"
        )
    except Exception as exc:
        _rank0_print(f"[accel-train-mem] {label} unavailable: {exc}")


def _model_footprint(model: Any) -> tuple[int, int, int, int, int]:
    parameter_count = parameter_bytes = trainable_count = buffer_count = buffer_bytes = 0
    for parameter in model.parameters():
        parameter_count += parameter.numel()
        parameter_bytes += parameter.numel() * parameter.element_size()
        if parameter.requires_grad:
            trainable_count += parameter.numel()
    for buffer in model.buffers():
        buffer_count += buffer.numel()
        buffer_bytes += buffer.numel() * buffer.element_size()
    return parameter_count, parameter_bytes, trainable_count, buffer_count, buffer_bytes


def _log_and_validate_model_footprint(label: str, model: Any, model_args: Any) -> None:
    footprint = _model_footprint(model)
    parameter_count, parameter_bytes, trainable_count, buffer_count, buffer_bytes = footprint
    if _is_rank0():
        _rank0_print(
            "[accel-train-model] "
            f"{label} parameters={parameter_count} parameter_bytes={_fmt_mib(parameter_bytes)} "
            f"trainable={trainable_count} buffer_elements={buffer_count} "
            f"buffer_bytes={_fmt_mib(buffer_bytes)}"
        )
    # SAME allocates all experts up front.  A changing footprint therefore
    # indicates a real model-growth bug, while flat footprint + rising CUDA
    # allocation identifies leaked training runtime state.
    if str(getattr(model_args, "method", "") or "").strip().lower() != "same":
        return
    # DeepSpeed may legitimately cast FP32 parameters/buffers to BF16 during
    # the first Trainer lifecycle, halving byte size without changing model
    # structure.  Validate element counts, while logging byte sizes above only
    # as dtype/memory diagnostics.
    structure = (parameter_count, trainable_count, buffer_count)
    expected = getattr(model, "_accel_train_same_structure", None)
    if expected is None:
        setattr(model, "_accel_train_same_structure", structure)
    elif expected != structure:
        raise RuntimeError(
            f"SAME model structure changed across persistent tasks: expected={expected}, actual={structure}"
        )


def _set_sys_argv(script_args: list[str], passthrough: list[str]) -> None:
    sys.argv = [sys.argv[0], *[str(x) for x in script_args], *[str(x) for x in passthrough]]


def _normalize_later_task_config(model_args: Any, training_args: Any) -> None:
    """Mirror the config normalization that load_model_for_train performs."""
    merge_method_config_into(model_args)
    merge_benchmark_task_num_into(model_args)
    if getattr(training_args, "lora_enable", False):
        for name in ("lora_r", "lora_alpha", "lora_dropout"):
            if hasattr(model_args, name):
                value = getattr(model_args, name)
                if value is not None:
                    setattr(training_args, name, value)
        model_args.lora_r = training_args.lora_r
        model_args.lora_alpha = training_args.lora_alpha
        model_args.lora_dropout = training_args.lora_dropout


def _copy_runtime_data_attrs(dst: Any, src: Any) -> None:
    """Carry model-initialized multimodal runtime objects to a newly parsed data_args."""
    for name in (
        "image_processor",
        "is_multimodal",
        "mm_use_im_start_end",
        "mm_use_im_patch_token",
        "image_token_length",
    ):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))


def _update_existing_config(config: Any, model_args: Any) -> None:
    for name, value in vars(model_args).items():
        try:
            setattr(config, name, value)
        except Exception:
            pass


def _sync_task_state(model: Any, model_args: Any) -> None:
    cur_task = int(getattr(model_args, "cur_task", 0) or 0)
    task_num = getattr(model_args, "task_num", None)

    integration = getattr(model, "_integration", None)
    if integration is not None and hasattr(integration, "config"):
        _update_existing_config(integration.config, model_args)

    if hasattr(model, "set_cur_task"):
        try:
            model.set_cur_task(cur_task, task_num)
        except TypeError:
            model.set_cur_task(cur_task)
        except Exception:
            pass

    if hasattr(model, "set_task_id"):
        model.set_task_id(cur_task)
    context = getattr(model, "cl_context", None)
    if context is not None:
        context.task_id = cur_task
        context.is_training = True
    try:
        model.current_task_id = cur_task
    except Exception:
        pass

    if integration is not None and hasattr(integration, "_set_lora_id_on_layers"):
        integration._set_lora_id_on_layers(model, cur_task)
    elif integration is not None and hasattr(integration, "sync_same_cur_task"):
        integration.sync_same_cur_task(model)
    else:
        for module in model.modules():
            if hasattr(module, "lora_id"):
                module.lora_id = cur_task


def _reset_persistent_method_state_for_new_task(model: Any, model_args: Any) -> None:
    """Match the per-task model reconstruction performed by standard training."""
    integration = getattr(model, "_integration", None)
    hook = getattr(integration, "prepare_for_new_task", None)
    if not callable(hook):
        return
    cur_task = int(getattr(model_args, "cur_task", 0) or 0)
    report = hook(model, cur_task)
    _rank0_print(
        f"[accel-train] reset persistent method state for task {cur_task}: {report}"
    )


def _write_disco_train_report(model: Any, model_args: Any, data_args: Any, training_args: Any) -> None:
    integration = getattr(model, "_integration", None)
    if integration is None or not hasattr(integration, "write_training_lora_report"):
        return
    if str(getattr(model_args, "method", "") or "").strip().lower() != "disco":
        return
    dataset_name = None
    if getattr(data_args, "data_path", None):
        dataset_name = os.path.basename(str(data_args.data_path))
    integration.write_training_lora_report(
        task_id=int(getattr(model_args, "cur_task", 0) or 0),
        task_num=int(getattr(model_args, "task_num", 0) or 0),
        dataset_name=dataset_name,
        output_dir=getattr(training_args, "output_dir", None),
    )


def _set_truncated_stats_path(training_args: Any) -> None:
    stats_file = pathlib.Path(training_args.output_dir) / ".truncated_image_stats.json"
    os.environ["PYPRISM_TRUNCATED_IMAGE_STATS"] = str(stats_file)
    if int(getattr(training_args, "local_rank", -1)) in (0, -1):
        init_truncated_image_stats(training_args.output_dir)


def _prepare_wandb_for_task(training_args: Any) -> None:
    """Start a fresh W&B run per task when using persistent multi-task training."""
    run_name = getattr(training_args, "run_name", None)
    if not run_name:
        return
    report_to = getattr(training_args, "report_to", None)
    destinations = report_to if isinstance(report_to, (list, tuple)) else [report_to]
    if "wandb" not in {str(x).lower() for x in destinations if x}:
        return
    os.environ["WANDB_NAME"] = str(run_name)
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass


def _build_trainer(model: Any, tokenizer: Any, model_args: Any, training_args: Any, data_module: dict) -> MLLMTrainer:
    cl_cb = CLTrainerCallback(model_args, model)
    trainer = MLLMTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[cl_cb],
        **data_module,
    )
    cl_cb.trainer = trainer
    return trainer


def _cleanup_intermediate_checkpoints(output_dir: str) -> None:
    if not _is_rank0():
        return
    root = pathlib.Path(output_dir)
    for child in root.glob("checkpoint-*"):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)


def _unwrap_trainer_model(trainer: MLLMTrainer, fallback: Any) -> Any:
    try:
        from accelerate.utils import unwrap_model

        return unwrap_model(trainer.model)
    except Exception:
        model = getattr(trainer, "model", fallback)
        return model.module if hasattr(model, "module") else model


_DEEPSPEED_PARAM_ATTRS = (
    "ds_id",
    "ds_status",
    "ds_tensor",
    "ds_shape",
    "ds_numel",
    "ds_param",
    "ds_grad_is_ready",
    "grad_accum",
    "param_idx_in_group",
    "_hp_mapping",
    "_zero_optimizer",
)


def _strip_deepspeed_runtime_from_module(module: Any) -> None:
    """Remove ZeRO bookkeeping left on parameters after a DeepSpeed Trainer finishes."""
    for param in module.parameters():
        param.grad = None
        for attr in _DEEPSPEED_PARAM_ATTRS:
            if hasattr(param, attr):
                try:
                    delattr(param, attr)
                except Exception:
                    pass


def _clear_optimizer_state(optimizer: Any) -> None:
    """Release optimizer-owned tensors without touching persistent parameters."""
    seen = set()
    current = optimizer
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        state = getattr(current, "state", None)
        if hasattr(state, "clear"):
            try:
                state.clear()
            except Exception:
                pass
        current = getattr(current, "optimizer", None)


def _clear_trainer_callback_cycles(trainer: Any) -> None:
    handler = getattr(trainer, "callback_handler", None)
    callbacks = getattr(handler, "callbacks", None)
    if callbacks is None:
        return
    for callback in callbacks:
        if hasattr(callback, "trainer"):
            try:
                callback.trainer = None
            except Exception:
                pass
    try:
        handler.callbacks = []
    except Exception:
        pass


def _release_trainer_and_model(trainer: MLLMTrainer, model: Any) -> Any:
    """Tear down DeepSpeed/Accelerate so the next task can build a fresh Trainer."""
    # Capture the persistent module before removing any wrapper references.
    model = _unwrap_trainer_model(trainer, model)
    engine = getattr(trainer, "deepspeed", None)
    ds_optimizer = getattr(engine, "optimizer", None) if engine is not None else None
    if engine is not None:
        try:
            engine.destroy()
        except Exception as exc:
            _rank0_print(f"[accel-train] deepspeed destroy warning: {exc}")
    _clear_optimizer_state(ds_optimizer)

    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        for fn_name in ("end_training", "free_memory"):
            fn = getattr(accelerator, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    _strip_deepspeed_runtime_from_module(model)
    try:
        model.zero_grad(set_to_none=True)
    except Exception:
        pass

    # DeepSpeed's stage-2 ``destroy`` removes hooks but intentionally retains
    # its flat fp16/fp32 buffers.  Break every owner/cycle before collecting;
    # otherwise one optimizer-sized allocation survives each persistent task.
    _clear_trainer_callback_cycles(trainer)
    for attr in (
        "optimizer",
        "lr_scheduler",
        "deepspeed",
        "model_wrapped",
        "model",
        "_train_dataloader",
    ):
        if hasattr(trainer, attr):
            try:
                setattr(trainer, attr, None)
            except Exception:
                pass
    if engine is not None:
        for attr in (
            "optimizer",
            "lr_scheduler",
            "training_dataloader",
            "module",
        ):
            if hasattr(engine, attr):
                try:
                    setattr(engine, attr, None)
                except Exception:
                    pass

    del ds_optimizer, engine, accelerator, trainer
    gc.collect()
    _cleanup_lingering_child_processes("after-trainer-gc")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        _log_cuda_memory("after-empty-cache")
    _dist_barrier("trainer-released")
    return model


def _parse_runner_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Persistent accelerated training runner")
    parser.add_argument("--accel-train-plan", required=True)
    return parser.parse_known_args()


def _load_task_config(task: dict, passthrough: list[str]) -> tuple[Any, Any, Any]:
    _set_sys_argv(task["train_args"], passthrough)
    return load_config()


def _train_one_task(
    *,
    task: dict,
    task_index: int,
    task_count: int,
    model: Any,
    tokenizer: Any,
    model_args: Any,
    data_args: Any,
    training_args: Any,
    prepared_by_loader: bool,
) -> tuple[Any, dict[str, Any]]:
    task_total_start = time.perf_counter()
    _rank0_print(
        "\n"
        f"[accel-train] task {task_index + 1}/{task_count}: "
        f"id={task['task_id']} cur_task={task['cur_task']} dataset={task['name']}"
    )
    _rank0_print(
        f"[accel-train] data={task['train_data_path']} output={task['output_dir']}"
    )
    _log_cuda_memory(f"task-{task['cur_task']}-start")
    _log_and_validate_model_footprint(
        f"task-{task['cur_task']}-start", model, model_args
    )
    run_name = getattr(training_args, "run_name", None) or task.get("wandb_run_name")
    if run_name:
        _rank0_print(f"[accel-train] wandb run_name={run_name}")
    _prepare_wandb_for_task(training_args)

    _set_truncated_stats_path(training_args)
    _sync_task_state(model, model_args)
    if task_index > 0:
        _reset_persistent_method_state_for_new_task(model, model_args)
    _write_disco_train_report(model, model_args, data_args, training_args)

    integration = getattr(model, "_integration", None)
    if not prepared_by_loader and integration is not None:
        prepare_data = getattr(integration, "prepare_training_data", None)
        if callable(prepare_data):
            prepare_data(data_args, model_args, training_args)
    _dist_barrier(f"task-{task['cur_task']}-prepared")
    _log_cuda_memory(f"task-{task['cur_task']}-prepared")

    data_module_start = time.perf_counter()
    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    data_module_seconds = time.perf_counter() - data_module_start
    _dist_barrier(f"task-{task['cur_task']}-data-ready")
    _log_cuda_memory(f"task-{task['cur_task']}-data-ready")

    model.train()
    trainer = _build_trainer(model, tokenizer, model_args, training_args, data_module)
    _log_cuda_memory(f"task-{task['cur_task']}-trainer-built")
    train_start = time.perf_counter()
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        _rank0_print(f"[accel-train] resuming from checkpoint in {training_args.output_dir}")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    train_seconds = time.perf_counter() - train_start

    if int(getattr(training_args, "local_rank", -1)) in (0, -1):
        _rank0_print(format_truncated_image_report())

    save_start = time.perf_counter()
    trainer.save_state()
    save_model(model, training_args, trainer=trainer)
    _cleanup_intermediate_checkpoints(training_args.output_dir)
    save_seconds = time.perf_counter() - save_start
    _dist_barrier(f"task-{task['cur_task']}-saved")
    _log_cuda_memory(f"task-{task['cur_task']}-saved")

    model = _release_trainer_and_model(trainer, model)
    _log_cuda_memory(f"task-{task['cur_task']}-released")
    _log_and_validate_model_footprint(
        f"task-{task['cur_task']}-released", model, model_args
    )

    total_seconds = time.perf_counter() - task_total_start
    summary = {
        "task_id": int(task["task_id"]),
        "cur_task": int(task["cur_task"]),
        "dataset": str(task["name"]),
        "output_dir": str(task["output_dir"]),
        "data_module_seconds": data_module_seconds,
        "train_seconds": train_seconds,
        "save_seconds": save_seconds,
        "total_seconds": total_seconds,
    }
    _rank0_print(
        "[accel-train-time] "
        f"dataset={summary['dataset']} task_id={summary['task_id']} "
        f"train={_fmt_seconds(train_seconds)} save={_fmt_seconds(save_seconds)} "
        f"total={_fmt_seconds(total_seconds)}"
    )
    return model, summary


def main() -> None:
    args, passthrough = _parse_runner_args()
    plan_path = pathlib.Path(args.accel_train_plan)
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    tasks = list(plan.get("tasks") or [])
    if not tasks:
        raise SystemExit(f"No tasks found in accel train plan: {plan_path}")

    from backbone.shared.runtime_logging import configure_prism_logging_from_env
    from backbone.shared.train.checkpoint_use_reentrant_patch import (
        apply_gradient_checkpoint_use_reentrant_false,
    )

    configure_prism_logging_from_env("TRAIN")
    apply_gradient_checkpoint_use_reentrant_false()
    try:
        import deepspeed.runtime.utils as _ds_util

        _ds_util.see_memory_usage = lambda msg, force=False: None
    except Exception:
        pass

    total_start = time.perf_counter()
    _rank0_print(
        f"[accel-train] started at {datetime.now().isoformat(timespec='seconds')} "
        f"| benchmark={plan.get('benchmark')} method={plan.get('method')} tasks={len(tasks)}"
    )
    _rank0_print(f"[accel-train] plan={plan_path}")

    first_model_args, first_data_args, first_training_args = _load_task_config(tasks[0], passthrough)
    _set_truncated_stats_path(first_training_args)
    model, tokenizer, first_data_args = load_model_for_train(
        first_model_args,
        first_data_args,
        first_training_args,
    )
    runtime_data_args = first_data_args
    summaries: list[dict[str, Any]] = []

    for i, task in enumerate(tasks):
        if i == 0:
            model_args, data_args, training_args = first_model_args, first_data_args, first_training_args
            prepared_by_loader = True
        else:
            model_args, data_args, training_args = _load_task_config(task, passthrough)
            _normalize_later_task_config(model_args, training_args)
            _copy_runtime_data_attrs(data_args, runtime_data_args)
            prepared_by_loader = False

        model, summary = _train_one_task(
            task=task,
            task_index=i,
            task_count=len(tasks),
            model=model,
            tokenizer=tokenizer,
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
            prepared_by_loader=prepared_by_loader,
        )
        summaries.append(summary)

    total_seconds = time.perf_counter() - total_start
    _rank0_print("\n[accel-train-time] per-dataset summary:")
    for item in summaries:
        _rank0_print(
            "[accel-train-time] "
            f"task={item['task_id']} cur_task={item['cur_task']} dataset={item['dataset']} "
            f"train={_fmt_seconds(item['train_seconds'])} "
            f"save={_fmt_seconds(item['save_seconds'])} "
            f"total={_fmt_seconds(item['total_seconds'])}"
        )
    _rank0_print(
        f"[accel-train-time] TOTAL tasks={len(summaries)} wall={_fmt_seconds(total_seconds)}"
    )


if __name__ == "__main__":
    main()
