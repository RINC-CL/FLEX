"""GPU-resident workers for multi-task eval (load model once, swap dataset per task).

Enable with ``run.py infer --accel-eval``.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

_SHUTDOWN = "__shutdown__"

def _configure_worker_threads() -> int:
    """Keep per-GPU workers from oversubscribing CPU thread pools."""
    raw = os.environ.get("PRISM_ACCEL_WORKER_THREADS", "1").strip() or "1"
    try:
        threads = max(1, int(raw))
    except ValueError:
        threads = 1
    value = str(threads)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "MAX_JOBS",
    ):
        os.environ[key] = value
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    return threads


@dataclass
class AccelModelConfig:
    """Static load configuration shared across all eval tasks."""

    model_path: str
    model_base: str
    train_method: str
    benchmark: str
    backbone_id: str
    vision_tower: str | None
    routing_vision_tower: str | None
    text_tower: str | None
    load_4bit: bool | None
    load_8bit: bool | None
    batch_size: int
    temperature: float
    conv_mode: str
    top1_expert_routing: bool | None = None
    oracle_expert_routing: bool | None = None
    optimal_oracle_weights_path: str | None = None


@dataclass
class AccelChunkJob:
    """One data-parallel chunk for a single benchmark task."""

    task_id: int
    task_name: str
    ui_method: str
    question_file: str
    image_folder: str
    answers_file: str
    num_chunks: int
    chunk_idx: int
    eval_task_id: int
    extra_cli: list[str] = field(default_factory=list)


def build_accel_model_config(
    *,
    model_path: str,
    paths: dict,
    train_method: str,
    benchmark: str,
    backbone_id: str,
    batch_size: int,
    temperature: str | float,
    conv_mode: str,
    load_4bit: bool | None,
    load_8bit: bool | None,
    top1_expert_routing: bool | None = None,
    oracle_expert_routing: bool | None = None,
    optimal_oracle_weights_path: str | None = None,
) -> AccelModelConfig:
    from config.backbone.registry import infer_precision_flags, resolve_backbone_id
    from utils.infer_paths import resolve_method_infer_tower_paths, should_load_routing_vision_tower

    bid = resolve_backbone_id(backbone_id)
    mllm_vision = paths.get("VISION_TOWER_PATH")
    method_paths = resolve_method_infer_tower_paths(train_method)
    routing = method_paths.get("routing_vision_tower")
    if routing and not should_load_routing_vision_tower(routing, mllm_vision):
        routing = None
    text = method_paths.get("text_tower")
    use_8bit, use_4bit, _ = infer_precision_flags(load_4bit=load_4bit, load_8bit=load_8bit)
    return AccelModelConfig(
        model_path=str(model_path),
        model_base=str(paths["BASE_MODEL_PATH"]),
        train_method=str(train_method),
        benchmark=str(benchmark),
        backbone_id=bid,
        vision_tower=mllm_vision,
        routing_vision_tower=routing,
        text_tower=text,
        load_4bit=use_4bit,
        load_8bit=use_8bit,
        batch_size=int(batch_size),
        temperature=float(temperature),
        conv_mode=str(conv_mode),
        top1_expert_routing=top1_expert_routing,
        oracle_expert_routing=oracle_expert_routing,
        optimal_oracle_weights_path=optimal_oracle_weights_path,
    )


def _build_adapter(ui_method: str):
    from backbone.shared.eval.task_adapters import DefaultTaskAdapter, ScienceQATaskAdapter

    if ui_method == "scienceqa":
        return ScienceQATaskAdapter()
    return DefaultTaskAdapter(recursive_image_search=True, auto_mmtag_for_plain=False)


def _job_to_namespace(job: AccelChunkJob, cfg: AccelModelConfig) -> Namespace:
    ns = Namespace(
        model_path=cfg.model_path,
        model_base=cfg.model_base,
        method=cfg.train_method,
        clmethod=cfg.train_method,
        benchmark=cfg.benchmark,
        backbone=cfg.backbone_id,
        vision_tower=cfg.vision_tower,
        routing_vision_tower=cfg.routing_vision_tower,
        text_tower=cfg.text_tower,
        load_4bit=cfg.load_4bit,
        load_8bit=cfg.load_8bit,
        batch_size=cfg.batch_size,
        temperature=cfg.temperature,
        conv_mode=cfg.conv_mode,
        question_file=job.question_file,
        image_folder=job.image_folder,
        answers_file=job.answers_file,
        num_chunks=job.num_chunks,
        chunk_idx=job.chunk_idx,
        eval_task_id=job.eval_task_id,
        num_beams=1,
        max_new_tokens=128,
        top_p=None,
        flush_each_line=True,
        model_name=None,
        cl_task_num=None,
        top1_expert_routing=cfg.top1_expert_routing,
        oracle_expert_routing=cfg.oracle_expert_routing,
        optimal_oracle_weights_path=cfg.optimal_oracle_weights_path,
    )
    if job.ui_method == "scienceqa":
        # UCCOTR ScienceQA eval only scores the option letter; the long ScienceQA
        # default is for reasoning-style generation and makes accel-eval crawl.
        ns.max_new_tokens = 16
        ns.mm_text_select_layer = ""
        ns.answer_prompter = False
        ns.single_pred_prompt = True
    _apply_extra_cli(ns, job.extra_cli)
    return ns


def _apply_extra_cli(ns: Namespace, extra_cli: list[str]) -> None:
    """Apply task-specific inference CLI flags (e.g. ScienceQA --single-pred-prompt)."""
    i = 0
    while i < len(extra_cli):
        token = extra_cli[i]
        if not token.startswith("--"):
            i += 1
            continue
        key = token.lstrip("-").replace("-", "_")
        if key == "task_num":
            key = "cl_task_num"
        if i + 1 < len(extra_cli) and not extra_cli[i + 1].startswith("--"):
            val = extra_cli[i + 1]
            if val.lower() in ("true", "false"):
                setattr(ns, key, val.lower() == "true")
            else:
                try:
                    setattr(ns, key, int(val))
                except ValueError:
                    try:
                        setattr(ns, key, float(val))
                    except ValueError:
                        setattr(ns, key, val)
            i += 2
        else:
            setattr(ns, key, True)
            i += 1


def _bind_worker_gpu(gpu_id: int) -> str:
    """Pin a worker without mutating CUDA visibility after torch import."""
    import torch

    existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing:
        visible = [token.strip() for token in existing.split(",") if token.strip()]
        if str(gpu_id) in visible:
            local_id = visible.index(str(gpu_id))
        elif len(visible) == 1:
            local_id = 0
        else:
            raise RuntimeError(
                f"GPU {gpu_id} is not in CUDA_VISIBLE_DEVICES={existing}"
            )
    else:
        local_id = int(gpu_id)
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA unavailable in accel worker for requested GPU {gpu_id}"
        )
    torch.cuda.set_device(local_id)
    return str(gpu_id)

def _worker_main(
    worker_id: int,
    gpu_id: int,
    cfg: AccelModelConfig,
    job_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    physical_gpu = _bind_worker_gpu(gpu_id)
    # Avoid 16 workers' tqdm refresh (\r) hammering the same nohup log (stdout lock).
    os.environ["PRISM_ACCEL_WORKER"] = "1"
    worker_threads = _configure_worker_threads()
    try:
        from backbone.shared.eval.inference_engine import InferenceEngine

        context = None
        engine: InferenceEngine | None = None
        current_ui_method: str | None = None

        print(
            f"[accel-eval] worker {worker_id} on GPU {physical_gpu}: ready "
            f"(cpu_threads={worker_threads})",
            flush=True,
        )

        while True:
            job = job_queue.get()
            if job is None or job == _SHUTDOWN:
                break
            assert isinstance(job, AccelChunkJob)
            try:
                if engine is None or job.ui_method != current_ui_method:
                    engine = InferenceEngine(adapter=_build_adapter(job.ui_method))
                    current_ui_method = job.ui_method
                args = _job_to_namespace(job, cfg)
                args.disable_tqdm = True
                if context is None:
                    print(
                        f"[accel-eval] worker {worker_id}: loading model (once)...",
                        flush=True,
                    )
                    context = engine.create_context(args)
                    print(
                        f"[accel-eval] worker {worker_id}: model loaded",
                        flush=True,
                    )
                else:
                    InferenceEngine.prepare_next_task(context, args, engine.adapter)
                print(
                    f"[accel-eval] worker {worker_id}: task {job.task_id} "
                    f"{job.task_name} chunk {job.chunk_idx}/{job.num_chunks}",
                    flush=True,
                )
                engine.run_with_context(context, args)
                result_queue.put(
                    {
                        "status": "ok",
                        "worker_id": worker_id,
                        "chunk_idx": job.chunk_idx,
                        "task_id": job.task_id,
                    }
                )
            except Exception as exc:
                result_queue.put(
                    {
                        "status": "error",
                        "worker_id": worker_id,
                        "chunk_idx": job.chunk_idx,
                        "task_id": job.task_id,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
    except Exception as exc:
        result_queue.put(
            {
                "status": "fatal",
                "worker_id": worker_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


class AccelEvalPool:
    """One persistent worker per GPU; model weights loaded once per worker."""

    def __init__(self, gpus: list[int], model_config: AccelModelConfig) -> None:
        self.gpus = list(gpus)
        self.model_config = model_config
        self._ctx = mp.get_context("spawn")
        self._job_queues: list[mp.Queue] = []
        self._result_queue: mp.Queue | None = None
        self._processes: list[mp.Process] = []
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._result_queue = self._ctx.Queue()
        for worker_id, gpu_id in enumerate(self.gpus):
            q: mp.Queue = self._ctx.Queue()
            self._job_queues.append(q)
            proc = self._ctx.Process(
                target=_worker_main,
                args=(worker_id, gpu_id, self.model_config, q, self._result_queue),
                daemon=True,
            )
            proc.start()
            self._processes.append(proc)
        self._started = True
        print(
            f"[accel-eval] started {len(self.gpus)} GPU worker(s); "
            f"model loads once per worker, reused across tasks",
            flush=True,
        )

    def shutdown(self) -> None:
        if not self._started:
            return
        for q in self._job_queues:
            q.put(_SHUTDOWN)
        for proc in self._processes:
            proc.join(timeout=120)
            if proc.is_alive():
                proc.terminate()
        self._processes.clear()
        self._job_queues.clear()
        self._started = False
        print("[accel-eval] workers shut down", flush=True)

    def run_task_chunks(
        self,
        *,
        task: dict,
        task_id: int,
        result_dir: Path,
        ui_method: str,
        image_folder: str,
        eval_task_id: int,
        inference_args: list[str] | None = None,
        on_chunk_done: Callable[[int, bool, str | None], None] | None = None,
    ) -> list[int]:
        """Dispatch all chunks for one task; return failed chunk indices."""
        if not self._started or self._result_queue is None:
            raise RuntimeError("AccelEvalPool.start() was not called")

        chunks = len(self.gpus)
        extra = list(inference_args or [])
        jobs: list[AccelChunkJob] = []
        for idx in range(chunks):
            jobs.append(
                AccelChunkJob(
                    task_id=int(task_id),
                    task_name=str(task["name"]),
                    ui_method=ui_method,
                    question_file=str(task["test_data_path"]),
                    image_folder=str(image_folder),
                    answers_file=str(result_dir / f"{chunks}_{idx}.jsonl"),
                    num_chunks=chunks,
                    chunk_idx=idx,
                    eval_task_id=int(eval_task_id),
                    extra_cli=extra,
                )
            )
            self._job_queues[idx].put(jobs[idx])

        failed: list[int] = []
        pending = chunks
        while pending > 0:
            msg = self._result_queue.get()
            if msg.get("status") == "fatal":
                raise RuntimeError(
                    f"Accel worker {msg.get('worker_id')} fatal: {msg.get('error')}\n"
                    f"{msg.get('traceback', '')}"
                )
            chunk_idx = int(msg.get("chunk_idx", -1))
            ok = msg.get("status") == "ok"
            err = None if ok else msg.get("traceback") or msg.get("error")
            if not ok:
                failed.append(chunk_idx)
            if on_chunk_done is not None:
                on_chunk_done(chunk_idx, ok, err)
            pending -= 1
        return sorted(set(failed))

    def __enter__(self) -> "AccelEvalPool":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.shutdown()
