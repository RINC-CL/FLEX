import json
import os
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import shortuuid
import torch
from PIL import Image
from tqdm import tqdm

from backbone.shared.multimodal.data_processor import get_model_name_from_path

from backbone.shared.data import InferenceDataset


def _progress_ts() -> str:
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


def _describe_infer_sample_for_error(
    sample: Dict[str, Any],
    dataset_index: int,
    image_folder: str,
) -> str:
    """Human-readable one-sample dump when inference fails (log / stderr)."""
    qid = sample.get("question_id", sample.get("id"))
    text = sample.get("text") or sample.get("question") or ""
    img = sample.get("image")
    n_img_mentions = str(text).lower().count("<image>")
    lines = [
        f"  [dataset index {dataset_index}] question_id={qid!r}",
        f"    image field: {img!r}",
        f"    '<image>' occurrences in text: {n_img_mentions}",
        f"    has top-level image path: {bool(img)}",
    ]
    if image_folder and img:
        lines.append(f"    image_folder + image: {os.path.join(str(image_folder), str(img))}")
    t = str(text)
    if len(t) > 800:
        t = t[:800] + " ...[truncated]"
    lines.append(f"    text: {t!r}")
    return "\n".join(lines)


def _log_infer_failure(
    exc: BaseException,
    batch_samples: List[Dict[str, Any]],
    batch_start: int,
    image_folder: str,
) -> None:
    print("\n[infer] Inference raised an exception; failing batch context:", flush=True)
    print(f"  {type(exc).__name__}: {exc}", flush=True)
    print(f"  batch sample indices: {batch_start} .. {batch_start + len(batch_samples) - 1}", flush=True)
    traceback.print_exc()
    print("[infer] Samples in this batch:", flush=True)
    for j, sample in enumerate(batch_samples):
        print(_describe_infer_sample_for_error(sample, batch_start + j, image_folder), flush=True)


def _resolved_cl_method(args: Any) -> Optional[str]:
    """CLI ``--method`` (preferred) or legacy ``--clmethod``; must not collide with subparser names."""
    for key in ("method", "clmethod"):
        v = getattr(args, key, None)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    return None


def _log_disco_expected_lora(args: Any) -> None:
    cl_method = _resolved_cl_method(args)
    eval_task_id = getattr(args, "eval_task_id", None)
    if str(cl_method or "").strip().lower() != "disco" or eval_task_id is None:
        return
    from method.custom.disco.routing_log import format_expected_eval_lora_log_line

    qf = getattr(args, "question_file", None)
    dataset_name = None
    if qf:
        dataset_name = os.path.basename(os.path.dirname(os.path.expanduser(str(qf))))
    print(
        format_expected_eval_lora_log_line(
            dataset_name=dataset_name,
            eval_task_id=int(eval_task_id),
        ),
        flush=True,
    )


@dataclass
class InferenceContext:
    args: Any
    tokenizer: Any
    model: Any
    image_processor: Any
    model_name: str


class BaseInferenceAdapter(ABC):
    @abstractmethod
    def on_model_ready(self, context: InferenceContext) -> None:
        pass

    @abstractmethod
    def infer_one(self, sample: Dict[str, Any], context: InferenceContext) -> Dict[str, str]:
        pass


class InferenceEngine:
    def __init__(self, adapter: BaseInferenceAdapter) -> None:
        self.adapter = adapter

    def _load_model_components(self, args: Any) -> Tuple[Any, Any, Any, str]:
        from core.load_model import load_model_for_inference

        cl_method = _resolved_cl_method(args)
        _m = str(cl_method or "").strip().lower()
        if _m == "zeroshot":
            mb = getattr(args, "model_base", None)
            if not mb:
                raise ValueError(
                    "method=zeroshot requires --model-base (LLaVA weights); no CL adapter is loaded (--model-path ignored)."
                )
            mp = os.path.expanduser(str(mb).strip())
            if str(getattr(args, "model_path", "") or "").strip():
                print(
                    "[infer] method=zeroshot: ignoring --model-path; loading base weights from --model-base only.",
                    flush=True,
                )
            model_name = getattr(args, "model_name", None) or get_model_name_from_path(mp)
        else:
            model_path = os.path.expanduser(args.model_path)
            mp = model_path
            model_name = getattr(args, "model_name", None) or get_model_name_from_path(model_path)
        tokenizer, model, image_processor, _ = load_model_for_inference(
            mp,
            args.model_base,
            model_name,
            load_8bit=getattr(args, "load_8bit", None),
            load_4bit=getattr(args, "load_4bit", None),
            method=cl_method,
            text_tower=getattr(args, "text_tower", None),
            vision_tower=getattr(args, "vision_tower", None),
            routing_vision_tower=getattr(args, "routing_vision_tower", None),
            backbone=getattr(args, "backbone", None),
            benchmark=getattr(args, "benchmark", None),
            task_num=getattr(args, "cl_task_num", None),
            eval_task_id=getattr(args, "eval_task_id", None),
            top1_expert_routing=getattr(args, "top1_expert_routing", None),
            oracle_expert_routing=getattr(args, "oracle_expert_routing", None),
            optimal_oracle_weights_path=getattr(args, "optimal_oracle_weights_path", None),
        )
        return tokenizer, model, image_processor, model_name

    def _load_model(self, args: Any) -> Tuple[Any, Any, Any, str]:
        return self._load_model_components(args)

    def _build_dataset(self, args: Any) -> InferenceDataset:
        return InferenceDataset(
            question_file=args.question_file,
            num_chunks=args.num_chunks,
            chunk_idx=args.chunk_idx,
            image_folder=getattr(args, "image_folder", None),
        )

    @staticmethod
    def _get_batch_routing_metadata(model: Any, batch_size: int) -> list[dict[str, Any]]:
        integration = getattr(model, "_integration", None)
        if integration is None or not hasattr(integration, "get_batch_routing_metadata"):
            return [{} for _ in range(max(int(batch_size), 1))]
        return integration.get_batch_routing_metadata(batch_size)

    @staticmethod
    def _routing_match_log_prefix(integration: Any, stats: dict[str, Any] | None = None) -> str:
        method = ""
        if isinstance(stats, dict):
            method = str(stats.get("method") or "").strip().lower()
        if method.startswith("purelora"):
            return "[PureLoRA-match]"
        if method.startswith("same"):
            return "[SAME-LoRA-match]"
        if method.startswith("hide"):
            return "[HiDe-LoRA-match]"
        if method.startswith("disco"):
            return "[DisCo-LoRA-match]"
        for attr in ("_same_method_label", "_disco_method_label"):
            label_fn = getattr(integration, attr, None)
            if callable(label_fn):
                label = str(label_fn()).strip().lower()
                if label.startswith("same"):
                    return "[SAME-LoRA-match]"
                if label.startswith("disco"):
                    return "[DisCo-LoRA-match]"
        return "[LoRA-match]"

    @staticmethod
    def _write_routing_match_stats(model: Any, answers_file: str) -> None:
        integration = getattr(model, "_integration", None)
        if integration is None or not hasattr(integration, "get_routing_match_stats"):
            return
        stats = integration.get_routing_match_stats()
        total = int(stats.get("total") or 0)
        if total <= 0:
            return
        stats_path = f"{answers_file}.routing_match.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        acc = stats.get("accuracy")
        acc_pct = f"{acc:.2%}" if acc is not None else "n/a"
        print(
            f"{InferenceEngine._routing_match_log_prefix(integration, stats)} eval_task={stats.get('eval_task_id')} "
            f"correct={stats.get('correct')}/{total} ({acc_pct})",
            flush=True,
        )

    def create_context(self, args: Any) -> InferenceContext:
        """Load model once; reuse via ``run_with_context`` / ``prepare_next_task``."""
        tokenizer, model, image_processor, model_name = self._load_model_components(args)
        context = InferenceContext(
            args=args,
            tokenizer=tokenizer,
            model=model,
            image_processor=image_processor,
            model_name=model_name,
        )
        self.adapter.on_model_ready(context)
        return context

    @staticmethod
    def prepare_next_task(context: InferenceContext, args: Any, adapter: BaseInferenceAdapter) -> None:
        """Update eval task / dataset without reloading weights."""
        old_folder = getattr(context.args, "image_folder", None)
        context.args = args
        eval_task_id = getattr(args, "eval_task_id", None)
        model = context.model
        if eval_task_id is not None and hasattr(model, "current_task_id"):
            model.current_task_id = int(eval_task_id)
        integration = getattr(model, "_integration", None)
        if eval_task_id is not None and integration is not None:
            if hasattr(integration, "config"):
                try:
                    setattr(integration.config, "cur_task", int(eval_task_id))
                except Exception:
                    pass
            sync_same = getattr(integration, "sync_same_cur_task", None)
            if callable(sync_same):
                sync_same(model)
            prepare_for_new_task = getattr(integration, "prepare_for_new_task", None)
            if callable(prepare_for_new_task):
                prepare_for_new_task(model, int(eval_task_id))
        if integration is not None and hasattr(integration, "reset_routing_match_stats"):
            integration.reset_routing_match_stats(
                eval_task_id=int(eval_task_id) if eval_task_id is not None else None
            )
        new_folder = getattr(args, "image_folder", None)
        if hasattr(adapter, "image_finder") and old_folder != new_folder:
            adapter.image_finder = None
        adapter.on_model_ready(context)

    def run_with_context(self, context: InferenceContext, args: Any) -> None:
        """Run inference loop using a pre-loaded ``InferenceContext``."""
        _log_disco_expected_lora(args)
        self._run_inference_loop(context, args)

    def run(self, args: Any) -> None:
        context = self.create_context(args)
        _log_disco_expected_lora(args)
        self._run_inference_loop(context, args)

    def _run_inference_loop(self, context: InferenceContext, args: Any) -> None:
        model = context.model
        dataset = self._build_dataset(args)
        samples = dataset.samples
        answers_file = os.path.expanduser(args.answers_file)
        os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)

        batch_size = getattr(args, "batch_size", 1)
        started_at = time.monotonic()
        print(
            f"[{_progress_ts()}] Evaluating {len(samples)} questions "
            f"(batch size {batch_size}), saving to {answers_file}",
            flush=True,
        )

        image_folder = str(getattr(args, "image_folder", "") or "")
        disable_tqdm = bool(
            getattr(args, "disable_tqdm", False)
            or os.environ.get("PRISM_ACCEL_WORKER")
        )

        with open(answers_file, "w", encoding="utf-8") as file:
            batch_iter = range(0, len(samples), batch_size)
            if disable_tqdm:
                batch_iter = batch_iter  # plain iterator
            else:
                batch_iter = tqdm(batch_iter)
            for i in batch_iter:
                batch_samples = samples[i:i + batch_size]
                if disable_tqdm and i > 0 and (i // batch_size) % 50 == 0:
                    done = min(i + batch_size, len(samples))
                    elapsed = time.monotonic() - started_at
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (len(samples) - done) / rate if rate > 0 else None
                    print(
                        f"[{_progress_ts()}] [infer] progress {done}/{len(samples)} "
                        f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)} "
                        f"-> {answers_file}",
                        flush=True,
                    )
                try:
                    if hasattr(self.adapter, "infer_batch"):
                        outputs = self.adapter.infer_batch(batch_samples, context)
                    else:
                        outputs = [
                            self.adapter.infer_one(sample, context) for sample in batch_samples
                        ]
                except Exception as exc:
                    _log_infer_failure(exc, batch_samples, i, image_folder)
                    if len(batch_samples) > 1 and hasattr(self.adapter, "infer_one"):
                        print(
                            "[infer] Re-running each sample alone to locate the failing row...",
                            flush=True,
                        )
                        for j, sample in enumerate(batch_samples):
                            try:
                                self.adapter.infer_one(sample, context)
                            except Exception:
                                k = i + j
                                print(
                                    f"[infer] Single-sample rerun failed at dataset index {k}:",
                                    flush=True,
                                )
                                print(
                                    _describe_infer_sample_for_error(sample, k, image_folder),
                                    flush=True,
                                )
                                raise
                    raise exc

                for sample, output, routing_meta in zip(
                    batch_samples,
                    outputs,
                    self._get_batch_routing_metadata(model, len(batch_samples)),
                ):
                    metadata: dict[str, Any] = {}
                    if routing_meta:
                        metadata["disco_lora"] = routing_meta
                    result = {
                        "question_id": sample["question_id"],
                        "prompt": output["prompt"],
                        "text": output["text"],
                        "answer_id": shortuuid.uuid(),
                        "model_id": context.model_name,
                        "metadata": metadata,
                    }
                    file.write(json.dumps(result, ensure_ascii=False) + "\n")
                if getattr(args, "flush_each_line", False):
                    file.flush()

        self._write_routing_match_stats(model, answers_file)


def read_image(image_path: str) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def default_generate(model: Any, input_ids: torch.Tensor, images: Optional[torch.Tensor], args: Any, attention_mask: Optional[torch.Tensor] = None, **kwargs: Any) -> torch.Tensor:
    generate_kwargs = {
        "do_sample": getattr(args, "temperature", 0.0) > 0,
        "temperature": getattr(args, "temperature", 0.0),
        "top_p": getattr(args, "top_p", None),
        "num_beams": getattr(args, "num_beams", 1),
        "max_new_tokens": getattr(args, "max_new_tokens", 128),
        "use_cache": True,
    }
    if attention_mask is not None:
        generate_kwargs["attention_mask"] = attention_mask
    generate_kwargs.update(kwargs)

    with torch.inference_mode():
        return model.generate(
            input_ids=input_ids,
            images=images,
            **generate_kwargs,
        )


def decode_new_tokens(tokenizer: Any, output_ids: torch.Tensor, input_ids: torch.Tensor) -> str:
    input_len = input_ids.shape[1]
    return tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True).strip()
