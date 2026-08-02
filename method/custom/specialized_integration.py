from __future__ import annotations

import copy
import json
import math
import os
import random
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.backbone.registry import get_routing_feature_dim
from method.base.routing_utils import extract_routing_image_features
from method.base.context import CLContext
from method.base.integration import CLIntegration
from method.custom.disco.router_classifiers import (
    HCSOINNRoutingClassifier,
    RanPACRoutingClassifier,
)
from method.custom.purelora.routers.ddas import DDASRoutingClassifier

_PRIOR_VEC_KEY = "_prior_expert_vec"
_LEGACY_PRIOR_KEY = "_last_routing"

# Substrings matched when restoring carry-over buffers from checkpoint state.
_ROUTER_CARRY_BUFFER_MARKERS: Tuple[str, ...] = (
    "cov_U_prev",
    "cov_S_prev",
    "importance",
    "cov_prev_valid",
)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def merge_tensor_bundles(
    first: Dict[str, torch.Tensor],
    second: Dict[str, torch.Tensor],
    *,
    on_duplicate_key: Literal["raise", "prefer_first", "prefer_second"] = "raise",
) -> Dict[str, torch.Tensor]:
    dup = set(first) & set(second)
    if dup and on_duplicate_key == "raise":
        sample = sorted(dup)[:32]
        raise ValueError(
            f"merge_tensor_bundles: duplicate keys ({len(dup)} total), e.g. {sample!r}"
        )
    if on_duplicate_key == "prefer_first":
        out = dict(second)
        out.update(first)
        return out
    out = dict(first)
    out.update(second)
    return out


def read_merge_write_safetensors(
    safetensors_path: str,
    extra: Dict[str, torch.Tensor],
    *,
    on_duplicate_key: Literal["raise", "prefer_first", "prefer_second"] = "prefer_second",
) -> bool:
    if not extra:
        return False

    from safetensors.torch import load_file, save_file

    if not os.path.isfile(safetensors_path):
        # PEFT may only have adapter_model.bin on some runs; still persist SAME extras.
        save_file(extra, safetensors_path)
        return True

    base: Dict[str, torch.Tensor] = load_file(safetensors_path)
    merged = merge_tensor_bundles(base, extra, on_duplicate_key=on_duplicate_key)
    save_file(merged, safetensors_path)
    return True

class PromptIntegration(CLIntegration):

    def __init__(self, config: Any):
        super().__init__(config)
        self.num_prompt_tokens: int = int(getattr(config, "num_prompt_tokens", 8))
        self.virtual_tokens: Optional[int] = getattr(config, "virtual_tokens", None)
        if self.virtual_tokens is not None:
            self.virtual_tokens = int(self.virtual_tokens)

    def initialize_model(self, model: nn.Module) -> None:
        return

    def on_input_prep(
        self,
        model: nn.Module,
        args: tuple,
        kwargs: dict,
        context: CLContext,
    ) -> None:
        return

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        return

    def get_inference_config(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "num_prompt_tokens": self.num_prompt_tokens,
        }
        if self.virtual_tokens is not None:
            out["virtual_tokens"] = self.virtual_tokens
        return out


class ReplayIntegration(CLIntegration):
    """Per-task experience replay buffer for mixing past samples into training."""

    _STATE_FILE = "replay_buffer_state.pt"

    def __init__(self, config: Any):
        super().__init__(config)
        self.task_num: int = int(getattr(config, "task_num", 8))
        self.cur_task: int = int(getattr(config, "cur_task", 0))
        self.buffer_size: int = int(getattr(config, "replay_buffer_size", 256))
        self.store_prob: float = float(getattr(config, "replay_store_prob", 0.05))
        n_slot = max(0, self.task_num - 1)
        self._slots: List[List[Dict[str, Any]]] = [[] for _ in range(n_slot)]

    def _per_slot_cap(self) -> int:
        if not self._slots:
            return 0
        return max(1, self.buffer_size // len(self._slots))

    def flatten_past_examples(self, cur_task: Optional[int] = None) -> List[Dict[str, Any]]:
        k = int(cur_task if cur_task is not None else self.cur_task)
        if k <= 0:
            return []
        out: List[Dict[str, Any]] = []
        for i in range(min(k, len(self._slots))):
            for row in self._slots[i]:
                out.append(copy.deepcopy(row))
        return out

    def initialize_model(self, model: nn.Module) -> None:
        return

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        return

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        self.cur_task = int(task_id) + 1

    def should_store_training_example(
        self,
        model: nn.Module,
        context: CLContext,
        raw_example: Dict[str, Any],
        batch: Dict[str, Any],
        *,
        example_index: int,
        loss: Optional[torch.Tensor] = None,
    ) -> bool:
        if context.task_id is None or not isinstance(raw_example, dict):
            return False
        tid = int(context.task_id)
        if tid < 0 or tid >= len(self._slots):
            return False
        if len(self._slots[tid]) >= self._per_slot_cap():
            return False
        return random.random() < self.store_prob

    def on_training_batch_end(
        self,
        model: nn.Module,
        context: CLContext,
        batch: Dict[str, Any],
        *,
        loss: Optional[torch.Tensor] = None,
        trainer: Any = None,
    ) -> None:
        raw_rows = batch.get("cl_raw_example")
        if not raw_rows or context.task_id is None:
            return
        tid = int(context.task_id)
        if tid < 0 or tid >= len(self._slots):
            return
        cap = self._per_slot_cap()
        slot = self._slots[tid]
        rows = raw_rows if isinstance(raw_rows, list) else [raw_rows]
        for row in rows:
            if not isinstance(row, dict) or len(slot) >= cap:
                continue
            if random.random() < self.store_prob:
                slot.append(copy.deepcopy(row))

    def get_inference_config(self) -> Dict[str, Any]:
        return {
            "task_num": self.task_num,
            "buffer_size": self.buffer_size,
            "stored_examples": sum(len(s) for s in self._slots),
        }

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)
        payload = {
            "version": 1,
            "task_num": self.task_num,
            "cur_task": self.cur_task,
            "buffer_size": self.buffer_size,
            "slots": [[copy.deepcopy(x) for x in slot] for slot in self._slots],
        }
        torch.save(payload, os.path.join(output_dir, self._STATE_FILE))
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        path = os.path.join(load_dir, self._STATE_FILE)
        if not os.path.isfile(path):
            return False
        blob = torch.load(path, map_location="cpu")
        if not isinstance(blob, dict):
            return False
        slots = blob.get("slots")
        if not isinstance(slots, list):
            return False
        cap = self._per_slot_cap()
        for i in range(min(len(self._slots), len(slots))):
            row = slots[i]
            if isinstance(row, list):
                self._slots[i] = [
                    copy.deepcopy(x) for x in row[:cap] if isinstance(x, dict)
                ]
        self.cur_task = int(blob.get("cur_task", self.cur_task))
        return True


class AnchorRegularizationIntegration(CLIntegration):
    """L2 anchor penalty toward parameter snapshots from completed tasks."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.reg_lambda: float = float(getattr(config, "anchor_reg_lambda", 1.0))
        self._anchors: Dict[int, Dict[str, torch.Tensor]] = {}

    def _iter_trainable_named_params(self, model: nn.Module) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, p in model.named_parameters():
            if p.requires_grad:
                yield name, p

    def _snapshot_task(self, model: nn.Module, task_id: int) -> None:
        snap: Dict[str, torch.Tensor] = {}
        for name, p in self._iter_trainable_named_params(model):
            snap[name] = p.detach().clone()
        self._anchors[int(task_id)] = snap

    def initialize_model(self, model: nn.Module) -> None:
        return

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        return

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        if not model.training:
            return outputs
        base_loss = getattr(outputs, "loss", None)
        if base_loss is None:
            return outputs
        cur_task = int(context.task_id if context.task_id is not None else 0)
        if cur_task < 1:
            return outputs

        terms: List[torch.Tensor] = []
        for tid in range(cur_task):
            anchor = self._anchors.get(tid)
            if not anchor:
                continue
            for name, p in self._iter_trainable_named_params(model):
                ref = anchor.get(name)
                if ref is not None:
                    terms.append(F.mse_loss(p, ref.to(device=p.device, dtype=p.dtype)))

        if terms:
            reg = self.reg_lambda * (sum(terms) / len(terms))
            context.add_auxiliary_loss("anchor_reg", reg)
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        self._snapshot_task(model, int(task_id))

    def get_inference_config(self) -> Dict[str, Any]:
        return {"anchor_reg_lambda": self.reg_lambda, "num_snapshots": len(self._anchors)}

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {"anchors": self._anchors, "reg_lambda": self.reg_lambda},
            os.path.join(output_dir, "anchor_reg_state.pt"),
        )
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        path = os.path.join(load_dir, "anchor_reg_state.pt")
        if not os.path.isfile(path):
            return False
        blob = torch.load(path, map_location="cpu")
        if not isinstance(blob, dict):
            return False
        anchors = blob.get("anchors")
        if isinstance(anchors, dict):
            self._anchors = {int(k): v for k, v in anchors.items()}
        return bool(self._anchors)


class TaskBroadcastIntegration(CLIntegration):
    """Broadcast ``context.task_id`` onto submodules that expose a configurable attribute."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.broadcast_attr: str = str(getattr(config, "task_broadcast_attr", "cur_task"))
        self.fallback_task: int = int(getattr(config, "cur_task", 0))

    def _resolve_task_id(self, context: CLContext) -> int:
        if context.task_id is not None:
            return int(context.task_id)
        return int(getattr(self.config, "cur_task", self.fallback_task))

    def _broadcast(self, model: nn.Module, task_id: int) -> None:
        for module in model.modules():
            if hasattr(module, self.broadcast_attr):
                setattr(module, self.broadcast_attr, int(task_id))

    def initialize_model(self, model: nn.Module) -> None:
        self._broadcast(model, self._resolve_task_id(CLContext(task_id=self.fallback_task)))

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        self._broadcast(model, self._resolve_task_id(context))

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        self._broadcast(model, self._resolve_task_id(context))

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        self.fallback_task = int(task_id) + 1

    def get_inference_config(self) -> Dict[str, Any]:
        return {
            "task_broadcast_attr": self.broadcast_attr,
            "cur_task": self.fallback_task,
        }


class AdapterGateIntegration(CLIntegration):
    """Hard one-hot expert gating: activate only the current task's adapter during training."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.task_num: int = int(getattr(config, "task_num", getattr(config, "expert_num", 8)))
        self.peft_expert_layer_name: str = str(
            getattr(config, "peft_expert_layer_name", "SAMELinear")
        )
        self.inference_mode: str = str(getattr(config, "adapter_gate_inference", "uniform"))

    def _matches_expert_layer(self, module: Any) -> bool:
        name = module.__class__.__name__
        target = self.peft_expert_layer_name
        return name == target or name.startswith(f"{target}")

    def _write_gate(self, model: nn.Module, task_id: int, *, uniform: bool = False) -> None:
        for module in model.modules():
            if not self._matches_expert_layer(module):
                continue
            n = int(getattr(module, "expert_num", self.task_num))
            vec = torch.full((n,), 1.0 / max(n, 1), dtype=torch.float32)
            if not uniform and 0 <= task_id < n:
                vec = torch.zeros(n, dtype=torch.float32)
                vec[task_id] = 1.0
            dev = next(module.parameters()).device
            module.router = vec.to(device=dev)

    def initialize_model(self, model: nn.Module) -> None:
        tid = int(getattr(self.config, "cur_task", 0))
        self._write_gate(model, tid, uniform=(self.inference_mode == "uniform"))

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        if model.training:
            tid = int(context.task_id if context.task_id is not None else getattr(self.config, "cur_task", 0))
            self._write_gate(model, tid)
        elif self.inference_mode == "uniform":
            self._write_gate(model, 0, uniform=True)

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        return

    def get_inference_config(self) -> Dict[str, Any]:
        return {
            "task_num": self.task_num,
            "adapter_gate_inference": self.inference_mode,
        }


class OrthogonalPenaltyIntegration(CLIntegration):
    """Penalize alignment between current LoRA weights and past-task LoRA snapshots."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.orth_lambda: float = float(getattr(config, "orth_lambda", 0.1))
        self._past_vectors: Dict[int, Dict[str, torch.Tensor]] = {}

    def _iter_lora_params(self, model: nn.Module) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, p in model.named_parameters():
            if p.requires_grad and "lora" in name.lower():
                yield name, p

    def initialize_model(self, model: nn.Module) -> None:
        return

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        return

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        if not model.training:
            return outputs
        if getattr(outputs, "loss", None) is None:
            return outputs
        cur_task = int(context.task_id if context.task_id is not None else 0)
        if cur_task < 1:
            return outputs

        terms: List[torch.Tensor] = []
        for tid in range(cur_task):
            past = self._past_vectors.get(tid)
            if not past:
                continue
            for name, p in self._iter_lora_params(model):
                ref = past.get(name)
                if ref is None:
                    continue
                u = F.normalize(p.flatten(), dim=0, eps=1e-8)
                v = F.normalize(ref.to(device=p.device, dtype=p.dtype).flatten(), dim=0, eps=1e-8)
                terms.append((u * v).sum().pow(2))

        if terms:
            penalty = self.orth_lambda * (sum(terms) / len(terms))
            context.add_auxiliary_loss("orth_penalty", penalty)
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        vecs: Dict[str, torch.Tensor] = {}
        for name, p in self._iter_lora_params(model):
            vecs[name] = p.detach().flatten().cpu().clone()
        self._past_vectors[int(task_id)] = vecs

    def get_inference_config(self) -> Dict[str, Any]:
        return {"orth_lambda": self.orth_lambda, "num_task_snapshots": len(self._past_vectors)}

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {"past_vectors": self._past_vectors, "orth_lambda": self.orth_lambda},
            os.path.join(output_dir, "orth_penalty_state.pt"),
        )
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        path = os.path.join(load_dir, "orth_penalty_state.pt")
        if not os.path.isfile(path):
            return False
        blob = torch.load(path, map_location="cpu")
        if not isinstance(blob, dict):
            return False
        past = blob.get("past_vectors")
        if isinstance(past, dict):
            self._past_vectors = {int(k): v for k, v in past.items()}
        return bool(self._past_vectors)


class DistillationIntegration(CLIntegration):
    """Track per-task logit EMA and add a lightweight distillation penalty."""

    def __init__(self, config: Any):
        super().__init__(config)
        self.distill_lambda: float = float(getattr(config, "distill_lambda", 0.5))
        self.ema_momentum: float = float(getattr(config, "distill_ema_momentum", 0.9))
        self._teacher_stats: Dict[int, torch.Tensor] = {}

    def initialize_model(self, model: nn.Module) -> None:
        return

    def on_input_prep(
        self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        return

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        return

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        logits = getattr(outputs, "logits", None)
        if logits is None or not model.training:
            return outputs

        cur_task = int(context.task_id if context.task_id is not None else 0)
        pooled = logits.detach().float().mean(dim=tuple(range(logits.dim() - 1)))
        prev = self._teacher_stats.get(cur_task)
        if prev is None:
            self._teacher_stats[cur_task] = pooled.cpu().clone()
        else:
            m = self.ema_momentum
            self._teacher_stats[cur_task] = (
                m * prev + (1.0 - m) * pooled.cpu()
            ).clone()

        if cur_task < 1 or getattr(outputs, "loss", None) is None:
            return outputs

        terms: List[torch.Tensor] = []
        for tid in range(cur_task):
            teacher = self._teacher_stats.get(tid)
            if teacher is None:
                continue
            t = teacher.to(device=pooled.device, dtype=pooled.dtype)
            if t.shape != pooled.shape:
                continue
            terms.append(F.mse_loss(pooled, t))

        if terms:
            context.add_auxiliary_loss(
                "logit_distill", self.distill_lambda * (sum(terms) / len(terms))
            )
        return outputs

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        return

    def get_inference_config(self) -> Dict[str, Any]:
        return {
            "distill_lambda": self.distill_lambda,
            "distill_ema_momentum": self.ema_momentum,
            "teacher_tasks": sorted(self._teacher_stats.keys()),
        }

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {
                "teacher_stats": self._teacher_stats,
                "distill_lambda": self.distill_lambda,
                "ema_momentum": self.ema_momentum,
            },
            os.path.join(output_dir, "distill_state.pt"),
        )
        return True

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        path = os.path.join(load_dir, "distill_state.pt")
        if not os.path.isfile(path):
            return False
        blob = torch.load(path, map_location="cpu")
        if not isinstance(blob, dict):
            return False
        stats = blob.get("teacher_stats")
        if isinstance(stats, dict):
            self._teacher_stats = {int(k): v for k, v in stats.items()}
        return bool(self._teacher_stats)


class RouterIntegration(CLIntegration):
    _PRISM_SAME_PREFIX = "prism.same."
    _LEGACY_SAME_PREFIXES = ("mcitbox.same.",)

    def __init__(self, config: Any):
        super().__init__(config)
        self.task_num: int = int(getattr(config, "task_num", getattr(config, "expert_num", 8)))
        self.feature_dim: int = int(get_routing_feature_dim(getattr(config, "backbone", None)))
        self.cur_task: int = int(getattr(config, "cur_task", 0))

        self.image_anchors: Optional[torch.nn.ParameterList] = None
        self.text_anchors: Optional[torch.nn.ParameterList] = None
        self.image_boundary: Optional[torch.nn.ParameterList] = None
        self.text_boundary: Optional[torch.nn.ParameterList] = None

        self._model_ref: Any = None
        self._prior_expert_vec: Optional[torch.Tensor] = None
        self.mixture_logit_scale: float = float(getattr(config, "mixture_logit_scale", getattr(config, "routing_softmax_scale", 28.0)))
        self.top1_expert_routing: bool = _as_bool(getattr(config, "top1_expert_routing", False))
        self.oracle_expert_routing: bool = _as_bool(getattr(config, "oracle_expert_routing", False))
        self.same_router: str = str(getattr(config, "same_router", "prototype") or "prototype").strip().lower()
        if self.same_router in {"base", "ncm", "cosine"}:
            self.same_router = "prototype"
        self.same_router_temperature: float = float(getattr(config, "same_router_temperature", 0.03))
        self.same_router_image_weight: float = float(getattr(config, "same_router_image_weight", 0.2))
        self.same_router_text_weight: float = float(getattr(config, "same_router_text_weight", 0.8))
        # Infer probe override (accel workers inherit process env), mirroring PureLoRA.
        img_env = os.environ.get("SAME_IMAGE_WEIGHT")
        txt_env = os.environ.get("SAME_TEXT_WEIGHT")
        if img_env is not None:
            self.same_router_image_weight = float(img_env)
        if txt_env is not None:
            self.same_router_text_weight = float(txt_env)
        if self.same_router_image_weight < 0 or self.same_router_text_weight < 0:
            raise ValueError("SAME modality weights must be nonnegative")
        if self.same_router_image_weight + self.same_router_text_weight <= 0:
            raise ValueError("At least one SAME modality weight must be positive")
        print(
            "[SAME] routing fusion image:text = "
            f"{self.same_router_image_weight:g}:{self.same_router_text_weight:g}",
            flush=True,
        )
        default_router_fusion = (
            "logit" if self.same_router in {"ranpac", "hcsoinn"} else "prob"
        )
        self.same_router_fusion: str = str(
            getattr(config, "same_router_fusion", default_router_fusion) or default_router_fusion
        ).strip().lower()
        if self.same_router_fusion in {"probability", "weights", "weight"}:
            self.same_router_fusion = "prob"
        if self.same_router_fusion in {"logits", "score", "scores"}:
            self.same_router_fusion = "logit"
        if self.same_router_fusion not in {"prob", "logit"}:
            self.same_router_fusion = default_router_fusion
        self.same_router_normalize_mixture: bool = _as_bool(
            getattr(config, "same_router_normalize_mixture", True)
        )
        self.optimal_oracle_weights_path: str = str(
            getattr(config, "optimal_oracle_weights_path", "") or ""
        )
        self._optimal_oracle_weights: Dict[int, torch.Tensor] = self._load_optimal_oracle_weights(
            self.optimal_oracle_weights_path
        )
        self.same_hc_prototypes: bool = _as_bool(getattr(config, "same_hc_prototypes", False))
        self.same_hc_num_prototypes: int = max(1, int(getattr(config, "same_hc_num_prototypes", 100)))
        self.same_hc_max_samples: int = max(
            self.same_hc_num_prototypes,
            int(getattr(config, "same_hc_max_samples", 10000)),
        )
        self.same_hc_agglomerative_limit: int = max(
            self.same_hc_num_prototypes,
            int(getattr(config, "same_hc_agglomerative_limit", 4000)),
        )
        self.same_hc_microclusters: int = max(
            self.same_hc_num_prototypes,
            int(getattr(config, "same_hc_microclusters", self.same_hc_num_prototypes * 10)),
        )
        self._hc_image_features: Dict[int, List[torch.Tensor]] = {}
        self._hc_text_features: Dict[int, List[torch.Tensor]] = {}
        self._hc_image_anchors: Dict[int, torch.Tensor] = {}
        self._hc_text_anchors: Dict[int, torch.Tensor] = {}
        self._hc_seen_samples: Dict[int, int] = {}
        self._hc_finalized_tasks: set[int] = set()
        self._image_router = self._build_feature_router(modality="image")
        self._text_router = self._build_feature_router(modality="text")
        self._stage1_router = self._build_stage1_module_router()
        self._last_classifier_routing: Optional[dict[str, Any]] = None
        self.peft_expert_layer_name: str = str(
            getattr(
                config,
                "peft_expert_layer_name",
                getattr(config, "peft_routing_module_name", "SAMELinear"),
            )
        )
        self._routing_match_correct: int = 0
        self._routing_match_total: int = 0
        self._routing_mask_sum: list[float] = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id: Optional[int] = None
        self._last_routing_metadata: Optional[dict[str, Any]] = None

    def _feature_router_enabled(self) -> bool:
        return self.same_router in {"ranpac", "hcsoinn"}

    def _stage1_module_enabled(self) -> bool:
        return self.same_router == "ddas"

    def _same_method_label(self) -> str:
        if self.same_router == "ranpac":
            return "same_ranpac"
        if self.same_router == "hcsoinn":
            return "same_hcsoinn"
        if self.same_router == "ddas":
            return "same_ddas"
        return "same_hc" if self.same_hc_prototypes else "same"

    def _build_feature_router(self, *, modality: str):
        if not self._feature_router_enabled():
            return None
        if self.same_router == "ranpac":
            seed = int(getattr(self.config, "ranpac_seed", 20260710))
            if modality == "image":
                seed += 17
            return RanPACRoutingClassifier(
                task_num=self.task_num,
                feature_dim=self.feature_dim,
                projection_dim=int(getattr(self.config, "ranpac_projection_dim", 1024)),
                ridge_lambda=float(getattr(self.config, "ranpac_ridge_lambda", 1.0)),
                seed=seed,
                normalize_features=_as_bool(getattr(self.config, "ranpac_normalize_features", True)),
                projection_scale=str(getattr(self.config, "ranpac_projection_scale", "sqrt_dim")),
                use_relu=_as_bool(getattr(self.config, "ranpac_use_relu", True)),
            )
        if self.same_router == "hcsoinn":
            seed = int(getattr(self.config, "hcsoinn_seed", 20260713))
            if modality == "image":
                seed += 17
            return HCSOINNRoutingClassifier(
                task_num=self.task_num,
                feature_dim=self.feature_dim,
                max_prototypes_per_class=int(
                    getattr(self.config, "hcsoinn_max_proto_per_class", 300)
                ),
                alpha=float(getattr(self.config, "hcsoinn_alpha", 0.5)),
                max_samples_per_task=int(getattr(self.config, "hcsoinn_max_samples", 10000)),
                agglomerative_limit=int(
                    getattr(self.config, "hcsoinn_agglomerative_limit", 4000)
                ),
                microclusters=int(getattr(self.config, "hcsoinn_microclusters", 3000)),
                linkage_method=str(getattr(self.config, "hcsoinn_linkage", "average")),
                distance_metric=str(getattr(self.config, "hcsoinn_distance", "cosine")),
                use_soinn_refinement=_as_bool(
                    getattr(self.config, "hcsoinn_use_soinn_refinement", True)
                ),
                soinn_ad=int(getattr(self.config, "hcsoinn_soinn_ad", 20)),
                soinn_lam=int(getattr(self.config, "hcsoinn_soinn_lam", 20)),
                soinn_threshold_scale=float(
                    getattr(self.config, "hcsoinn_soinn_threshold_scale", 0.5)
                ),
                soinn_max_iter=int(getattr(self.config, "hcsoinn_soinn_max_iter", 1)),
                soinn_max_degree_for_removal=int(
                    getattr(self.config, "hcsoinn_soinn_max_degree_for_removal", 1)
                ),
                normalize_features=_as_bool(
                    getattr(self.config, "hcsoinn_normalize_features", False)
                ),
                seed=seed,
            )
        return None

    def _build_stage1_module_router(self) -> Optional[object]:
        if not self._stage1_module_enabled():
            return None
        use_text = _as_bool(getattr(self.config, "ddas_use_text", True))
        return DDASRoutingClassifier(
            task_num=self.task_num,
            feature_dim=self.feature_dim * 2 if use_text else self.feature_dim,
            code_dim=int(getattr(self.config, "ddas_code_dim", 128)),
            normalize_features=_as_bool(getattr(self.config, "ddas_normalize_features", True)),
            use_text=use_text,
            score_scale=float(getattr(self.config, "ddas_score_scale", 1e5)),
            recon_margin=float(getattr(self.config, "ddas_recon_margin", 0.0)),
        )

    def _concat_modal_features(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if image_feat is None and text_feat is None:
            return None
        if image_feat is None:
            assert text_feat is not None
            zeros = torch.zeros_like(text_feat)
            return torch.cat([zeros, text_feat], dim=-1)
        if text_feat is None:
            zeros = torch.zeros_like(image_feat)
            return torch.cat([image_feat, zeros], dim=-1)
        if image_feat.device != text_feat.device:
            text_feat = text_feat.to(device=image_feat.device, dtype=image_feat.dtype)
        n = min(int(image_feat.shape[0]), int(text_feat.shape[0]))
        return torch.cat([image_feat[:n], text_feat[:n]], dim=-1)

    def _compute_stage1_module_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        router = self._stage1_router
        if router is None:
            mix = torch.zeros(self.task_num, dtype=torch.float32, device=device)
            mix[0] = 1.0
            return mix
        use_text = _as_bool(getattr(self.config, "ddas_use_text", True))
        if use_text:
            concat = self._concat_modal_features(image_feat, text_feat)
            logits = router.logits(concat)
        else:
            logits = router.logits(image_feat)
        mix = self._router_logits_to_weights(logits, device)
        if float(mix.sum().item()) <= 0.0:
            mix = torch.zeros(self.task_num, dtype=torch.float32, device=device)
            mix[0] = 1.0
        elif self.same_router_normalize_mixture:
            mix = mix / mix.sum().clamp_min(1e-8)
        mix = self._apply_top1_expert_routing(mix)
        self._last_classifier_routing = {
            "same_router": self.same_router,
            "same_router_temperature": float(self.same_router_temperature),
            "same_router_normalize_mixture": bool(self.same_router_normalize_mixture),
            "mixture": [float(v) for v in mix.detach().cpu().tolist()],
        }
        return mix

    def reset_routing_match_stats(self, *, eval_task_id: Optional[int] = None) -> None:
        self._routing_match_correct = 0
        self._routing_match_total = 0
        self._routing_mask_sum = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id = eval_task_id
        self._last_routing_metadata = None
        self._last_classifier_routing = None

    def get_routing_match_stats(self) -> dict[str, Any]:
        total = int(self._routing_match_total)
        correct = int(self._routing_match_correct)
        acc = (correct / total) if total else None
        average_mask_signal = (
            [float(v) / total for v in self._routing_mask_sum]
            if total
            else [0.0 for _ in range(self.task_num)]
        )
        if self._optimal_oracle_weights:
            match_def = "optimal-oracle: argmax(task_end_router_weight) == eval_task_id"
        elif self.oracle_expert_routing:
            match_def = "oracle: mask_signal[eval_task_id] == 1.0"
        else:
            match_def = "argmax(mask_signal) == eval_task_id"
        return {
            "eval_task_id": self._routing_eval_task_id,
            "match_definition": match_def,
            "oracle_expert_routing": bool(self.oracle_expert_routing),
            "correct": correct,
            "total": total,
            "accuracy": acc,
            "mask_signal": average_mask_signal,
            "average_mask_signal": average_mask_signal,
        }

    def get_batch_routing_metadata(self, batch_size: int) -> list[dict[str, Any]]:
        meta = dict(self._last_routing_metadata or {})
        n = max(int(batch_size), 1)
        return [dict(meta) for _ in range(n)]

    def _mix_to_mask_signal(self, mix: Any) -> list[float]:
        if mix is None:
            values: list[float] = []
        elif isinstance(mix, torch.Tensor):
            values = [float(v) for v in mix.detach().float().flatten().cpu().tolist()]
        else:
            values = [float(v) for v in list(mix)]
        if len(values) < self.task_num:
            values.extend([0.0] * (self.task_num - len(values)))
        return values[: self.task_num]

    @staticmethod
    def _argmax_signal(mask_signal: list[float]) -> int:
        if not mask_signal:
            return 0
        return max(range(len(mask_signal)), key=lambda i: float(mask_signal[i]))

    def _record_eval_routing(
        self,
        *,
        mix: Any,
        eval_task_id: Optional[int],
        batch_size: int,
    ) -> None:
        mask_signal = self._mix_to_mask_signal(mix)
        predicted = self._argmax_signal(mask_signal)
        try:
            from method.custom.disco.routing_log import build_eval_lora_metadata

            metadata = build_eval_lora_metadata(
                task_num=self.task_num,
                cos_sim_list=mask_signal,
                hard_expert_id=predicted if self.top1_expert_routing else None,
                predicted_task_id=predicted,
                eval_task_id=eval_task_id,
            )
        except Exception:
            metadata = {
                "mode": (
                    "eval_hard_routing"
                    if self.top1_expert_routing
                    else "eval_soft_routing"
                ),
                "mask_signal": mask_signal,
                "primary_lora": f"lora_{predicted}",
                "predicted_expert_id": predicted,
                "eval_task_id": eval_task_id,
                "routing_match": (
                    predicted == int(eval_task_id) if eval_task_id is not None else None
                ),
            }
        metadata["method"] = self._same_method_label()
        if self._optimal_oracle_weights:
            metadata["routing_source"] = "optimal_oracle_task_end_router"
            metadata["mode"] = "eval_optimal_oracle_routing"
        elif self.oracle_expert_routing:
            metadata["routing_source"] = "oracle_gt_task"
            metadata["mode"] = "eval_oracle_routing"
        elif self._stage1_module_enabled():
            metadata["routing_source"] = (
                f"{self._same_method_label()}_top1"
                if self.top1_expert_routing
                else f"{self._same_method_label()}_mixture"
            )
        elif self._feature_router_enabled():
            metadata["routing_source"] = (
                f"{self._same_method_label()}_top1"
                if self.top1_expert_routing
                else f"{self._same_method_label()}_mixture"
            )
        else:
            source_prefix = "same_hc_prototype" if self.same_hc_prototypes else "same_prototype"
            metadata["routing_source"] = (
                f"{source_prefix}_top1" if self.top1_expert_routing else f"{source_prefix}_mixture"
            )
        if (self._feature_router_enabled() or self._stage1_module_enabled()) and self._last_classifier_routing:
            metadata.update(self._last_classifier_routing)
        metadata["top1_expert_routing"] = bool(self.top1_expert_routing)
        metadata["oracle_expert_routing"] = bool(self.oracle_expert_routing)
        metadata["optimal_oracle_routing"] = bool(self._optimal_oracle_weights)
        if self._optimal_oracle_weights:
            metadata["optimal_oracle_weights_path"] = self.optimal_oracle_weights_path
        metadata["same_hc_prototypes"] = bool(self.same_hc_prototypes)
        if self.same_hc_prototypes:
            metadata["same_hc_num_prototypes"] = int(self.same_hc_num_prototypes)
        self._last_routing_metadata = metadata

        if eval_task_id is None:
            return
        n = max(int(batch_size), 1)
        self._routing_match_total += n
        if predicted == int(eval_task_id):
            self._routing_match_correct += n
        for i, value in enumerate(mask_signal):
            self._routing_mask_sum[i] += float(value) * n

    def initialize_model(self, model: Any) -> None:
        self._model_ref = model
        self._ensure_prototypes_on_model(model)

    def merge_extra_into_adapter_safetensors(
        self,
        output_dir: str,
        extra: Dict[str, torch.Tensor],
        *,
        on_duplicate_key: Literal["raise", "prefer_first", "prefer_second"] = "prefer_second",
    ) -> bool:
        st_path = os.path.join(output_dir, "adapter_model.safetensors")
        return read_merge_write_safetensors(
            st_path, extra, on_duplicate_key=on_duplicate_key
        )

    @staticmethod
    def _state_has_nonempty_anchor_lists(state: Dict[str, Any]) -> bool:
        ia, ta = state.get("image_anchors"), state.get("text_anchors")
        return (
            isinstance(ia, (list, tuple))
            and isinstance(ta, (list, tuple))
            and len(ia) > 0
            and len(ta) > 0
        )

    @staticmethod
    def _normalize_router_state_keys(state: Dict[str, Any]) -> Dict[str, Any]:
        if not any(isinstance(k, str) and k.startswith("_base_model.") for k in state):
            return state
        out: Dict[str, Any] = {}
        for k, v in state.items():
            if isinstance(k, str) and k.startswith("_base_model."):
                out[k[len("_base_model.") :]] = v
            else:
                out[k] = v
        return out

    @staticmethod
    def _canonical_router_buffer_key(name: str) -> str:
        """Align buffer names across CLModel / PeftModel / saved checkpoint key variants."""
        s = name
        if s.startswith("_base_model."):
            s = s[len("_base_model.") :]
        while "base_model.model.model." in s:
            s = s.replace("base_model.model.model.", "base_model.model.", 1)
        return s

    @classmethod
    def _build_router_tensor_index(
        cls,
        state: Dict[str, Any],
        buffer_markers: Tuple[str, ...] = _ROUTER_CARRY_BUFFER_MARKERS,
    ) -> Dict[str, torch.Tensor]:
        idx: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if not isinstance(k, str) or not isinstance(v, torch.Tensor):
                continue
            if not any(m in k for m in buffer_markers):
                continue
            idx[cls._canonical_router_buffer_key(k)] = v
        return idx

    def _read_router_checkpoint_files(
        self,
        load_dir: str,
        *,
        carryover_bin: str = "same_state.bin",
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str, str]:
        st_path = os.path.join(load_dir, "adapter_model.safetensors")
        bin_path = os.path.join(load_dir, carryover_bin)

        state_from_bin: Optional[Dict[str, Any]] = None
        if os.path.isfile(bin_path):
            blob = torch.load(bin_path, map_location="cpu")
            if isinstance(blob, dict):
                state_from_bin = self._normalize_router_state_keys(blob)

        state_from_st: Optional[Dict[str, Any]] = None
        if os.path.isfile(st_path):
            from safetensors.torch import load_file

            flat = load_file(st_path)
            state_from_st = self._tensor_bundle_to_same_state(flat)

        return state_from_bin, state_from_st, bin_path, st_path

    def _merge_router_checkpoint_states(
        self,
        state_from_bin: Optional[Dict[str, Any]],
        state_from_st: Optional[Dict[str, Any]],
        *,
        bin_path: str = "",
        st_path: str = "",
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Pick primary checkpoint source; prefer non-empty anchor lists, then merge the other file."""
        state: Optional[Dict[str, Any]] = None
        p = ""

        if state_from_bin and self._state_has_nonempty_anchor_lists(state_from_bin):
            state = dict(state_from_bin)
            p = bin_path
            if state_from_st:
                for k, v in state_from_st.items():
                    if k not in state:
                        state[k] = v
        elif state_from_st and self._state_has_nonempty_anchor_lists(state_from_st):
            state = dict(state_from_st)
            p = st_path
            if state_from_bin:
                for k, v in state_from_bin.items():
                    if k not in state:
                        state[k] = v
        elif state_from_bin:
            state = dict(state_from_bin)
            p = bin_path
        elif state_from_st:
            state = dict(state_from_st)
            p = st_path

        return state, p

    def carry_buffer_markers(self) -> Tuple[str, ...]:
        """Substrings for carry-over buffers when loading ``same_state.bin`` / safetensors extras."""
        return _ROUTER_CARRY_BUFFER_MARKERS

    def _similarities_to_mixture(self, sims: torch.Tensor) -> torch.Tensor:
        x = sims.to(dtype=torch.float32).reshape(-1)
        if x.numel() != self.task_num:
            raise ValueError(
                f"_similarities_to_mixture: expected {self.task_num} scores, got {x.numel()}"
            )
        logits = x * self.mixture_logit_scale
        mix = F.softmax(logits, dim=0)
        return self._apply_top1_expert_routing(mix)

    def _apply_top1_expert_routing(self, mix: torch.Tensor) -> torch.Tensor:
        """Top-1 Expert Routing: keep only the highest-weight expert (one-hot)."""
        if not self.top1_expert_routing:
            return mix
        mix = mix.reshape(-1)
        if mix.numel() == 0:
            return mix
        top1 = torch.zeros_like(mix)
        top1[int(torch.argmax(mix).item())] = 1.0
        return top1

    def _ensure_prototypes_on_model(self, model: Any) -> None:
        device = next(model.parameters()).device
        if self.image_anchors is None:
            self.image_anchors = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(0.1 * torch.randn(1, self.feature_dim), requires_grad=False)
                    for _ in range(self.task_num)
                ]
            ).to(device)
        if self.text_anchors is None:
            self.text_anchors = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(0.1 * torch.randn(1, self.feature_dim), requires_grad=False)
                    for _ in range(self.task_num)
                ]
            ).to(device)
        if self.image_boundary is None:
            self.image_boundary = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
                    for _ in range(self.task_num)
                ]
            ).to(device)
        if self.text_boundary is None:
            self.text_boundary = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
                    for _ in range(self.task_num)
                ]
            ).to(device)

        self._move_prototypes_to_device(device)
        model.image_anchors = self.image_anchors
        model.text_anchors = self.text_anchors
        model.image_boundary = self.image_boundary
        model.text_boundary = self.text_boundary
        model.task_num = self.task_num

    def _move_prototypes_to_device(self, device: torch.device) -> None:
        for name in ("image_anchors", "text_anchors", "image_boundary", "text_boundary"):
            modules = getattr(self, name, None)
            if modules is not None:
                modules.to(device)
        if self._prior_expert_vec is not None:
            self._prior_expert_vec = self._prior_expert_vec.to(device=device, dtype=torch.float32)

    def _extract_clip_features(
        self, model: Any, images: Any, input_ids: Any, clip_tokenizer: Any, text_tower: Any
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        device = images.device if images is not None else next(model.parameters()).device

        image_feat: Optional[torch.Tensor] = None
        if images is not None:
            try:
                image_feat = extract_routing_image_features(model, images)
            except RuntimeError:
                image_feat = None

        if input_ids is None:
            text_feat = torch.randn(1, self.feature_dim, device=device)
        else:
            main_tokenizer = getattr(model, "tokenizer", None)
            if main_tokenizer is None:
                _base_model = getattr(model, "_base_model", None)
                if _base_model is not None:
                    main_tokenizer = getattr(_base_model, "tokenizer", None)
            tok = main_tokenizer or clip_tokenizer
            input_pad = np.where(
                input_ids.cpu().detach().numpy() != -200,
                input_ids.cpu().detach().numpy(),
                tok.pad_token_id,
            )
            decoded = tok.batch_decode(input_pad, skip_special_tokens=True)
            decoded_hidden = ["\n".join(d.split("\n")[1:]) for d in decoded]
            decoded_clip = [d.split(" ASSISTANT")[0] for d in decoded_hidden]
            clip_inputs = clip_tokenizer(
                decoded_clip,
                padding="longest",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                text_feat = text_tower(clip_inputs)
                text_feat = text_feat[0] if isinstance(text_feat, tuple) else text_feat
        if text_feat.dim() == 1:
            text_feat = text_feat.unsqueeze(0)
        return image_feat, text_feat

    def _clip_tokenizer_and_text_tower(self, model: Any) -> Tuple[Optional[Any], Optional[Any]]:
        """Resolve HiDe-style CLIP tokenizer + text tower across CLModel / PEFT / Llava nesting."""

        def _unwrap_tower(obj: Any) -> Any:
            if isinstance(obj, (list, tuple)) and len(obj) > 0:
                return obj[0]
            return obj

        def _tower_from(m: Any) -> Any:
            if m is None:
                return None
            tt = _unwrap_tower(getattr(m, "text_tower", None))
            if tt is not None:
                return tt
            gt = getattr(m, "get_text_tower", None)
            if callable(gt):
                return _unwrap_tower(gt())
            return None

        clip_tokenizer = getattr(model, "clip_tokenizer", None)
        text_tower = _tower_from(model)
        _base_model = getattr(model, "_base_model", None)
        if _base_model is not None:
            clip_tokenizer = clip_tokenizer or getattr(_base_model, "clip_tokenizer", None)
            text_tower = text_tower or _tower_from(_base_model)
            if hasattr(_base_model, "base_model"):
                clip_tokenizer = clip_tokenizer or getattr(_base_model.base_model, "clip_tokenizer", None)
                text_tower = text_tower or _tower_from(_base_model.base_model)
            if hasattr(_base_model, "model") and text_tower is None:
                text_tower = _tower_from(getattr(_base_model, "model"))
            inner = getattr(_base_model, "model", None)
            if inner is not None and hasattr(inner, "model") and text_tower is None:
                text_tower = _tower_from(getattr(inner, "model"))
        return clip_tokenizer, text_tower

    def _compute_cosine_similarities(
        self, image_feat: Optional[torch.Tensor], text_feat: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        text_feat = text_feat.to(device=device, dtype=torch.float32)
        text_sims: list = []
        for t in range(self.task_num):
            ta_src = self._hc_text_anchors.get(t) if self.same_hc_prototypes else None
            ta = (
                ta_src.detach().to(device=device, dtype=torch.float32)
                if isinstance(ta_src, torch.Tensor)
                else self.text_anchors[t].detach().to(device=device, dtype=torch.float32)
            )
            text_sims.append(F.cosine_similarity(text_feat.unsqueeze(1), ta.unsqueeze(0), dim=2).max())
        text_sims_t = torch.stack(text_sims).to(device=device, dtype=torch.float32)

        if image_feat is not None:
            image_feat = image_feat.to(device=device, dtype=torch.float32)
            image_sims: list = []
            for t in range(self.task_num):
                ia_src = self._hc_image_anchors.get(t) if self.same_hc_prototypes else None
                ia = (
                    ia_src.detach().to(device=device, dtype=torch.float32)
                    if isinstance(ia_src, torch.Tensor)
                    else self.image_anchors[t].detach().to(device=device, dtype=torch.float32)
                )
                image_sims.append(F.cosine_similarity(image_feat.unsqueeze(1), ia.unsqueeze(0), dim=2).max())
            image_sims_t = torch.stack(image_sims).to(device=device, dtype=torch.float32)
            w_img = float(self.same_router_image_weight)
            w_txt = float(self.same_router_text_weight)
            denom = w_img + w_txt
            if denom <= 0.0:
                return text_sims_t
            return (w_img / denom) * image_sims_t + (w_txt / denom) * text_sims_t
        return text_sims_t

    def _router_logits_to_weights(self, logits: torch.Tensor, device: torch.device) -> torch.Tensor:
        scores = self._router_logits_to_scores(logits)
        valid = torch.isfinite(scores) & (scores > -1e8)
        out = torch.zeros(self.task_num, dtype=torch.float32, device=device)
        if not bool(valid.any()):
            return out
        if int(valid.sum().item()) == 1:
            out[int(torch.nonzero(valid, as_tuple=False)[0].item())] = 1.0
            return out
        masked = scores.clone()
        masked[~valid] = -torch.inf
        temp = max(float(self.same_router_temperature), 1e-8)
        return F.softmax(masked / temp, dim=0).to(device=device, dtype=torch.float32)

    def _router_logits_to_scores(self, logits: torch.Tensor) -> torch.Tensor:
        scores = logits.detach().float().reshape(-1)
        if scores.numel() < self.task_num:
            scores = F.pad(scores, (0, self.task_num - scores.numel()), value=-1e9)
        return scores[: self.task_num].to(dtype=torch.float32)

    def _compute_classifier_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        image_weights = torch.zeros(self.task_num, dtype=torch.float32, device=device)
        text_weights = torch.zeros(self.task_num, dtype=torch.float32, device=device)
        image_logits: Optional[torch.Tensor] = None
        text_logits: Optional[torch.Tensor] = None

        if self._image_router is not None and image_feat is not None:
            image_logits = self._image_router.logits(image_feat)
            image_weights = self._router_logits_to_weights(image_logits, device)
        if self._text_router is not None and text_feat is not None:
            text_logits = self._text_router.logits(text_feat)
            text_weights = self._router_logits_to_weights(text_logits, device)

        if self.same_router_fusion == "logit" and text_logits is not None:
            text_scores = self._router_logits_to_scores(text_logits).to(device=device)
            if image_logits is not None and abs(float(self.same_router_image_weight)) > 0.0:
                image_scores = self._router_logits_to_scores(image_logits).to(device=device)
                scores = (
                    float(self.same_router_image_weight) * image_scores
                    + float(self.same_router_text_weight) * text_scores
                )
            else:
                scores = text_scores
            mix = self._router_logits_to_weights(scores, device)
        else:
            mix = (
                float(self.same_router_image_weight) * image_weights
                + float(self.same_router_text_weight) * text_weights
            )
        if float(mix.sum().item()) <= 0.0:
            mix = text_weights if float(text_weights.sum().item()) > 0.0 else image_weights
        if self.same_router_normalize_mixture and float(mix.sum().item()) > 0.0:
            mix = mix / mix.sum().clamp_min(1e-8)
        mix = self._apply_top1_expert_routing(mix)

        self._last_classifier_routing = {
            "same_router": self.same_router,
            "same_router_image_weight": float(self.same_router_image_weight),
            "same_router_text_weight": float(self.same_router_text_weight),
            "same_router_temperature": float(self.same_router_temperature),
            "same_router_fusion": self.same_router_fusion,
            "same_router_normalize_mixture": bool(self.same_router_normalize_mixture),
            "image_mask_signal": [float(v) for v in image_weights[: self.task_num].detach().cpu().tolist()],
            "text_mask_signal": [float(v) for v in text_weights[: self.task_num].detach().cpu().tolist()],
        }
        return mix

    def _append_hc_feature_chunk(
        self,
        storage: Dict[int, List[torch.Tensor]],
        task_id: int,
        feat: Optional[torch.Tensor],
    ) -> None:
        if feat is None:
            return
        tid = int(task_id)
        seen = int(self._hc_seen_samples.get(tid, 0))
        remaining = int(self.same_hc_max_samples) - seen
        if remaining <= 0:
            return
        chunk = feat.detach().to(device="cpu", dtype=torch.float32)
        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)
        if chunk.shape[0] > remaining:
            chunk = chunk[:remaining]
        if chunk.numel() == 0:
            return
        storage.setdefault(tid, []).append(chunk.contiguous())

    def _append_hc_features(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: torch.Tensor,
        task_id: int,
    ) -> None:
        if not self.same_hc_prototypes:
            return
        tid = int(task_id)
        before = int(self._hc_seen_samples.get(tid, 0))
        self._append_hc_feature_chunk(self._hc_text_features, tid, text_feat)
        self._append_hc_feature_chunk(self._hc_image_features, tid, image_feat)
        after = before
        if tid in self._hc_text_features:
            after = sum(int(x.shape[0]) for x in self._hc_text_features[tid])
        elif tid in self._hc_image_features:
            after = sum(int(x.shape[0]) for x in self._hc_image_features[tid])
        self._hc_seen_samples[tid] = min(after, int(self.same_hc_max_samples))

    @staticmethod
    def _agglomerative_labels(x_np: np.ndarray, n_clusters: int) -> np.ndarray:
        from sklearn.cluster import AgglomerativeClustering

        try:
            clusterer = AgglomerativeClustering(
                n_clusters=int(n_clusters),
                metric="cosine",
                linkage="average",
            )
        except TypeError:
            clusterer = AgglomerativeClustering(
                n_clusters=int(n_clusters),
                affinity="cosine",
                linkage="average",
            )
        return np.asarray(clusterer.fit_predict(x_np), dtype=np.int64)

    def _cluster_feature_tensor(self, features: torch.Tensor, target_k: int) -> torch.Tensor:
        feats = features.detach().to(device="cpu", dtype=torch.float32)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        if feats.numel() == 0:
            raise ValueError("_cluster_feature_tensor received an empty feature tensor")
        n = int(feats.shape[0])
        k = max(1, min(int(target_k), n))
        if n <= k:
            return feats.contiguous()

        x = F.normalize(feats, dim=1).numpy()
        try:
            if n <= int(self.same_hc_agglomerative_limit):
                labels = self._agglomerative_labels(x, k)
                return self._centroids_from_labels(feats, labels, k)

            from sklearn.cluster import MiniBatchKMeans

            micro_k = min(n, max(k, int(self.same_hc_microclusters)))
            km = MiniBatchKMeans(
                n_clusters=micro_k,
                batch_size=min(2048, n),
                n_init=3,
                random_state=20260628,
                reassignment_ratio=0.0,
            )
            micro_labels = np.asarray(km.fit_predict(x), dtype=np.int64)
            counts = np.bincount(micro_labels, minlength=micro_k).astype(np.float64)
            keep = counts > 0
            micro_centers = np.asarray(km.cluster_centers_[keep], dtype=np.float32)
            micro_counts = counts[keep]
            if micro_centers.shape[0] <= k:
                labels = np.arange(micro_centers.shape[0], dtype=np.int64)
            else:
                norms = np.linalg.norm(micro_centers, axis=1, keepdims=True)
                micro_for_hc = micro_centers / np.maximum(norms, 1e-8)
                labels = self._agglomerative_labels(micro_for_hc, k)

            out: List[torch.Tensor] = []
            centers_t = torch.from_numpy(micro_centers)
            counts_t = torch.from_numpy(micro_counts.astype(np.float32)).unsqueeze(1)
            for cid in range(int(labels.max()) + 1):
                mask = labels == cid
                if not np.any(mask):
                    continue
                vals = centers_t[mask]
                w = counts_t[mask]
                out.append((vals * w).sum(dim=0) / w.sum().clamp_min(1e-6))
            if out:
                return torch.stack(out, dim=0).to(dtype=torch.float32).contiguous()
        except Exception as exc:
            print(
                f"[same_hc] clustering fallback: {type(exc).__name__}: {exc}",
                flush=True,
            )

        # Deterministic fallback if sklearn is missing or clustering fails.
        step = max(1, math.floor(n / k))
        idx = torch.arange(0, n, step, dtype=torch.long)[:k]
        return feats.index_select(0, idx).contiguous()

    @staticmethod
    def _centroids_from_labels(features: torch.Tensor, labels: np.ndarray, k: int) -> torch.Tensor:
        labels_t = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        out: List[torch.Tensor] = []
        for cid in range(int(k)):
            mask = labels_t == cid
            if bool(mask.any()):
                out.append(features[mask].mean(dim=0))
        if not out:
            return features[:1].contiguous()
        return torch.stack(out, dim=0).to(dtype=torch.float32).contiguous()

    def _replace_anchor_parameter(
        self,
        anchors: torch.nn.ParameterList,
        task_id: int,
        value: torch.Tensor,
    ) -> None:
        device = anchors[task_id].device
        anchors[task_id] = torch.nn.Parameter(
            value.to(device=device, dtype=torch.float32).contiguous(),
            requires_grad=False,
        )

    def _update_anchor_mean(
        self,
        anchors: torch.nn.ParameterList,
        task_id: int,
        prototypes: torch.Tensor,
    ) -> None:
        if prototypes.numel() == 0:
            return
        mean = prototypes.mean(dim=0, keepdim=True)
        anchors[task_id].data.copy_(
            mean.to(device=anchors[task_id].device, dtype=anchors[task_id].dtype)
        )

    def finalize_task_prototypes(self, model: Optional[Any], task_id: int) -> None:
        if self._feature_router_enabled():
            if self._image_router is not None:
                self._image_router.finalize_task(int(task_id))
            if self._text_router is not None:
                self._text_router.finalize_task(int(task_id))
        if not self.same_hc_prototypes:
            return
        tid = int(task_id)
        if tid in self._hc_finalized_tasks:
            return
        if self.text_anchors is None or self.image_anchors is None:
            return

        changed = False
        if tid in self._hc_text_features and self._hc_text_features[tid]:
            text_features = torch.cat(self._hc_text_features.pop(tid), dim=0)
            text_proto = self._cluster_feature_tensor(
                text_features, int(self.same_hc_num_prototypes)
            )
            self._hc_text_anchors[tid] = text_proto.detach().cpu().contiguous()
            self._update_anchor_mean(self.text_anchors, tid, text_proto)
            if self.text_boundary is not None:
                self.text_boundary[tid].data.copy_(
                    torch.tensor([text_features.shape[0]], device=self.text_boundary[tid].device, dtype=self.text_boundary[tid].dtype)
                )
            changed = True

        if tid in self._hc_image_features and self._hc_image_features[tid]:
            image_features = torch.cat(self._hc_image_features.pop(tid), dim=0)
            image_proto = self._cluster_feature_tensor(
                image_features, int(self.same_hc_num_prototypes)
            )
            self._hc_image_anchors[tid] = image_proto.detach().cpu().contiguous()
            self._update_anchor_mean(self.image_anchors, tid, image_proto)
            if self.image_boundary is not None:
                self.image_boundary[tid].data.copy_(
                    torch.tensor([image_features.shape[0]], device=self.image_boundary[tid].device, dtype=self.image_boundary[tid].dtype)
                )
            changed = True

        if changed:
            self._hc_finalized_tasks.add(tid)
            if model is not None:
                self.sync_anchors_to_model(model)
            text_k = int(self._hc_text_anchors.get(tid, self.text_anchors[tid]).shape[0])
            image_k = int(self._hc_image_anchors.get(tid, self.image_anchors[tid]).shape[0])
            print(
                f"[same_hc] task {tid}: finalized text prototypes={text_k}, image prototypes={image_k}",
                flush=True,
            )

    def _update_running_prototypes(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: torch.Tensor,
        task_id: int,
    ) -> None:
        bs = int(text_feat.shape[0])
        with torch.no_grad():
            if self._feature_router_enabled():
                if self._image_router is not None:
                    self._image_router.update(image_feat, task_id)
                if self._text_router is not None:
                    self._text_router.update(text_feat, task_id)
            self._append_hc_features(image_feat, text_feat, task_id)
            if image_feat is not None:
                image_feat = image_feat.to(
                    device=self.image_anchors[task_id].device,
                    dtype=self.image_anchors[task_id].dtype,
                )
                old = self.image_anchors[task_id].data.clone()
                cnt = self.image_boundary[task_id].data.clone()
                new_cnt = cnt + bs
                self.image_anchors[task_id].data.copy_((old * cnt + image_feat.sum(dim=0)) / new_cnt)
                self.image_boundary[task_id].data.copy_(new_cnt)
            text_feat = text_feat.to(
                device=self.text_anchors[task_id].device,
                dtype=self.text_anchors[task_id].dtype,
            )
            oldt = self.text_anchors[task_id].data.clone()
            cntt = self.text_boundary[task_id].data.clone()
            new_cntt = cntt + bs
            self.text_anchors[task_id].data.copy_((oldt * cntt + text_feat.sum(dim=0)) / new_cntt)
            self.text_boundary[task_id].data.copy_(new_cntt)

    @staticmethod
    def _resolve_eval_task_id(model: Any, context: CLContext) -> Optional[int]:
        eval_task_id = getattr(context, "task_id", None)
        if eval_task_id is None:
            eval_task_id = getattr(model, "current_task_id", None)
        if eval_task_id is None:
            return None
        return int(eval_task_id)

    def _load_optimal_oracle_weights(self, path: str) -> Dict[int, torch.Tensor]:
        if not path:
            return {}
        p = os.path.expanduser(path)
        try:
            with open(p, "r", encoding="utf-8") as f:
                blob = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"optimal oracle weights not found: {p}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid optimal oracle weights JSON: {p}") from exc

        raw: Any = blob.get("weights", blob) if isinstance(blob, dict) else blob
        weights: Dict[int, torch.Tensor] = {}
        if isinstance(raw, dict):
            items = raw.items()
        elif isinstance(raw, list):
            items = enumerate(raw)
        else:
            raise ValueError(f"unsupported optimal oracle weights format: {p}")

        for key, value in items:
            if isinstance(value, dict):
                value = value.get("weights", value.get("weight", value.get("vector")))
            if value is None:
                continue
            try:
                task_id = int(key)
            except (TypeError, ValueError):
                continue
            vec = torch.tensor([float(v) for v in list(value)], dtype=torch.float32).reshape(-1)
            if vec.numel() < self.task_num:
                vec = F.pad(vec, (0, self.task_num - vec.numel()))
            vec = vec[: self.task_num]
            total = float(vec.sum().item())
            if total <= 0:
                continue
            weights[task_id] = vec / total
        if not weights:
            raise ValueError(f"no usable task weights in optimal oracle weights file: {p}")
        return weights

    def _optimal_oracle_expert_mix(self, task_id: int, device: torch.device) -> Optional[torch.Tensor]:
        if not self._optimal_oracle_weights:
            return None
        vec = self._optimal_oracle_weights.get(int(task_id))
        if vec is None:
            return None
        return vec.to(device=device, dtype=torch.float32)

    def _one_hot_expert_mix(self, task_id: int, device: torch.device) -> torch.Tensor:
        tid = int(task_id)
        mix = torch.zeros(self.task_num, device=device, dtype=torch.float32)
        if 0 <= tid < self.task_num:
            mix[tid] = 1.0
        return mix

    def _apply_fixed_expert_mix(
        self,
        model: Any,
        mix: torch.Tensor,
        eval_task_id: int,
        *,
        record_eval: bool,
        batch_size: int,
    ) -> None:
        self._write_expert_mix_to_modules(model, mix)
        self._prior_expert_vec = mix.detach()
        if record_eval:
            self._record_eval_routing(
                mix=mix,
                eval_task_id=int(eval_task_id),
                batch_size=batch_size,
            )

    def _apply_oracle_expert_mix(
        self,
        model: Any,
        eval_task_id: int,
        *,
        record_eval: bool,
        batch_size: int,
    ) -> None:
        device = next(model.parameters()).device
        mix = self._one_hot_expert_mix(eval_task_id, device)
        self._apply_fixed_expert_mix(
            model,
            mix,
            eval_task_id,
            record_eval=record_eval,
            batch_size=batch_size,
        )

    def _batch_prepare(
        self,
        model: Any,
        images: Any,
        input_ids: Any,
        context: CLContext,
        *,
        record_eval: bool = False,
    ) -> None:
        model_device = next(model.parameters()).device
        self._move_prototypes_to_device(model_device)

        if self._optimal_oracle_weights and not model.training:
            eval_task_id = self._resolve_eval_task_id(model, context)
            if eval_task_id is not None and 0 <= eval_task_id < self.task_num:
                mix = self._optimal_oracle_expert_mix(eval_task_id, model_device)
                if mix is not None:
                    batch_size = 1
                    if input_ids is not None and hasattr(input_ids, "shape"):
                        batch_size = int(input_ids.shape[0])
                    self._apply_fixed_expert_mix(
                        model,
                        mix,
                        eval_task_id,
                        record_eval=record_eval,
                        batch_size=batch_size,
                    )
                    return

        if self.oracle_expert_routing and not model.training:
            eval_task_id = self._resolve_eval_task_id(model, context)
            if eval_task_id is not None and 0 <= eval_task_id < self.task_num:
                batch_size = 1
                if input_ids is not None and hasattr(input_ids, "shape"):
                    batch_size = int(input_ids.shape[0])
                self._apply_oracle_expert_mix(
                    model,
                    eval_task_id,
                    record_eval=record_eval,
                    batch_size=batch_size,
                )
                return

        clip_tokenizer, text_tower = self._clip_tokenizer_and_text_tower(model)
        if clip_tokenizer is None or text_tower is None:
            return

        if input_ids is None or (hasattr(input_ids, "shape") and input_ids.shape[1] <= 1):
            if self._prior_expert_vec is not None:
                mix = self._prior_expert_vec.to(model_device)
                self._write_expert_mix_to_modules(model, mix)
                if record_eval:
                    eval_task_id = getattr(context, "task_id", None)
                    if eval_task_id is None:
                        eval_task_id = getattr(model, "current_task_id", None)
                    batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
                    self._record_eval_routing(
                        mix=mix,
                        eval_task_id=int(eval_task_id) if eval_task_id is not None else None,
                        batch_size=batch_size,
                    )
            return

        image_feat, text_feat = self._extract_clip_features(model, images, input_ids, clip_tokenizer, text_tower)
        device = text_feat.device
        self._move_prototypes_to_device(device)

        if (
            model.training
            and torch.is_grad_enabled()
            and context.task_id is not None
            and 0 <= int(context.task_id) < self.task_num
        ):
            tid = int(context.task_id)
            self._update_running_prototypes(image_feat, text_feat, tid)
            mix = torch.zeros(self.task_num, device=device, dtype=torch.float32)
            mix[tid] = 1.0
            self._write_expert_mix_to_modules(model, mix)
            self._prior_expert_vec = mix.detach()
            return

        if self._stage1_module_enabled():
            mix = self._compute_stage1_module_mixture(image_feat, text_feat, device)
        elif self._feature_router_enabled():
            mix = self._compute_classifier_mixture(image_feat, text_feat, device)
        else:
            sims_t = self._compute_cosine_similarities(image_feat, text_feat, device)
            mix = self._similarities_to_mixture(sims_t)
        self._write_expert_mix_to_modules(model, mix)
        self._prior_expert_vec = mix.detach()
        if record_eval:
            eval_task_id = getattr(context, "task_id", None)
            if eval_task_id is None:
                eval_task_id = getattr(model, "current_task_id", None)
            batch_size = int(text_feat.shape[0]) if hasattr(text_feat, "shape") else 1
            self._record_eval_routing(
                mix=mix,
                eval_task_id=int(eval_task_id) if eval_task_id is not None else None,
                batch_size=batch_size,
            )

    def on_input_prep(
        self, model: Any, args: tuple, kwargs: dict, context: CLContext
    ) -> None:
        images = kwargs.get("images", None)
        input_ids = args[0] if args else None
        self._batch_prepare(model, images, input_ids, context)

    def pre_generate_hook(
        self, model: Any, input_ids: Any, images: Any, context: CLContext
    ) -> bool:
        self._batch_prepare(model, images, input_ids, context, record_eval=True)
        return True

    def _matches_peft_expert_layer(self, module: Any) -> bool:
        name = module.__class__.__name__
        target = self.peft_expert_layer_name
        return name == target or name.startswith(f"{target}")

    def _write_expert_mix_to_modules(self, model: Any, mix: torch.Tensor) -> None:
        mix = mix.detach()
        for module in model.modules():
            if not self._matches_peft_expert_layer(module):
                continue
            target_len = int(getattr(module, "expert_num", mix.numel()))
            vec = mix
            if mix.numel() != target_len:
                vec = torch.zeros(target_len, dtype=mix.dtype, device=mix.device)
                copy_len = min(target_len, mix.numel())
                vec[:copy_len] = mix[:copy_len]
                vec = vec / (vec.sum() + 1e-8)
            module.router = vec.to(device=next(module.parameters()).device, dtype=torch.float32)

    def sync_anchors_to_model(self, model: Any) -> None:
        if model is None:
            return
        self._move_prototypes_to_device(next(model.parameters()).device)
        if self.image_anchors is not None:
            object.__setattr__(model, "image_anchors", self.image_anchors)
        if self.text_anchors is not None:
            object.__setattr__(model, "text_anchors", self.text_anchors)
        if self.image_boundary is not None:
            object.__setattr__(model, "image_boundary", self.image_boundary)
        if self.text_boundary is not None:
            object.__setattr__(model, "text_boundary", self.text_boundary)

    def load_state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.image_anchors is not None:
            out["image_anchors"] = [p.detach().cpu().clone() for p in self.image_anchors]
        if self.text_anchors is not None:
            out["text_anchors"] = [p.detach().cpu().clone() for p in self.text_anchors]
        if self.image_boundary is not None:
            out["image_boundary"] = [p.detach().cpu().clone() for p in self.image_boundary]
        if self.text_boundary is not None:
            out["text_boundary"] = [p.detach().cpu().clone() for p in self.text_boundary]
        if self.same_hc_prototypes:
            out["image_hc_anchors"] = [
                self._hc_image_anchors.get(i, torch.empty(0, self.feature_dim)).detach().cpu().clone()
                for i in range(self.task_num)
            ]
            out["text_hc_anchors"] = [
                self._hc_text_anchors.get(i, torch.empty(0, self.feature_dim)).detach().cpu().clone()
                for i in range(self.task_num)
            ]
        if self._feature_router_enabled():
            out["same_router"] = self.same_router
            out["same_router_image_weight"] = float(self.same_router_image_weight)
            out["same_router_text_weight"] = float(self.same_router_text_weight)
            out["same_router_temperature"] = float(self.same_router_temperature)
            out["same_router_fusion"] = self.same_router_fusion
            out["same_router_normalize_mixture"] = bool(self.same_router_normalize_mixture)
            out["same_router_state"] = {
                "image": self._image_router.state_dict() if self._image_router is not None else None,
                "text": self._text_router.state_dict() if self._text_router is not None else None,
            }
        elif self._stage1_module_enabled() and self._stage1_router is not None:
            out["same_router"] = self.same_router
            out["same_router_temperature"] = float(self.same_router_temperature)
            out["same_router_normalize_mixture"] = bool(self.same_router_normalize_mixture)
            out["same_router_state"] = {
                "module": self._stage1_router.state_dict(),
            }
        if self._prior_expert_vec is not None:
            t = self._prior_expert_vec.detach().cpu().contiguous().clone()
            out[_PRIOR_VEC_KEY] = t
            out[_LEGACY_PRIOR_KEY] = t.clone()
        return out

    def restore_state(self, state: Dict[str, Any], model: Optional[Any] = None) -> Tuple[bool, bool]:
        """Restore SAME/Router prototypes and auxiliary tensors.

        Returns:
            ``(anchor_lists_ok, aux_ok)`` — ``anchor_lists_ok`` is True only when **both**
            ``image_anchors`` and ``text_anchors`` non-empty lists were copied.
            ``aux_ok`` is True when boundaries and/or the routing prior were restored.
        """
        anchor_lists_ok = False
        aux_ok = False

        if (
            self.image_anchors is not None
            and self.text_anchors is not None
            and self._state_has_nonempty_anchor_lists(state)
        ):
            ia = state["image_anchors"]
            ta = state["text_anchors"]
            for i, p in enumerate(ia):
                if i < len(self.image_anchors) and isinstance(p, torch.Tensor):
                    target = p.to(device=self.image_anchors[i].device, dtype=torch.float32).contiguous()
                    if tuple(self.image_anchors[i].shape) == tuple(target.shape):
                        self.image_anchors[i].data.copy_(target.to(dtype=self.image_anchors[i].dtype))
                    elif self.same_hc_prototypes and target.dim() == 2 and int(target.shape[-1]) == self.feature_dim:
                        self._hc_image_anchors[i] = target.detach().cpu().contiguous()
                        self._update_anchor_mean(self.image_anchors, i, target)
            for i, p in enumerate(ta):
                if i < len(self.text_anchors) and isinstance(p, torch.Tensor):
                    target = p.to(device=self.text_anchors[i].device, dtype=torch.float32).contiguous()
                    if tuple(self.text_anchors[i].shape) == tuple(target.shape):
                        self.text_anchors[i].data.copy_(target.to(dtype=self.text_anchors[i].dtype))
                    elif self.same_hc_prototypes and target.dim() == 2 and int(target.shape[-1]) == self.feature_dim:
                        self._hc_text_anchors[i] = target.detach().cpu().contiguous()
                        self._update_anchor_mean(self.text_anchors, i, target)
            anchor_lists_ok = True

        if "image_hc_anchors" in state and isinstance(state["image_hc_anchors"], (list, tuple)):
            self._hc_image_anchors = {}
            for i, p in enumerate(state["image_hc_anchors"]):
                if i < self.task_num and isinstance(p, torch.Tensor) and p.numel() > 0:
                    self._hc_image_anchors[i] = p.detach().cpu().to(dtype=torch.float32).contiguous()
            aux_ok = True
        if "text_hc_anchors" in state and isinstance(state["text_hc_anchors"], (list, tuple)):
            self._hc_text_anchors = {}
            for i, p in enumerate(state["text_hc_anchors"]):
                if i < self.task_num and isinstance(p, torch.Tensor) and p.numel() > 0:
                    self._hc_text_anchors[i] = p.detach().cpu().to(dtype=torch.float32).contiguous()
            aux_ok = True

        if "image_boundary" in state and isinstance(state["image_boundary"], (list, tuple)) and self.image_boundary is not None:
            for i, p in enumerate(state["image_boundary"]):
                if i < len(self.image_boundary) and isinstance(p, torch.Tensor):
                    self.image_boundary[i].data.copy_(
                        p.to(device=self.image_boundary[i].device, dtype=self.image_boundary[i].dtype)
                    )
            aux_ok = True
        if "text_boundary" in state and isinstance(state["text_boundary"], (list, tuple)) and self.text_boundary is not None:
            for i, p in enumerate(state["text_boundary"]):
                if i < len(self.text_boundary) and isinstance(p, torch.Tensor):
                    self.text_boundary[i].data.copy_(
                        p.to(device=self.text_boundary[i].device, dtype=self.text_boundary[i].dtype)
                    )
            aux_ok = True

        pv = None
        if _PRIOR_VEC_KEY in state and isinstance(state[_PRIOR_VEC_KEY], torch.Tensor):
            pv = state[_PRIOR_VEC_KEY]
        elif _LEGACY_PRIOR_KEY in state and isinstance(state[_LEGACY_PRIOR_KEY], torch.Tensor):
            pv = state[_LEGACY_PRIOR_KEY]
        if pv is not None:
            device = next(model.parameters()).device if model is not None else pv.device
            self._prior_expert_vec = pv.clone().to(device=device, dtype=torch.float32)
            aux_ok = True

        router_state = state.get("same_router_state")
        if self._feature_router_enabled() and isinstance(router_state, dict):
            image_state = router_state.get("image")
            text_state = router_state.get("text")
            if self._image_router is not None and isinstance(image_state, dict):
                self._image_router.load_state_dict(image_state)
            if self._text_router is not None and isinstance(text_state, dict):
                self._text_router.load_state_dict(text_state)
            aux_ok = True
        elif self._feature_router_enabled():
            print(
                f"[{self._same_method_label()}] warning: checkpoint has no "
                "same_router_state; classifier routing statistics are empty.",
                flush=True,
            )
        elif self._stage1_module_enabled():
            if isinstance(router_state, dict) and self._stage1_router is not None:
                module_state = router_state.get("module", router_state)
                if isinstance(module_state, dict):
                    self._stage1_router.load_state_dict(module_state)
                    aux_ok = True
            else:
                print(
                    f"[{self._same_method_label()}] warning: checkpoint has no "
                    "same_router_state.module for DDAS.",
                    flush=True,
                )

        if model is not None:
            self._model_ref = model
            self.sync_anchors_to_model(model)
        return anchor_lists_ok, aux_ok

    def restore_state_any(self, state: Dict[str, Any], model: Optional[Any] = None) -> bool:
        """True if prototypes, boundaries, or prior were restored."""
        a_ok, x_ok = self.restore_state(state, model=model)
        return bool(a_ok or x_ok)

    def _same_state_to_tensor_bundle(self, same_state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        pref = self._PRISM_SAME_PREFIX
        out: Dict[str, torch.Tensor] = {}
        list_keys = (
            "image_anchors",
            "text_anchors",
            "image_boundary",
            "text_boundary",
            "image_hc_anchors",
            "text_hc_anchors",
        )
        for lk in list_keys:
            if lk not in same_state:
                continue
            seq = same_state[lk]
            if not isinstance(seq, (list, tuple)):
                continue
            for i, t in enumerate(seq):
                if isinstance(t, torch.Tensor):
                    out[f"{pref}{lk}.{i}"] = t.detach().cpu().contiguous().clone()
        for pk in ("_prior_expert_vec", "_last_routing"):
            if pk in same_state and isinstance(same_state[pk], torch.Tensor):
                out[f"{pref}{pk}"] = same_state[pk].detach().cpu().contiguous().clone()
        for k, v in same_state.items():
            if k in list_keys or k in ("_prior_expert_vec", "_last_routing"):
                continue
            if isinstance(v, torch.Tensor):
                safe = k.replace(".", "__DOT__")
                out[f"{pref}buf.{safe}"] = v.detach().cpu().contiguous().clone()
        return out

    def _tensor_bundle_to_same_state(self, flat: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        for pref in (self._PRISM_SAME_PREFIX,) + self._LEGACY_SAME_PREFIXES:
            sub = {k: v for k, v in flat.items() if k.startswith(pref)}
            if not sub:
                continue
            state: Dict[str, Any] = {}
            list_keys = (
                "image_anchors",
                "text_anchors",
                "image_boundary",
                "text_boundary",
                "image_hc_anchors",
                "text_hc_anchors",
            )
            for lk in list_keys:
                pref_list = f"{pref}{lk}."
                idx_tensors: Dict[int, torch.Tensor] = {}
                for k, v in sub.items():
                    if not k.startswith(pref_list):
                        continue
                    tail = k[len(pref_list) :]
                    if tail.isdigit():
                        idx_tensors[int(tail)] = v
                if idx_tensors:
                    mx = max(idx_tensors)
                    lst = [idx_tensors[i] for i in range(mx + 1) if i in idx_tensors]
                    if lst:
                        state[lk] = lst
            for pk in ("_prior_expert_vec", "_last_routing"):
                key = f"{pref}{pk}"
                if key in sub:
                    state[pk] = sub[key]
            buf_prefix = f"{pref}buf."
            for k, v in sub.items():
                if not k.startswith(buf_prefix):
                    continue
                orig = k[len(buf_prefix) :].replace("__DOT__", ".")
                state[orig] = v
            return state
        return {}

    def print_carryover_restore_summary(
        self, path: str, state: Dict[str, Any], tag: str = "[Router]"
    ) -> None:
        pass

    def save_carryover_file(self, output_dir: str, filename: str = "carryover_state.bin") -> bool:
        os.makedirs(output_dir, exist_ok=True)
        state = self.load_state()
        if not state:
            return False
        torch.save(state, os.path.join(output_dir, filename))
        return True

    def load_carryover_file(
        self, load_dir: str, model: Optional[Any] = None, filename: str = "carryover_state.bin"
    ) -> bool:
        p = os.path.join(load_dir, filename)
        if not os.path.exists(p):
            return False
        state = torch.load(p, map_location="cpu")
        if not isinstance(state, dict):
            return False
        ok = self.restore_state_any(state, model=model)
        if ok:
            self.print_carryover_restore_summary(p, state)
        return ok


