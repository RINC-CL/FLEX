from method.base.integration import CLIntegration
from method.base.peft_extension import register_peft_extension
from method.base.context import CLContext
from method.base.hooks import HookManager
from method.factory import CLMethodFactory
from method.base.routing_utils import extract_routing_image_features
from method.custom.disco.routing_log import (
    build_eval_lora_metadata,
    build_training_lora_report,
    format_training_lora_log_line,
    write_json_report,
)
from method.custom.disco.router_classifiers import (
    FeCAMRoutingClassifier,
    HCSOINNRoutingClassifier,
    RanPACRoutingClassifier,
)
from method.custom.purelora.routers.ddas import DDASRoutingClassifier
from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
import torch
import torch.nn.functional as F
from typing import Any, Dict, Optional, List
import numpy as np
import os
import math


_PEFT_EXT_REGISTERED = False


def ensure_peft_extension_registered() -> None:
    global _PEFT_EXT_REGISTERED
    if _PEFT_EXT_REGISTERED:
        return

    from PEFT.peft_model import PeftModelForCausalLMLORAMOEDisCo
    from PEFT.tuners.custom.disco import DiscoMOELoraConfig, DiscoMOELoraModel

    register_peft_extension(
        peft_type="MOE_LORA_DisCo",
        config_cls=DiscoMOELoraConfig,
        tuner_model_cls=DiscoMOELoraModel,
        task_type="CAUSAL_LM_DisCo",
        task_peft_model_cls=PeftModelForCausalLMLORAMOEDisCo,
    )
    _PEFT_EXT_REGISTERED = True


@CLMethodFactory.register("disco")
class DiscoIntegration(CLIntegration):

    def __init__(self, config: Any):
        super().__init__(config)
        self.hook_manager = HookManager()

        self.task_num = int(getattr(config, "task_num", getattr(config, "expert_num", 8)))
        self.feature_dim = int(getattr(config, "clip_feature_dim", 768))
        self.routing_temperature = float(getattr(config, "routing_temperature", 0.05))
        self.disco_router = str(getattr(config, "disco_router", "prototype") or "prototype").strip().lower()
        if self.disco_router in {"base", "ncm", "cosine"}:
            self.disco_router = "prototype"
        self.disco_router_temperature = float(
            getattr(config, "disco_router_temperature", self.routing_temperature)
        )
        self.disco_router_image_weight = float(getattr(config, "disco_router_image_weight", 0.0))
        self.disco_router_text_weight = float(getattr(config, "disco_router_text_weight", 1.0))
        self.disco_router_use_image = self._as_bool(
            getattr(config, "disco_router_use_image", False)
        )
        if not self.disco_router_use_image:
            self.disco_router_image_weight = 0.0
        self.disco_router_normalize_mixture = self._as_bool(
            getattr(config, "disco_router_normalize_mixture", True)
        )
        self.disco_router_fusion = str(
            getattr(config, "disco_router_fusion", "prob") or "prob"
        ).strip().lower()
        if self.disco_router_fusion not in {"prob", "logit"}:
            self.disco_router_fusion = "prob"
        self.purelora_stage1_state_path = str(
            getattr(
                config,
                "purelora_stage1_state_path",
                os.environ.get("DISCO_PURELORA_STAGE1_STATE", ""),
            )
            or os.environ.get("DISCO_PURELORA_STAGE1_STATE", "")
        ).strip()
        self._purelora_stage1_state: Optional[dict[str, Any]] = None
        self._purelora_stage1_loaded = False
        if self.disco_router == "purelora_stage1":
            self._prepare_purelora_stage1_state()
        self.disco_hc_prototypes = bool(getattr(config, "disco_hc_prototypes", False))
        self.disco_hc_num_prototypes = int(getattr(config, "disco_hc_num_prototypes", 100))
        self.disco_hc_max_samples = int(getattr(config, "disco_hc_max_samples", 10000))
        self.disco_hc_agglomerative_limit = int(getattr(config, "disco_hc_agglomerative_limit", 4000))
        self.disco_hc_microclusters = int(getattr(config, "disco_hc_microclusters", 1000))
        self.oracle_expert_routing = bool(getattr(config, "oracle_expert_routing", False))

        self.image_anchors: Optional[torch.nn.ParameterList] = None
        self.text_anchors: Optional[torch.nn.ParameterList] = None
        self.image_boundary: Optional[torch.nn.ParameterList] = None
        self.text_boundary: Optional[torch.nn.ParameterList] = None
        self._hc_text_features: dict[int, list[torch.Tensor]] = {}
        self._hc_text_anchors: dict[int, torch.Tensor] = {}
        self._hc_finalized_tasks: set[int] = set()
        self._image_router = self._build_feature_router(modality="image")
        self._text_router = self._build_feature_router(modality="text")
        self._stage1_router = self._build_stage1_module_router()
        self._last_classifier_routing: Optional[dict[str, Any]] = None

        self._routing_match_correct: int = 0
        self._routing_match_total: int = 0
        self._routing_mask_sum: list[float] = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id: Optional[int] = None
        self._last_routing_metadata: Optional[dict[str, Any]] = None

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _feature_router_enabled(self) -> bool:
        return self.disco_router in {"fecam", "ranpac", "hcsoinn"}

    def _prepare_purelora_stage1_state(self) -> None:
        """Read and validate the external PureLoRA base router state."""

        if not self.purelora_stage1_state_path:
            raise ValueError(
                "disco_router=purelora_stage1 requires "
                "DISCO_PURELORA_STAGE1_STATE or purelora_stage1_state_path"
            )
        state_path = os.path.abspath(os.path.expanduser(self.purelora_stage1_state_path))
        if not os.path.isfile(state_path):
            raise FileNotFoundError(
                f"PureLoRA stage-1 state does not exist: {state_path}"
            )
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            raise RuntimeError(f"Invalid PureLoRA stage-1 state: {state_path}")
        if int(state.get("task_num", -1)) != self.task_num:
            raise RuntimeError(
                "PureLoRA stage-1 task count mismatch: "
                f"state={state.get('task_num')}, current={self.task_num}"
            )
        if int(state.get("feature_dim", -1)) != self.feature_dim:
            raise RuntimeError(
                "PureLoRA stage-1 feature dimension mismatch: "
                f"state={state.get('feature_dim')}, current={self.feature_dim}"
            )
        if bool(state.get("purelora_hc_prototypes", False)):
            raise RuntimeError(
                "The stage-1 control requires ordinary PureLoRA base "
                "prototype state, not a PureLoRA-HC state"
            )
        for name in ("image_anchors", "text_anchors"):
            values = state.get(name)
            if not isinstance(values, (list, tuple)) or len(values) != self.task_num:
                raise RuntimeError(
                    f"PureLoRA stage-1 state field {name} must contain "
                    f"exactly {self.task_num} anchors"
                )
            for index, value in enumerate(values):
                if not isinstance(value, torch.Tensor) or value.numel() == 0:
                    raise RuntimeError(
                        f"PureLoRA stage-1 state field {name}[{index}] is invalid"
                    )

        # PureLoRA base uses softmax(average cosine similarity * 28) with
        # equal image/text weights.  These values override DISCO defaults.
        scale = float(state.get("mixture_logit_scale", 28.0))
        if scale <= 0:
            raise RuntimeError(f"Invalid PureLoRA mixture_logit_scale={scale}")
        self.disco_router_temperature = 1.0 / scale
        self.disco_router_image_weight = float(state.get("purelora_image_weight", 0.5))
        self.disco_router_text_weight = float(state.get("purelora_text_weight", 0.5))
        self.disco_router_use_image = self.disco_router_image_weight > 0.0
        self.disco_router_fusion = "logit"
        self.disco_router_normalize_mixture = True
        self.purelora_stage1_state_path = state_path
        self._purelora_stage1_state = state

    def _load_purelora_stage1_anchors(self) -> None:
        """Replace DISCO anchors with the exact PureLoRA base anchors."""

        if self.disco_router != "purelora_stage1":
            return
        if self._purelora_stage1_state is None:
            self._prepare_purelora_stage1_state()
        state = self._purelora_stage1_state or {}
        for field_name, target in (
            ("image_anchors", self.image_anchors),
            ("text_anchors", self.text_anchors),
        ):
            values = state[field_name]
            if target is None or len(target) != len(values):
                raise RuntimeError(f"Cannot load PureLoRA stage-1 {field_name}")
            for index, value in enumerate(values):
                self._assign_param_data(target[index], value)
        self._purelora_stage1_loaded = True

    def _stage1_module_enabled(self) -> bool:
        return self.disco_router == "ddas"

    def _build_feature_router(self, *, modality: str):
        if not self._feature_router_enabled():
            return None
        if modality == "image" and not self.disco_router_use_image:
            return None
        if self.disco_router == "fecam":
            return FeCAMRoutingClassifier(
                task_num=self.task_num,
                feature_dim=self.feature_dim,
                covariance_mode=str(getattr(self.config, "fecam_covariance_mode", "full")),
                shrink_alpha1=float(getattr(self.config, "fecam_alpha1", 1.0)),
                shrink_alpha2=float(getattr(self.config, "fecam_alpha2", 1.0)),
                normalize_covariance=self._as_bool(
                    getattr(self.config, "fecam_normalize_covariance", True)
                ),
                normalize_features=self._as_bool(
                    getattr(self.config, "fecam_normalize_features", True)
                ),
                eps=float(getattr(self.config, "fecam_eps", 1e-5)),
            )
        if self.disco_router == "ranpac":
            seed = int(getattr(self.config, "ranpac_seed", 20260710))
            if modality == "image":
                seed += 17
            return RanPACRoutingClassifier(
                task_num=self.task_num,
                feature_dim=self.feature_dim,
                projection_dim=int(getattr(self.config, "ranpac_projection_dim", 1024)),
                ridge_lambda=float(getattr(self.config, "ranpac_ridge_lambda", 1.0)),
                seed=seed,
                normalize_features=self._as_bool(
                    getattr(self.config, "ranpac_normalize_features", True)
                ),
                projection_scale=str(getattr(self.config, "ranpac_projection_scale", "sqrt_dim")),
                use_relu=self._as_bool(getattr(self.config, "ranpac_use_relu", True)),
            )
        if self.disco_router == "hcsoinn":
            if modality == "image" and not self.disco_router_use_image:
                return None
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
                use_soinn_refinement=self._as_bool(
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
                normalize_features=self._as_bool(
                    getattr(self.config, "hcsoinn_normalize_features", False)
                ),
                seed=seed,
            )
        return None

    def _build_stage1_module_router(self) -> Optional[object]:
        if not self._stage1_module_enabled():
            return None
        use_text = self._as_bool(getattr(self.config, "ddas_use_text", True))
        return DDASRoutingClassifier(
            task_num=self.task_num,
            feature_dim=self.feature_dim * 2 if use_text else self.feature_dim,
            code_dim=int(getattr(self.config, "ddas_code_dim", 128)),
            normalize_features=self._as_bool(
                getattr(self.config, "ddas_normalize_features", True)
            ),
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

    def _compute_stage1_module_routing(
        self,
        image_feat,
        text_feat,
    ) -> list[float]:
        router = self._stage1_router
        if router is None:
            return self._one_hot_mask_signal(0)
        use_text = self._as_bool(getattr(self.config, "ddas_use_text", True))
        if use_text:
            concat = self._concat_modal_features(image_feat, text_feat)
            mix = self._router_logits_to_weights(router.logits(concat))
        else:
            mix = self._router_logits_to_weights(router.logits(image_feat))
        if float(mix.sum().item()) <= 0.0:
            values = self._one_hot_mask_signal(0)
        else:
            if self.disco_router_normalize_mixture:
                mix = mix / mix.sum().clamp_min(1e-8)
            values = [float(v) for v in mix[: self.task_num].tolist()]
        self._last_classifier_routing = {
            "disco_router": self.disco_router,
            "disco_router_temperature": float(self.disco_router_temperature),
            "disco_router_normalize_mixture": bool(self.disco_router_normalize_mixture),
            "mask_signal": values,
        }
        return values

    def _disco_method_label(self) -> str:
        if self.disco_router == "purelora_stage1":
            return "disco_purelora_stage1"
        if self.disco_router == "fecam":
            return "disco_fecam"
        if self.disco_router == "ranpac":
            return "disco_ranpac"
        if self.disco_router == "hcsoinn":
            return "disco_hcsoinn"
        if self.disco_router == "ddas":
            return "disco_ddas"
        return "disco_hc" if self.disco_hc_prototypes else "disco"

    def reset_routing_match_stats(self, *, eval_task_id: Optional[int] = None) -> None:
        self._routing_match_correct = 0
        self._routing_match_total = 0
        self._routing_mask_sum = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id = eval_task_id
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
        match_def = (
            "oracle: mask_signal[eval_task_id] == 1.0"
            if self.oracle_expert_routing
            else "argmax(mask_signal) == eval_task_id"
        )
        return {
            "eval_task_id": self._routing_eval_task_id,
            "match_definition": match_def,
            "oracle_expert_routing": bool(self.oracle_expert_routing),
            "routing_source": (
                "purelora_stage1"
                if self.disco_router == "purelora_stage1"
                else None
            ),
            "purelora_stage1_loaded": bool(self._purelora_stage1_loaded),
            "purelora_stage1_state_path": (
                self.purelora_stage1_state_path
                if self.disco_router == "purelora_stage1"
                else None
            ),
            "correct": correct,
            "total": total,
            "accuracy": acc,
            "mask_signal": average_mask_signal,
            "average_mask_signal": average_mask_signal,
        }

    def write_training_lora_report(
        self,
        *,
        task_id: int,
        task_num: int | None = None,
        dataset_name: str | None = None,
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        report = build_training_lora_report(
            task_id=int(task_id),
            task_num=int(task_num or self.task_num),
            dataset_name=dataset_name,
        )
        print(
            format_training_lora_log_line(dataset_name=dataset_name, task_id=int(task_id)),
            flush=True,
        )
        if output_dir:
            write_json_report(
                os.path.join(output_dir, "disco_lora_train.json"),
                report,
            )
        return report

    def _capture_eval_routing(
        self,
        *,
        cos_sim_list: list[float] | None,
        hard_expert_id: int | None,
        predicted_task_id: int,
        eval_task_id: int | None,
    ) -> None:
        self._last_routing_metadata = build_eval_lora_metadata(
            task_num=self.task_num,
            cos_sim_list=cos_sim_list,
            hard_expert_id=hard_expert_id,
            predicted_task_id=predicted_task_id,
            eval_task_id=eval_task_id,
        )
        self._last_routing_metadata["method"] = self._disco_method_label()
        self._last_routing_metadata["oracle_expert_routing"] = bool(self.oracle_expert_routing)
        if self.oracle_expert_routing:
            self._last_routing_metadata["routing_source"] = "oracle_gt_task"
            self._last_routing_metadata["mode"] = "eval_oracle_routing"
        else:
            if self.disco_router == "purelora_stage1":
                source = "purelora_stage1"
            elif self._stage1_module_enabled():
                source = f"{self._disco_method_label()}_mixture"
            elif self._feature_router_enabled():
                source = f"{self._disco_method_label()}_text_classifier"
            else:
                source = "disco_hc_text_prototype" if self.disco_hc_prototypes else "disco_text_prototype"
            self._last_routing_metadata["routing_source"] = source
            if self.disco_router == "purelora_stage1":
                self._last_routing_metadata["purelora_stage1_state_path"] = self.purelora_stage1_state_path
                self._last_routing_metadata["purelora_stage1_loaded"] = bool(self._purelora_stage1_loaded)
        if (
            (self._feature_router_enabled() or self._stage1_module_enabled())
            and not self.oracle_expert_routing
            and self._last_classifier_routing
        ):
            self._last_routing_metadata.update(self._last_classifier_routing)

    def get_batch_routing_metadata(self, batch_size: int) -> list[dict[str, Any]]:
        meta = dict(self._last_routing_metadata or {})
        n = max(int(batch_size), 1)
        return [dict(meta) for _ in range(n)]

    def initialize_model(self, model):
        device = next(model.parameters()).device

        for name, param in model.named_parameters():
            param.requires_grad = False

        if self.image_anchors is None:
            self.image_anchors = torch.nn.ParameterList([
                torch.nn.Parameter(0.1 * torch.randn(1, self.feature_dim), requires_grad=False)
                for _ in range(self.task_num)
            ]).to(device)

        if self.text_anchors is None:
            self.text_anchors = torch.nn.ParameterList([
                torch.nn.Parameter(0.1 * torch.randn(1, self.feature_dim), requires_grad=False)
                for _ in range(self.task_num)
            ]).to(device)

        if self.image_boundary is None:
            self.image_boundary = torch.nn.ParameterList([
                torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
                for _ in range(self.task_num)
            ]).to(device)

        if self.text_boundary is None:
            self.text_boundary = torch.nn.ParameterList([
                torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
                for _ in range(self.task_num)
            ]).to(device)

        self._ensure_prototype_state_fp32()

        model.image_anchors = self.image_anchors
        model.text_anchors = self.text_anchors
        model.image_boundary = self.image_boundary
        model.text_boundary = self.text_boundary
        model.task_num = self.task_num

        self._setup_disco_lora(model)

        for name, param in model.named_parameters():
            if any(p in name for p in ['image_anchors', 'text_anchors', 'image_boundary', 'text_boundary']):
                param.requires_grad = False

    @staticmethod
    def _assign_param_data(param: torch.nn.Parameter, value: torch.Tensor) -> None:
        param.data = value.detach().to(device=param.device, dtype=torch.float32).clone()
        param.requires_grad = False

    def _ensure_prototype_state_fp32(self) -> None:
        for params in (self.image_anchors, self.text_anchors, self.image_boundary, self.text_boundary):
            if params is None:
                continue
            for param in params:
                if param.data.dtype != torch.float32:
                    self._assign_param_data(param, param.data.float())
                else:
                    param.requires_grad = False

    def _setup_disco_lora(self, model):
        try:
            ensure_peft_extension_registered()
            from PEFT.tuners.custom.disco import DiscoMOELoraConfig
            from PEFT import get_peft_model

            target_modules = self._find_target_modules(model)

            raw_r = int(getattr(self.config, 'lora_r', 64))
            if raw_r % self.task_num != 0:
                adjusted_r = ((raw_r // self.task_num) + 1) * self.task_num
            else:
                adjusted_r = raw_r

            lora_alpha = adjusted_r * 2

            lora_config = DiscoMOELoraConfig(
                target_modules=target_modules,
                r=adjusted_r,
                lora_alpha=lora_alpha,
                lora_dropout=float(getattr(self.config, 'lora_dropout', 0.05)),
                expert_num=self.task_num,
                cur_task=int(getattr(self.config, 'cur_task', 0)),
                task_type="CAUSAL_LM_DisCo",
                exclude_module_path_segments=self.peft_exclude_module_path_segments,
            )

            _base_model = getattr(model, '_base_model', None)
            if _base_model is not None:
                peft_model = get_peft_model(_base_model, lora_config)
                object.__setattr__(model, '_base_model', peft_model)
            else:
                peft_model = get_peft_model(model, lora_config)

            if hasattr(peft_model, 'print_trainable_parameters'):
                peft_model.print_trainable_parameters()
        except ImportError as e:
            raise RuntimeError("DiscoMOELoraConfig not available") from e
        except Exception as e:
            raise RuntimeError("Disco LoRA setup failed") from e

    def _find_target_modules(self, model) -> List[str]:
        return collect_peft_target_linear_suffixes(model, self.config)

    def on_input_prep(self, model, args, kwargs, context: CLContext):
        images = kwargs.get('images', None)
        input_ids = args[0] if args else None

        if self._in_eval_mode(model, context):
            batch_size = 1
            if input_ids is not None and hasattr(input_ids, "shape"):
                batch_size = int(input_ids.shape[0])
            elif images is not None and hasattr(images, "shape"):
                batch_size = int(images.shape[0])
            if self._apply_oracle_routing(model, context, batch_size=batch_size):
                return

        clip_tokenizer, text_tower = self._resolve_clip_components(model)
        if clip_tokenizer is None or text_tower is None:
            return

        if images is None:
            if model.training:
                task_id = int(context.task_id or 0)
                self._set_lora_id_on_layers(model, task_id)
            else:
                self._text_only_routing(model, input_ids, clip_tokenizer, text_tower, context=context)
            return

        image_feat, text_feat = self._extract_clip_features(
            model, images, input_ids, clip_tokenizer, text_tower
        )

        if model.training:
            self._update_prototypes(image_feat, text_feat, context.task_id)
            self._set_lora_id_on_layers(model, context.task_id or 0)
        else:
            cos_sim_list = self._compute_soft_routing(image_feat, text_feat)
            self._propagate_mask_signal(model, cos_sim_list)

    def _resolve_clip_components(self, model):
        clip_tokenizer = getattr(model, 'clip_tokenizer', None)
        text_tower = getattr(model, 'text_tower', None)

        _base_model = getattr(model, '_base_model', None)
        if _base_model is not None:
            if clip_tokenizer is None:
                clip_tokenizer = getattr(_base_model, 'clip_tokenizer', None)
            if text_tower is None:
                text_tower = getattr(_base_model, 'text_tower', None)
        if _base_model is not None and (clip_tokenizer is None or text_tower is None):
            if hasattr(_base_model, 'base_model'):
                if clip_tokenizer is None:
                    clip_tokenizer = getattr(_base_model.base_model, 'clip_tokenizer', None)
                if text_tower is None:
                    text_tower = getattr(_base_model.base_model, 'text_tower', None)
        return clip_tokenizer, text_tower

    def _extract_clip_features(self, model, images, input_ids, clip_tokenizer, text_tower):
        device = images.device

        try:
            image_guide_features = extract_routing_image_features(model, images)
        except RuntimeError:
            image_guide_features = torch.zeros(images.shape[0], self.feature_dim, device=device)

        if input_ids is not None and clip_tokenizer is not None:
            main_tokenizer = getattr(model, 'tokenizer', None)
            if main_tokenizer is None:
                _base_model = getattr(model, '_base_model', None)
                if _base_model is not None:
                    main_tokenizer = getattr(_base_model, 'tokenizer', None)

            if main_tokenizer is not None:
                input_pad = np.where(
                    input_ids.cpu().detach().numpy() != -200,
                    input_ids.cpu().detach().numpy(),
                    main_tokenizer.pad_token_id,
                )
                decoded_inputs = main_tokenizer.batch_decode(input_pad, skip_special_tokens=True)
            else:
                input_pad = np.where(
                    input_ids.cpu().detach().numpy() != -200,
                    input_ids.cpu().detach().numpy(),
                    clip_tokenizer.pad_token_id,
                )
                decoded_inputs = clip_tokenizer.batch_decode(input_pad, skip_special_tokens=True)

            decoded_hidden = ['\n'.join(d.split('\n')[1:]) for d in decoded_inputs]
            decoded_clip = [d.split(' ASSISTANT')[0] for d in decoded_hidden]

            clip_inputs = clip_tokenizer(
                decoded_clip, padding="longest", max_length=77, truncation=True, return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                text_guide_features = text_tower(clip_inputs)
                if isinstance(text_guide_features, tuple):
                    text_guide_features = text_guide_features[0]
        else:
            text_guide_features = torch.zeros(1, self.feature_dim, device=device)

        if text_guide_features.dim() == 1:
            text_guide_features = text_guide_features.unsqueeze(0)

        return image_guide_features, text_guide_features

    def _update_prototypes(self, image_feat, text_feat, task_id):
        if task_id is None or task_id >= self.task_num:
            return
        batch_size = image_feat.shape[0]
        if batch_size == 0:
            return

        task_idx = int(task_id)
        with torch.no_grad():
            if self._feature_router_enabled():
                if self._image_router is not None:
                    self._image_router.update(image_feat, task_idx)
                if self._text_router is not None:
                    self._text_router.update(text_feat, task_idx)
            if self._stage1_module_enabled() and self._stage1_router is not None:
                use_text = self._as_bool(getattr(self.config, "ddas_use_text", True))
                router_input = (
                    self._concat_modal_features(image_feat, text_feat)
                    if use_text
                    else image_feat
                )
                self._stage1_router.update(router_input, task_idx)
            self._append_hc_text_features(text_feat, task_idx)
            self._ensure_prototype_state_fp32()

            old_img_anchor = self.image_anchors[task_idx].data.float()
            old_img_count = self.image_boundary[task_idx].data.float()
            image_sum = old_img_anchor * old_img_count + image_feat.detach().float().sum(dim=0)
            new_img_count = old_img_count + float(batch_size)
            self._assign_param_data(self.image_anchors[task_idx], image_sum / new_img_count)
            self._assign_param_data(self.image_boundary[task_idx], new_img_count)

            old_txt_anchor = self.text_anchors[task_idx].data.float()
            old_txt_count = self.text_boundary[task_idx].data.float()
            text_sum = old_txt_anchor * old_txt_count + text_feat.detach().float().sum(dim=0)
            new_txt_count = old_txt_count + float(batch_size)
            self._assign_param_data(self.text_anchors[task_idx], text_sum / new_txt_count)
            self._assign_param_data(self.text_boundary[task_idx], new_txt_count)

    def _append_hc_text_features(self, text_feat: torch.Tensor, task_id: int) -> None:
        if not self.disco_hc_prototypes:
            return
        tid = int(task_id)
        if tid < 0 or tid >= self.task_num:
            return
        stored = sum(int(x.shape[0]) for x in self._hc_text_features.get(tid, []))
        remaining = max(0, int(self.disco_hc_max_samples) - stored)
        if remaining <= 0:
            return
        chunk = text_feat.detach().to(device="cpu", dtype=torch.float32)
        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)
        if int(chunk.shape[0]) > remaining:
            chunk = chunk[:remaining]
        if chunk.numel() == 0:
            return
        self._hc_text_features.setdefault(tid, []).append(chunk.contiguous())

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

    @staticmethod
    def _centroids_from_labels(features: torch.Tensor, labels: np.ndarray, k: int) -> torch.Tensor:
        labels_t = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        out: list[torch.Tensor] = []
        for cid in range(int(k)):
            mask = labels_t == cid
            if bool(mask.any()):
                out.append(features[mask].mean(dim=0))
        if not out:
            return features[:1].contiguous()
        return torch.stack(out, dim=0).to(dtype=torch.float32).contiguous()

    def _cluster_feature_tensor(self, features: torch.Tensor, target_k: int) -> torch.Tensor:
        feats = features.detach().to(device="cpu", dtype=torch.float32)
        if feats.dim() == 1:
            feats = feats.unsqueeze(0)
        if feats.numel() == 0:
            raise ValueError("_cluster_feature_tensor received empty features")
        n = int(feats.shape[0])
        k = max(1, min(int(target_k), n))
        if n <= k:
            return feats.contiguous()

        x = F.normalize(feats, dim=1).numpy()
        try:
            if n <= int(self.disco_hc_agglomerative_limit):
                labels = self._agglomerative_labels(x, k)
                return self._centroids_from_labels(feats, labels, k)

            from sklearn.cluster import MiniBatchKMeans

            micro_k = min(n, max(k, int(self.disco_hc_microclusters)))
            km = MiniBatchKMeans(
                n_clusters=micro_k,
                batch_size=min(2048, n),
                n_init=3,
                random_state=20260629,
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

            out: list[torch.Tensor] = []
            centers_t = torch.from_numpy(micro_centers)
            counts_t = torch.from_numpy(micro_counts.astype(np.float32)).unsqueeze(1)
            for cid in range(int(labels.max()) + 1):
                mask = labels == cid
                if not np.any(mask):
                    continue
                vals = centers_t[mask]
                weights = counts_t[mask]
                out.append((vals * weights).sum(dim=0) / weights.sum().clamp_min(1e-6))
            if out:
                return torch.stack(out, dim=0).to(dtype=torch.float32).contiguous()
        except Exception as exc:
            print(f"[disco_hc] clustering fallback: {type(exc).__name__}: {exc}", flush=True)

        step = max(1, math.floor(n / k))
        idx = torch.arange(0, n, step, dtype=torch.long)[:k]
        return feats.index_select(0, idx).contiguous()

    def finalize_task_prototypes(self, task_id: int) -> None:
        if self._feature_router_enabled():
            if self._image_router is not None:
                self._image_router.finalize_task(int(task_id))
            if self._text_router is not None:
                self._text_router.finalize_task(int(task_id))
        if self._stage1_module_enabled() and self._stage1_router is not None:
            self._stage1_router.finalize_task(int(task_id))
        if not self.disco_hc_prototypes:
            return
        tid = int(task_id)
        if tid in self._hc_finalized_tasks:
            return
        chunks = self._hc_text_features.pop(tid, None)
        if not chunks:
            return
        text_features = torch.cat(chunks, dim=0)
        text_proto = self._cluster_feature_tensor(text_features, int(self.disco_hc_num_prototypes))
        self._hc_text_anchors[tid] = text_proto.detach().cpu().contiguous()
        # Keep the legacy single-anchor state as the mean for base DISCO evaluation.
        if self.text_anchors is not None and 0 <= tid < len(self.text_anchors):
            mean = text_proto.mean(dim=0, keepdim=True)
            self._assign_param_data(self.text_anchors[tid], mean)
        if self.text_boundary is not None and 0 <= tid < len(self.text_boundary):
            self._assign_param_data(
                self.text_boundary[tid],
                torch.tensor([text_features.shape[0]], dtype=torch.float32),
            )
        self._hc_finalized_tasks.add(tid)
        print(
            f"[disco_hc] task {tid}: finalized text prototypes={int(text_proto.shape[0])}",
            flush=True,
        )

    def _compute_text_cosine_scores(self, text_feat: torch.Tensor) -> torch.Tensor:
        device = text_feat.device
        # PureLoRA's base router computes the maximum cosine over the
        # batch (and prototype set), rather than first averaging features.
        # Keep this branch byte-for-byte equivalent for the stage-1 control;
        # native DISCO routing retains its historical mean-feature rule.
        if self.disco_router == "purelora_stage1":
            text_values = text_feat.float()
            scores: list[torch.Tensor] = []
            for tid in range(self.task_num):
                proto = self.text_anchors[tid].to(
                    device=device, dtype=torch.float32
                )
                if proto.dim() == 1:
                    proto = proto.unsqueeze(0)
                sim = F.cosine_similarity(
                    text_values.unsqueeze(1),
                    proto.unsqueeze(0),
                    dim=-1,
                ).max()
                scores.append(sim)
            return torch.stack(scores, dim=0)[: self.task_num]
        text_feat_mean = text_feat.float().mean(dim=0, keepdim=True)
        scores: list[torch.Tensor] = []
        for tid in range(self.task_num):
            if self.disco_hc_prototypes and tid in self._hc_text_anchors:
                proto = self._hc_text_anchors[tid].to(device=device, dtype=torch.float32)
                if proto.dim() == 1:
                    proto = proto.unsqueeze(0)
                sim = F.cosine_similarity(proto, text_feat_mean.expand(proto.shape[0], -1), dim=1).max()
            else:
                proto = self.text_anchors[tid].to(device=device, dtype=torch.float32)
                if proto.dim() == 1:
                    proto = proto.unsqueeze(0)
                sim = F.cosine_similarity(proto, text_feat_mean, dim=1).mean()
            scores.append(sim)
        return torch.stack(scores, dim=0)[: self.task_num]

    def _compute_image_cosine_scores(self, image_feat: torch.Tensor) -> torch.Tensor:
        device = image_feat.device
        if self.disco_router == "purelora_stage1":
            image_values = image_feat.float()
            scores: list[torch.Tensor] = []
            for tid in range(self.task_num):
                proto = self.image_anchors[tid].to(
                    device=device, dtype=torch.float32
                )
                if proto.dim() == 1:
                    proto = proto.unsqueeze(0)
                sim = F.cosine_similarity(
                    image_values.unsqueeze(1),
                    proto.unsqueeze(0),
                    dim=-1,
                ).max()
                scores.append(sim)
            return torch.stack(scores, dim=0)[: self.task_num]
        image_feat_mean = image_feat.float().mean(dim=0, keepdim=True)
        scores: list[torch.Tensor] = []
        for tid in range(self.task_num):
            proto = self.image_anchors[tid].to(device=device, dtype=torch.float32)
            if proto.dim() == 1:
                proto = proto.unsqueeze(0)
            sim = F.cosine_similarity(proto, image_feat_mean, dim=1).mean()
            scores.append(sim)
        return torch.stack(scores, dim=0)[: self.task_num]

    def _compute_soft_routing(self, image_feat, text_feat):
        if self.disco_router == "purelora_stage1":
            if image_feat is None and text_feat is None:
                return self._one_hot_mask_signal(0)
            image_sim = (
                self._compute_image_cosine_scores(image_feat)
                if image_feat is not None and self.disco_router_image_weight > 0.0
                else None
            )
            text_sim = (
                self._compute_text_cosine_scores(text_feat)
                if text_feat is not None and self.disco_router_text_weight > 0.0
                else None
            )
            if image_sim is not None and text_sim is not None:
                text_sim = text_sim.to(device=image_sim.device)
                active = self.disco_router_image_weight + self.disco_router_text_weight
                fused = (
                    self.disco_router_image_weight * image_sim
                    + self.disco_router_text_weight * text_sim
                ) / max(active, 1e-8)
            elif image_sim is not None:
                fused = image_sim
            elif text_sim is not None:
                fused = text_sim
            else:
                return self._one_hot_mask_signal(0)
            # Exact PureLoRA base rule: softmax(average cosine similarity * 28).
            scale = 1.0 / max(self.disco_router_temperature, 1e-8)
            return F.softmax(fused * scale, dim=0).tolist()
        if self._stage1_module_enabled():
            return self._compute_stage1_module_routing(image_feat, text_feat)
        if self._feature_router_enabled():
            return self._compute_classifier_routing(image_feat, text_feat)

        image_sim = (
            self._compute_image_cosine_scores(image_feat)
            if self.disco_router_use_image and image_feat is not None
            else None
        )
        text_sim = (
            self._compute_text_cosine_scores(text_feat)
            if text_feat is not None
            else None
        )
        if image_sim is not None and text_sim is not None and self.disco_router_fusion == "logit":
            active = (
                float(self.disco_router_image_weight)
                + float(self.disco_router_text_weight)
            )
            cos_sim = (
                float(self.disco_router_image_weight) * image_sim
                + float(self.disco_router_text_weight) * text_sim
            ) / max(active, 1e-8)
            temperature = self.disco_router_temperature
        elif image_sim is not None and text_sim is not None:
            image_mix = F.softmax(image_sim / self.disco_router_temperature, dim=0)
            text_mix = F.softmax(text_sim / self.disco_router_temperature, dim=0)
            mix = (
                float(self.disco_router_image_weight) * image_mix
                + float(self.disco_router_text_weight) * text_mix
            )
            return (mix / mix.sum().clamp_min(1e-8)).tolist()
        else:
            cos_sim = text_sim if text_sim is not None else image_sim
            temperature = self.disco_router_temperature
        if cos_sim is None:
            return self._one_hot_mask_signal(0)

        cos_sim_softmax = F.softmax(cos_sim / temperature, dim=0)

        return cos_sim_softmax.tolist()

    def _predict_routed_task_id(self, image_feat, text_feat) -> int:
        if self._stage1_module_enabled():
            return self._predict_from_mask_signal(
                self._compute_stage1_module_routing(image_feat, text_feat)
            )
        if self._feature_router_enabled():
            return self._predict_from_mask_signal(self._compute_classifier_routing(image_feat, text_feat))
        cos_sim = self._compute_text_cosine_scores(text_feat)
        return int(torch.argmax(cos_sim).item())

    def _router_logits_to_weights(self, logits: torch.Tensor) -> torch.Tensor:
        scores = logits.detach().float().reshape(-1)
        if scores.numel() < self.task_num:
            scores = F.pad(scores, (0, self.task_num - scores.numel()), value=-1e9)
        scores = scores[: self.task_num]
        valid = torch.isfinite(scores) & (scores > -1e8)
        out = torch.zeros(self.task_num, dtype=torch.float32)
        if not bool(valid.any()):
            return out
        if int(valid.sum().item()) == 1:
            out[int(torch.nonzero(valid, as_tuple=False)[0].item())] = 1.0
            return out
        masked = scores.clone()
        masked[~valid] = -torch.inf
        temp = max(float(self.disco_router_temperature), 1e-8)
        return F.softmax(masked / temp, dim=0).to(dtype=torch.float32)

    def _compute_classifier_routing(self, image_feat, text_feat) -> list[float]:
        image_weights = torch.zeros(self.task_num, dtype=torch.float32)
        text_weights = torch.zeros(self.task_num, dtype=torch.float32)

        if (
            self.disco_router_use_image
            and abs(float(self.disco_router_image_weight)) > 0.0
            and self._image_router is not None
            and image_feat is not None
        ):
            image_weights = self._router_logits_to_weights(self._image_router.logits(image_feat))
        if self._text_router is not None and text_feat is not None:
            text_weights = self._router_logits_to_weights(self._text_router.logits(text_feat))

        mix = (
            float(self.disco_router_image_weight) * image_weights
            + float(self.disco_router_text_weight) * text_weights
        )
        if float(mix.sum().item()) <= 0.0:
            mix = text_weights if float(text_weights.sum().item()) > 0.0 else image_weights
        if self.disco_router_normalize_mixture and float(mix.sum().item()) > 0.0:
            mix = mix / mix.sum().clamp_min(1e-8)

        values = [float(v) for v in mix[: self.task_num].tolist()]
        self._last_classifier_routing = {
            "disco_router": self.disco_router,
            "disco_router_use_image": bool(self.disco_router_use_image),
            "disco_router_image_weight": float(self.disco_router_image_weight),
            "disco_router_text_weight": float(self.disco_router_text_weight),
            "disco_router_normalize_mixture": bool(self.disco_router_normalize_mixture),
            "image_mask_signal": [float(v) for v in image_weights[: self.task_num].tolist()],
            "text_mask_signal": [float(v) for v in text_weights[: self.task_num].tolist()],
        }
        return values

    @staticmethod
    def _in_eval_mode(model, context: Optional[CLContext] = None) -> bool:
        if context is not None and context.is_training is not None:
            return not bool(context.is_training)
        return not bool(getattr(model, "training", True))

    def _record_routing_match(
        self,
        predicted_task_id: int,
        ground_truth_task_id: int,
        batch_size: int = 1,
        mask_signal=None,
    ) -> None:
        if ground_truth_task_id is None or ground_truth_task_id < 0:
            return
        n = max(int(batch_size), 1)
        self._routing_match_total += n
        values = self._normalize_mask_signal(mask_signal)
        if not any(values):
            values = self._one_hot_mask_signal(predicted_task_id)
        if len(self._routing_mask_sum) < self.task_num:
            self._routing_mask_sum.extend([0.0] * (self.task_num - len(self._routing_mask_sum)))
        for i, value in enumerate(values[: self.task_num]):
            self._routing_mask_sum[i] += float(value) * n
        if int(predicted_task_id) == int(ground_truth_task_id):
            self._routing_match_correct += n

    def _normalize_mask_signal(self, mask_signal) -> list[float]:
        values = [float(v) for v in (mask_signal or [])]
        if len(values) < self.task_num:
            values.extend([0.0] * (self.task_num - len(values)))
        return values[: self.task_num]

    def _predict_from_mask_signal(self, mask_signal) -> int:
        values = self._normalize_mask_signal(mask_signal)
        if not values:
            return 0
        return max(range(len(values)), key=lambda i: values[i])

    def _one_hot_mask_signal(self, task_id: int) -> list[float]:
        task_id = int(task_id)
        mask_signal = [0.0] * self.task_num
        if 0 <= task_id < self.task_num:
            mask_signal[task_id] = 1.0
        return mask_signal

    def _propagate_mask_signal(self, model, cos_sim_list):
        cos_sim_list = self._normalize_mask_signal(cos_sim_list)
        for module in model.modules():
            if hasattr(module, "mask_signal"):
                module.mask_signal = cos_sim_list
        return cos_sim_list

    def _set_lora_id_on_layers(self, model, task_id):
        task_id = int(task_id)
        mask_signal = self._one_hot_mask_signal(task_id)
        for module in model.modules():
            if hasattr(module, "lora_id"):
                module.lora_id = task_id
            if hasattr(module, "mask_signal"):
                module.mask_signal = mask_signal
        return mask_signal

    def _resolve_eval_task_id(self, model, context: CLContext | None) -> int | None:
        gt_task = getattr(context, "task_id", None) if context is not None else None
        if gt_task is None:
            gt_task = getattr(model, "current_task_id", None)
        if gt_task is None:
            gt_task = self._routing_eval_task_id
        if gt_task is None:
            return None
        try:
            return int(gt_task)
        except Exception:
            return None

    def _apply_oracle_routing(
        self,
        model,
        context: CLContext | None,
        *,
        batch_size: int = 1,
    ) -> bool:
        if not self.oracle_expert_routing or not self._in_eval_mode(model, context):
            return False
        task_id = self._resolve_eval_task_id(model, context)
        if task_id is None or task_id < 0 or task_id >= self.task_num:
            return False
        mask_signal = self._set_lora_id_on_layers(model, task_id)
        predicted = self._predict_from_mask_signal(mask_signal)
        self._capture_eval_routing(
            cos_sim_list=None,
            hard_expert_id=task_id,
            predicted_task_id=predicted,
            eval_task_id=task_id,
        )
        self._record_routing_match(
            predicted,
            task_id,
            batch_size=max(int(batch_size), 1),
            mask_signal=mask_signal,
        )
        return True

    def _text_only_routing(self, model, input_ids, clip_tokenizer, text_tower, context: CLContext | None = None):
        if input_ids is None or input_ids.shape[1] <= 1:
            return
        batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
        if self._apply_oracle_routing(model, context, batch_size=batch_size):
            return

        device = next(model.parameters()).device
        input_pad = np.where(
            input_ids.cpu().detach().numpy() != -200,
            input_ids.cpu().detach().numpy(),
            clip_tokenizer.pad_token_id,
        )
        decoded_inputs = clip_tokenizer.batch_decode(input_pad, skip_special_tokens=True)
        decoded_hidden = ['\n'.join(d.split('\n')[1:]) for d in decoded_inputs]
        decoded_clip = [d.split(' ASSISTANT')[0] for d in decoded_hidden]

        clip_inputs = clip_tokenizer(
            decoded_clip, padding="longest", max_length=77, truncation=True, return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            text_feat = text_tower(clip_inputs)
        if text_feat.dim() == 1:
            text_feat = text_feat.unsqueeze(0)

        sim_list = self._propagate_mask_signal(model, self._compute_soft_routing(None, text_feat))
        if self._in_eval_mode(model, context):
            predicted = self._predict_from_mask_signal(sim_list)
            gt_task = getattr(context, "task_id", None) if context is not None else None
            if gt_task is None:
                gt_task = getattr(model, "current_task_id", None)
            self._capture_eval_routing(
                cos_sim_list=sim_list,
                hard_expert_id=None,
                predicted_task_id=predicted,
                eval_task_id=int(gt_task) if gt_task is not None else None,
            )
            if gt_task is not None:
                batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
                self._record_routing_match(
                    predicted,
                    int(gt_task),
                    batch_size=batch_size,
                    mask_signal=sim_list,
                )

    def on_forward_start(self, model, context: CLContext):
        pass

    def on_forward_end(self, model, outputs, context: CLContext):
        return outputs

    def on_task_end(self, model, context: CLContext, task_id: int):
        self.finalize_task_prototypes(int(task_id))

    def get_inference_config(self) -> Dict:
        return {
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "routing_temperature": self.routing_temperature,
            "disco_router": self.disco_router,
            "disco_router_temperature": self.disco_router_temperature,
            "disco_router_use_image": self.disco_router_use_image,
            "disco_router_image_weight": self.disco_router_image_weight,
            "disco_router_text_weight": self.disco_router_text_weight,
            "disco_router_fusion": self.disco_router_fusion,
            "purelora_stage1_state_path": self.purelora_stage1_state_path,
            "purelora_stage1_loaded": bool(self._purelora_stage1_loaded),
        }

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        os.makedirs(output_dir, exist_ok=True)

        task_id = int(getattr(self.config, "cur_task", 0))
        self.finalize_task_prototypes(task_id)
        self.write_training_lora_report(
            task_id=task_id,
            task_num=self.task_num,
            output_dir=output_dir,
        )

        state = {}
        if self.image_anchors is not None:
            state['image_anchors'] = [p.detach().float().cpu().clone() for p in self.image_anchors]
        if self.text_anchors is not None:
            state['text_anchors'] = [p.detach().float().cpu().clone() for p in self.text_anchors]
        if self.image_boundary is not None:
            state['image_boundary'] = [p.detach().float().cpu().clone() for p in self.image_boundary]
        if self.text_boundary is not None:
            state['text_boundary'] = [p.detach().float().cpu().clone() for p in self.text_boundary]
        if self.disco_hc_prototypes:
            state["text_hc_anchors"] = [
                self._hc_text_anchors.get(i, torch.empty(0, self.feature_dim)).detach().float().cpu().clone()
                for i in range(self.task_num)
            ]
        if self._feature_router_enabled():
            state["disco_router"] = self.disco_router
            state["disco_router_use_image"] = bool(self.disco_router_use_image)
            state["disco_router_image_weight"] = float(self.disco_router_image_weight)
            state["disco_router_text_weight"] = float(self.disco_router_text_weight)
            state["disco_router_normalize_mixture"] = bool(self.disco_router_normalize_mixture)
            state["disco_router_state"] = {
                "image": self._image_router.state_dict() if self._image_router is not None else None,
                "text": self._text_router.state_dict() if self._text_router is not None else None,
            }
        elif self._stage1_module_enabled() and self._stage1_router is not None:
            state["disco_router"] = self.disco_router
            state["disco_router_temperature"] = float(self.disco_router_temperature)
            state["disco_router_normalize_mixture"] = bool(self.disco_router_normalize_mixture)
            state["disco_router_state"] = {
                "module": self._stage1_router.state_dict(),
            }

        state["task_num"] = self.task_num
        state["expert_num"] = self.task_num

        if state:
            save_path = os.path.join(output_dir, 'disco_state.pt')
            torch.save(state, save_path)
            return True
        return False

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        load_path = os.path.join(load_dir, 'disco_state.pt')
        if not os.path.exists(load_path):
            return False

        state = torch.load(load_path, map_location='cpu')

        if 'image_anchors' in state and self.image_anchors is not None:
            for i, p in enumerate(state['image_anchors']):
                if i < len(self.image_anchors):
                    self._assign_param_data(self.image_anchors[i], p)
        if 'text_anchors' in state and self.text_anchors is not None:
            for i, p in enumerate(state['text_anchors']):
                if i < len(self.text_anchors):
                    self._assign_param_data(self.text_anchors[i], p)
        if 'image_boundary' in state and self.image_boundary is not None:
            for i, p in enumerate(state['image_boundary']):
                if i < len(self.image_boundary):
                    self._assign_param_data(self.image_boundary[i], p)
        if 'text_boundary' in state and self.text_boundary is not None:
            for i, p in enumerate(state['text_boundary']):
                if i < len(self.text_boundary):
                    self._assign_param_data(self.text_boundary[i], p)
        if self.disco_hc_prototypes and 'text_hc_anchors' in state:
            self._hc_text_anchors = {}
            for i, p in enumerate(state['text_hc_anchors']):
                if i < self.task_num and isinstance(p, torch.Tensor) and p.numel() > 0:
                    self._hc_text_anchors[i] = p.detach().cpu().to(dtype=torch.float32).contiguous()
        if self.disco_router == "purelora_stage1":
            self._load_purelora_stage1_anchors()
        router_state = state.get("disco_router_state")
        if self._feature_router_enabled() and isinstance(router_state, dict):
            image_state = router_state.get("image")
            text_state = router_state.get("text")
            if self._image_router is not None and isinstance(image_state, dict):
                self._image_router.load_state_dict(image_state)
            if self._text_router is not None and isinstance(text_state, dict):
                self._text_router.load_state_dict(text_state)
        elif self._feature_router_enabled():
            print(
                f"[{self._disco_method_label()}] warning: checkpoint has no "
                "disco_router_state; classifier routing statistics are empty.",
                flush=True,
            )
        elif self._stage1_module_enabled():
            if isinstance(router_state, dict) and self._stage1_router is not None:
                module_state = router_state.get("module", router_state)
                if isinstance(module_state, dict):
                    self._stage1_router.load_state_dict(module_state)
            else:
                print(
                    f"[{self._disco_method_label()}] warning: checkpoint has no "
                    "disco_router_state.module for DDAS.",
                    flush=True,
                )

        self._ensure_prototype_state_fp32()

        if model is not None:
            if self.image_anchors is not None:
                object.__setattr__(model, 'image_anchors', self.image_anchors)
            if self.text_anchors is not None:
                object.__setattr__(model, 'text_anchors', self.text_anchors)
            if self.image_boundary is not None:
                object.__setattr__(model, 'image_boundary', self.image_boundary)
            if self.text_boundary is not None:
                object.__setattr__(model, 'text_boundary', self.text_boundary)

        return True

    def pre_generate_hook(self, model, input_ids, images, context) -> bool:
        gt_task = getattr(context, "task_id", None) if context is not None else None
        if gt_task is None:
            gt_task = getattr(model, "current_task_id", None)

        batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
        if self._apply_oracle_routing(model, context, batch_size=batch_size):
            return True

        if images is None:
            if (
                self._feature_router_enabled()
                or self._stage1_module_enabled()
                or self.disco_router == "purelora_stage1"
            ) and input_ids is not None:
                clip_tokenizer, text_tower = self._resolve_clip_components(model)
                if clip_tokenizer is not None and text_tower is not None:
                    self._text_only_routing(
                        model,
                        input_ids,
                        clip_tokenizer,
                        text_tower,
                        context=context,
                    )
                    return True
            task_id = int(gt_task or 0)
            mask_signal = self._set_lora_id_on_layers(model, task_id)
            if self._in_eval_mode(model, context):
                predicted = self._predict_from_mask_signal(mask_signal)
                self._capture_eval_routing(
                    cos_sim_list=None,
                    hard_expert_id=task_id,
                    predicted_task_id=predicted,
                    eval_task_id=int(gt_task) if gt_task is not None else None,
                )
                if gt_task is not None:
                    batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
                    self._record_routing_match(
                        predicted,
                        int(gt_task),
                        batch_size=batch_size,
                        mask_signal=mask_signal,
                    )
            return True

        clip_tokenizer, text_tower = self._resolve_clip_components(model)
        if clip_tokenizer is None or text_tower is None:
            mask_signal = self._set_lora_id_on_layers(model, 0)
            if self._in_eval_mode(model, context):
                predicted = self._predict_from_mask_signal(mask_signal)
                self._capture_eval_routing(
                    cos_sim_list=None,
                    hard_expert_id=0,
                    predicted_task_id=predicted,
                    eval_task_id=int(gt_task) if gt_task is not None else None,
                )
                if gt_task is not None:
                    batch_size = int(input_ids.shape[0]) if input_ids is not None and hasattr(input_ids, "shape") else 1
                    self._record_routing_match(
                        predicted,
                        int(gt_task),
                        batch_size=batch_size,
                        mask_signal=mask_signal,
                    )
            return True

        image_feat, text_feat = self._extract_clip_features(
            model, images, input_ids, clip_tokenizer, text_tower
        )
        cos_sim_list = self._propagate_mask_signal(model, self._compute_soft_routing(image_feat, text_feat))
        predicted = self._predict_from_mask_signal(cos_sim_list)
        if self._in_eval_mode(model, context):
            self._capture_eval_routing(
                cos_sim_list=cos_sim_list,
                hard_expert_id=None,
                predicted_task_id=predicted,
                eval_task_id=int(gt_task) if gt_task is not None else None,
            )
            if gt_task is not None:
                batch_size = int(image_feat.shape[0]) if hasattr(image_feat, "shape") else 1
                self._record_routing_match(
                    predicted,
                    int(gt_task),
                    batch_size=batch_size,
                    mask_signal=cos_sim_list,
                )
        return True
