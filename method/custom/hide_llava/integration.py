from config.backbone.registry import get_routing_feature_dim
from method.base.routing_utils import extract_routing_image_features
from method.base.integration import CLIntegration
from method.base.context import CLContext
from method.base.hooks import HookManager
from method.factory import CLMethodFactory
from method.base.peft_extension import register_peft_extension
from method.custom.disco.router_classifiers import (
    HCSOINNRoutingClassifier,
    RanPACRoutingClassifier,
)
from method.custom.purelora.routers.ddas import DDASRoutingClassifier
from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
import torch
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import os
import math


_PEFT_EXT_REGISTERED = False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def ensure_peft_extension_registered() -> None:
    global _PEFT_EXT_REGISTERED
    if _PEFT_EXT_REGISTERED:
        return

    from PEFT.peft_model import PeftModelForCausalLMLORAMOE
    from PEFT.tuners.custom.hidellava import HiDeMOELoraConfig, HiDeMOELoraModel

    register_peft_extension(
        peft_type="MOE_LORA_HiDe",
        config_cls=HiDeMOELoraConfig,
        tuner_model_cls=HiDeMOELoraModel,
        task_type="CAUSAL_LM_HiDe",
        task_peft_model_cls=PeftModelForCausalLMLORAMOE,
    )
    _PEFT_EXT_REGISTERED = True


@CLMethodFactory.register("hide_llava", "hide")
class Hide_llavaIntegration(CLIntegration):

    def __init__(self, config: Any):
        super().__init__(config)
        self.hook_manager = HookManager()

        self.task_num = int(getattr(config, "task_num", getattr(config, "expert_num", 8)))
        self.cur_task = int(getattr(config, "cur_task", 0))
        self._active_task_id: Optional[int] = None
        self._generation_routing_active = False
        self.feature_dim = int(get_routing_feature_dim(getattr(config, "backbone", None)))

        self.image_anchors: Optional[torch.nn.ParameterList] = None
        self.text_anchors: Optional[torch.nn.ParameterList] = None
        self.image_boundary: Optional[torch.nn.ParameterList] = None
        self.text_boundary: Optional[torch.nn.ParameterList] = None

        self._last_predicted_task_id: Optional[int] = None
        self.oracle_expert_routing: bool = _as_bool(getattr(config, "oracle_expert_routing", False))
        forced = os.environ.get("PRISM_FORCE_EXPERT_ID", "").strip()
        self.force_expert_id: Optional[int] = int(forced) if forced else None
        if self.force_expert_id is not None and not 0 <= self.force_expert_id < self.task_num:
            raise ValueError(
                f"PRISM_FORCE_EXPERT_ID={self.force_expert_id} outside [0, {self.task_num - 1}]"
            )
        self.hide_hc_prototypes: bool = _as_bool(
            getattr(config, "hide_hc_prototypes", getattr(config, "same_hc_prototypes", False))
        )
        self.hide_router: str = str(getattr(config, "hide_router", "prototype") or "prototype").strip().lower()
        if self.hide_router in {"base", "ncm", "cosine"}:
            self.hide_router = "prototype"
        self.hide_router_temperature: float = float(getattr(config, "hide_router_temperature", 0.03))
        self.hide_router_image_weight: float = float(getattr(config, "hide_router_image_weight", 0.5))
        self.hide_router_text_weight: float = float(getattr(config, "hide_router_text_weight", 0.5))
        self.hide_router_fusion: str = str(getattr(config, "hide_router_fusion", "logit") or "logit").strip().lower()
        if self.hide_router_fusion not in {"logit", "prob"}:
            self.hide_router_fusion = "logit"
        # Softmax scale for top-layer expert mixture (SAME/PureLoRA default: 28).
        # Equivalent temperature ≈ 1/28 when using softmax(sim / T).
        self.mixture_logit_scale: float = float(
            getattr(config, "mixture_logit_scale", getattr(config, "routing_softmax_scale", 28.0))
        )
        # True (default): keep historical HiDe hard top routing (one-hot).
        # False: official soft expert_weight mixture on the top transformer block.
        self.top1_expert_routing: bool = _as_bool(getattr(config, "top1_expert_routing", True))
        self._last_expert_weights: Optional[List[float]] = None
        self._image_router = self._build_feature_router(modality="image")
        self._text_router = self._build_feature_router(modality="text")
        self._stage1_router = self._build_stage1_module_router()
        self._last_classifier_routing: Optional[Dict[str, Any]] = None
        self.hide_hc_num_prototypes: int = max(
            1,
            int(getattr(config, "hide_hc_num_prototypes", getattr(config, "same_hc_num_prototypes", 100))),
        )
        self.hide_hc_max_samples: int = max(
            self.hide_hc_num_prototypes,
            int(getattr(config, "hide_hc_max_samples", getattr(config, "same_hc_max_samples", 10000))),
        )
        self.hide_hc_agglomerative_limit: int = max(
            self.hide_hc_num_prototypes,
            int(
                getattr(
                    config,
                    "hide_hc_agglomerative_limit",
                    getattr(config, "same_hc_agglomerative_limit", 4000),
                )
            ),
        )
        self.hide_hc_microclusters: int = max(
            self.hide_hc_num_prototypes,
            int(
                getattr(
                    config,
                    "hide_hc_microclusters",
                    getattr(config, "same_hc_microclusters", self.hide_hc_num_prototypes * 10),
                )
            ),
        )
        self._hc_image_features: Dict[int, List[torch.Tensor]] = {}
        self._hc_text_features: Dict[int, List[torch.Tensor]] = {}
        self._hc_image_anchors: Dict[int, torch.Tensor] = {}
        self._hc_text_anchors: Dict[int, torch.Tensor] = {}
        self._hc_seen_samples: Dict[int, int] = {}
        self._hc_finalized_tasks: set[int] = set()
        self._routing_match_correct: int = 0
        self._routing_match_total: int = 0
        self._routing_mask_sum: List[float] = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id: Optional[int] = None
        self._last_routing_metadata: Optional[Dict[str, Any]] = None

    def _feature_router_enabled(self) -> bool:
        return self.hide_router in {"ranpac", "hcsoinn"}

    def _stage1_module_enabled(self) -> bool:
        return self.hide_router == "ddas"

    def _hide_method_label(self) -> str:
        if self.hide_router == "ranpac":
            return "hide_llava_ranpac"
        if self.hide_router == "hcsoinn":
            return "hide_llava_hcsoinn"
        if self.hide_router == "ddas":
            return "hide_llava_ddas"
        return "hide_llava_hc" if self.hide_hc_prototypes else "hide_llava"

    def _build_feature_router(self, *, modality: str):
        if not self._feature_router_enabled():
            return None
        if self.hide_router == "ranpac":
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
        seed = int(getattr(self.config, "hcsoinn_seed", 20260713))
        if modality == "image":
            seed += 17
        return HCSOINNRoutingClassifier(
            task_num=self.task_num,
            feature_dim=self.feature_dim,
            max_prototypes_per_class=int(getattr(self.config, "hcsoinn_max_proto_per_class", 500)),
            alpha=float(getattr(self.config, "hcsoinn_alpha", 0.5)),
            max_samples_per_task=int(getattr(self.config, "hcsoinn_max_samples", 10000)),
            agglomerative_limit=int(getattr(self.config, "hcsoinn_agglomerative_limit", 4000)),
            microclusters=int(getattr(self.config, "hcsoinn_microclusters", 5000)),
            linkage_method=str(getattr(self.config, "hcsoinn_linkage", "average")),
            distance_metric=str(getattr(self.config, "hcsoinn_distance", "cosine")),
            use_soinn_refinement=_as_bool(getattr(self.config, "hcsoinn_use_soinn_refinement", True)),
            soinn_ad=int(getattr(self.config, "hcsoinn_soinn_ad", 20)),
            soinn_lam=int(getattr(self.config, "hcsoinn_soinn_lam", 20)),
            soinn_threshold_scale=float(getattr(self.config, "hcsoinn_soinn_threshold_scale", 0.5)),
            soinn_max_iter=int(getattr(self.config, "hcsoinn_soinn_max_iter", 1)),
            soinn_max_degree_for_removal=int(
                getattr(self.config, "hcsoinn_soinn_max_degree_for_removal", 1)
            ),
            normalize_features=_as_bool(getattr(self.config, "hcsoinn_normalize_features", False)),
            seed=seed,
        )

    def _build_stage1_module_router(self) -> Optional[object]:
        if not self._stage1_module_enabled():
            return None
        use_text = _as_bool(getattr(self.config, "ddas_use_text", True))
        return DDASRoutingClassifier(
            task_num=self.task_num,
            feature_dim=self.feature_dim * 2 if use_text else self.feature_dim,
            code_dim=int(getattr(self.config, "ddas_code_dim", 128)),
            normalize_features=_as_bool(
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
            return torch.cat([torch.zeros_like(text_feat), text_feat], dim=-1)
        if text_feat is None:
            return torch.cat([image_feat, torch.zeros_like(image_feat)], dim=-1)
        if image_feat.device != text_feat.device:
            text_feat = text_feat.to(device=image_feat.device, dtype=image_feat.dtype)
        n = min(int(image_feat.shape[0]), int(text_feat.shape[0]))
        return torch.cat([image_feat[:n], text_feat[:n]], dim=-1)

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

        model.image_anchors = self.image_anchors
        model.text_anchors = self.text_anchors
        model.image_boundary = self.image_boundary
        model.text_boundary = self.text_boundary
        model.task_num = self.task_num

        self._setup_hide_lora(model)
        self.sync_hide_cur_task(model, self.cur_task)

        for name, param in model.named_parameters():
            if any(pattern in name for pattern in ['image_anchors', 'text_anchors', 'image_boundary', 'text_boundary']):
                param.requires_grad = False

    @staticmethod
    def _is_hide_lora_module(module: torch.nn.Module) -> bool:
        return module.__class__.__name__ in {
            "HiDeMOELoraLinear",
            "HiDeMOELoraLinear8bitLt",
            "HiDeMOELinearA",
            "HiDeMOELinearB",
        }

    def sync_hide_cur_task(self, model: torch.nn.Module, task_id: Optional[int] = None) -> Dict[str, int]:
        """Synchronize the active task into persistent HiDe PEFT modules.

        ``accel_train`` reuses one model across tasks, while HiDe layers snapshot
        ``cur_task`` when they are constructed.  Without this explicit update,
        every later task silently keeps training expert 0.
        """
        task_id = int(
            getattr(self.config, "cur_task", self.cur_task)
            if task_id is None
            else task_id
        )
        if not 0 <= task_id < self.task_num:
            raise ValueError(
                f"HiDe cur_task={task_id} outside [0, {self.task_num - 1}]"
            )

        self.cur_task = task_id
        self._active_task_id = task_id
        setattr(self.config, "cur_task", task_id)

        roots = [model]
        base = getattr(model, "_base_model", None)
        if base is not None:
            roots.append(base)
        for root in roots:
            peft_config = getattr(root, "peft_config", None)
            configs = (
                peft_config.values()
                if isinstance(peft_config, dict)
                else ([peft_config] if peft_config is not None else [])
            )
            for cfg in configs:
                if hasattr(cfg, "cur_task"):
                    cfg.cur_task = task_id
                if hasattr(cfg, "expert_num"):
                    cfg.expert_num = int(self.task_num)

        synced = 0
        linear_layers = 0
        for module in model.modules():
            if not self._is_hide_lora_module(module):
                continue
            module.cur_task = task_id
            synced += 1
            if module.__class__.__name__ in {
                "HiDeMOELoraLinear",
                "HiDeMOELoraLinear8bitLt",
            }:
                linear_layers += 1

        if linear_layers == 0:
            raise RuntimeError(
                f"HiDe task {task_id} synchronization found no HiDe LoRA linear layers"
            )
        stale = [
            int(getattr(module, "cur_task", -1))
            for module in model.modules()
            if self._is_hide_lora_module(module)
            and int(getattr(module, "cur_task", -1)) != task_id
        ]
        if stale:
            raise RuntimeError(
                f"HiDe task {task_id} synchronization left stale layer states: {stale[:8]}"
            )
        return {
            "task_id": task_id,
            "synced_modules": synced,
            "linear_layers": linear_layers,
        }

    def prepare_for_new_task(self, model: torch.nn.Module, task_id: int) -> Dict[str, int]:
        """Reset per-task state for persistent accelerated train/eval runners."""
        report = self.sync_hide_cur_task(model, int(task_id))
        self._last_predicted_task_id = None
        self._last_routing_metadata = None
        self._last_classifier_routing = None
        self._generation_routing_active = False
        for module in model.modules():
            if hasattr(module, "predicted_task_id"):
                module.predicted_task_id = -1
        if hasattr(model, "_last_predicted_task_id"):
            model._last_predicted_task_id = None
        return report

    def _setup_hide_lora(self, model):
        try:
            ensure_peft_extension_registered()
            from PEFT import HiDeMOELoraConfig, get_peft_model

            target_modules = self._find_target_modules(model)

            lora_config = HiDeMOELoraConfig(
                target_modules=target_modules,
                r=getattr(self.config, 'lora_r', 64),
                lora_alpha=getattr(self.config, 'lora_alpha', 128),
                lora_dropout=getattr(self.config, 'lora_dropout', 0.05),
                expert_num=self.task_num,
                cur_task=getattr(self.config, 'cur_task', 0),
                task_type="CAUSAL_LM",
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
            raise RuntimeError("HiDeMOELoraConfig not available") from e
        except Exception as e:
            raise RuntimeError("HiDe LoRA setup failed") from e

    def _find_target_modules(self, model) -> List[str]:
        return collect_peft_target_linear_suffixes(model, self.config)

    def on_input_prep(self, model, args, kwargs, context: CLContext):

        images = kwargs.get('images', None)
        input_ids = args[0] if args else None

        if model.training:
            context_task = getattr(context, "task_id", None)
            task_id = self.cur_task if context_task is None else int(context_task)
            if self._active_task_id != task_id:
                self.sync_hide_cur_task(model, task_id)
        else:
            cached_task_id = getattr(model, "_last_predicted_task_id", None)
            if self._generation_routing_active:
                if cached_task_id is None:
                    raise RuntimeError(
                        "HiDe generation routing is active without a cached predicted task"
                    )
                last_w = getattr(model, "_last_expert_weights", None) or self._last_expert_weights
                if last_w is not None:
                    self._propagate_expert_weights(model, last_w)
                else:
                    self._propagate_task_id(model, int(cached_task_id))
                return
            if (
                input_ids is None
                or (hasattr(input_ids, "shape") and input_ids.shape[1] <= 1)
            ) and cached_task_id is not None:
                last_w = getattr(model, "_last_expert_weights", None) or self._last_expert_weights
                if last_w is not None:
                    self._propagate_expert_weights(model, last_w)
                else:
                    self._propagate_task_id(model, int(cached_task_id))
                return

        clip_tokenizer = getattr(model, 'clip_tokenizer', None)
        text_tower = getattr(model, 'text_tower', None)

        if clip_tokenizer is None or text_tower is None:
            _base_model = getattr(model, '_base_model', None)
            if _base_model is not None:
                if clip_tokenizer is None:
                    clip_tokenizer = getattr(_base_model, 'clip_tokenizer', None)
                if text_tower is None:
                    text_tower = getattr(_base_model, 'text_tower', None)

        if clip_tokenizer is None or text_tower is None:
            if _base_model is not None and hasattr(_base_model, 'base_model'):
                if clip_tokenizer is None:
                    clip_tokenizer = getattr(_base_model.base_model, 'clip_tokenizer', None)
                if text_tower is None:
                    text_tower = getattr(_base_model.base_model, 'text_tower', None)

        if clip_tokenizer is None or text_tower is None:
            return

        if images is None:
            if model.training:
                tid = getattr(context, "task_id", None)
                if tid is not None:
                    try:
                        tid_i = int(tid)
                        if 0 <= tid_i < self.task_num:
                            self._propagate_task_id(model, tid_i)
                        else:
                            self._text_only_routing(model, input_ids, clip_tokenizer, text_tower)
                    except (TypeError, ValueError):
                        self._text_only_routing(model, input_ids, clip_tokenizer, text_tower)
                else:
                    self._text_only_routing(model, input_ids, clip_tokenizer, text_tower)
            else:
                self._text_only_routing(model, input_ids, clip_tokenizer, text_tower)
            return
        else:
            image_guide_features, text_guide_features = self._extract_clip_features(model, images, input_ids, clip_tokenizer, text_tower)

            if model.training:
                self._update_prototypes(
                    image_guide_features, text_guide_features,
                    context.task_id, context,
                )
            else:
                self._predict_task(
                    model, image_guide_features, text_guide_features, context
                )


    def _extract_clip_features(
        self, model, images, input_ids, clip_tokenizer, text_tower
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = images.device

        image_guide_features = extract_routing_image_features(model, images)

        text_guide_features: Optional[torch.Tensor] = None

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
                decoded_hidden = ['\n'.join(d.split('\n')[1:]) for d in decoded_inputs]
                decoded_clip = [d.split(' ASSISTANT')[0] for d in decoded_hidden]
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
                decoded_clip,
                padding="longest",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                text_guide_features = text_tower(clip_inputs)
                if isinstance(text_guide_features, tuple):
                    text_guide_features = text_guide_features[0]

        if text_guide_features is not None and text_guide_features.dim() == 1:
            text_guide_features = text_guide_features.unsqueeze(0)

        return image_guide_features, text_guide_features


    def _update_prototypes(
        self,
        image_feat: torch.Tensor,
        text_feat: Optional[torch.Tensor],
        task_id: Optional[int],
        context: CLContext,
    ):
        if task_id is None or task_id >= self.task_num:
            return

        batch_size = image_feat.shape[0]
        if batch_size == 0:
            return

        task_idx = task_id

        with torch.no_grad():
            if self._feature_router_enabled():
                if self._image_router is not None:
                    self._image_router.update(image_feat, task_idx)
                if self._text_router is not None and text_feat is not None:
                    self._text_router.update(text_feat, task_idx)
            if self._stage1_module_enabled() and self._stage1_router is not None:
                use_text = _as_bool(getattr(self.config, "ddas_use_text", True))
                router_input = (
                    self._concat_modal_features(image_feat, text_feat)
                    if use_text
                    else image_feat
                )
                self._stage1_router.update(router_input, task_idx)

            old_img_anchor = self.image_anchors[task_idx].data.clone()
            old_img_count = self.image_boundary[task_idx].data.clone()

            image_sum = old_img_anchor * old_img_count + image_feat.sum(dim=0)
            new_img_count = old_img_count + batch_size

            self.image_anchors[task_idx].data.copy_(image_sum / new_img_count)
            self.image_boundary[task_idx].data.copy_(new_img_count)

            self.image_anchors[task_idx].requires_grad = False
            self.image_boundary[task_idx].requires_grad = False

            if text_feat is not None:
                old_txt_anchor = self.text_anchors[task_idx].data.clone()
                old_txt_count = self.text_boundary[task_idx].data.clone()

                text_sum = old_txt_anchor * old_txt_count + text_feat.sum(dim=0)
                new_txt_count = old_txt_count + batch_size

                self.text_anchors[task_idx].data.copy_(text_sum / new_txt_count)
                self.text_boundary[task_idx].data.copy_(new_txt_count)

                self.text_anchors[task_idx].requires_grad = False
                self.text_boundary[task_idx].requires_grad = False

            self._append_hc_features(image_feat, text_feat, task_idx)

    def reset_routing_match_stats(self, *, eval_task_id: Optional[int] = None) -> None:
        self._routing_match_correct = 0
        self._routing_match_total = 0
        self._routing_mask_sum = [0.0 for _ in range(self.task_num)]
        self._routing_eval_task_id = eval_task_id
        self._last_routing_metadata = None
        self._last_classifier_routing = None
        self._last_predicted_task_id = None
        self._generation_routing_active = False

    def get_routing_match_stats(self) -> Dict[str, Any]:
        total = int(self._routing_match_total)
        correct = int(self._routing_match_correct)
        acc = (correct / total) if total else None
        average_mask_signal = (
            [float(v) / total for v in self._routing_mask_sum]
            if total
            else [0.0 for _ in range(self.task_num)]
        )
        return {
            "eval_task_id": self._routing_eval_task_id,
            "match_definition": (
                "oracle: mask_signal[eval_task_id] == 1.0"
                if self.oracle_expert_routing
                else "argmax(mask_signal) == eval_task_id"
            ),
            "oracle_expert_routing": bool(self.oracle_expert_routing),
            "correct": correct,
            "total": total,
            "accuracy": acc,
            "mask_signal": average_mask_signal,
            "average_mask_signal": average_mask_signal,
        }

    def get_batch_routing_metadata(self, batch_size: int) -> List[Dict[str, Any]]:
        meta = dict(self._last_routing_metadata or {})
        return [dict(meta) for _ in range(max(int(batch_size), 1))]

    def _one_hot_signal(self, task_id: int) -> List[float]:
        tid = int(task_id)
        return [1.0 if i == tid else 0.0 for i in range(self.task_num)]

    def _apply_top1_expert_routing(self, mix: torch.Tensor) -> torch.Tensor:
        mix = mix.reshape(-1).to(dtype=torch.float32)
        if not self.top1_expert_routing:
            return mix
        if mix.numel() == 0:
            return mix
        top1 = torch.zeros_like(mix)
        top1[int(torch.argmax(mix).item())] = 1.0
        return top1

    def _similarities_to_mixture(self, sims: torch.Tensor) -> torch.Tensor:
        x = sims.to(dtype=torch.float32).reshape(-1)
        if x.numel() != self.task_num:
            if x.numel() < self.task_num:
                x = F.pad(x, (0, self.task_num - x.numel()), value=-1e9)
            else:
                x = x[: self.task_num]
        scale = float(self.mixture_logit_scale)
        mix = F.softmax(x * scale, dim=0)
        return self._apply_top1_expert_routing(mix)

    def _mix_to_list(self, mix: torch.Tensor) -> List[float]:
        return [float(v) for v in mix.detach().float().cpu().reshape(-1).tolist()]

    def _resolve_eval_task_id(self, context: Optional[CLContext]) -> Optional[int]:
        eval_task_id = getattr(context, "task_id", None) if context is not None else None
        if eval_task_id is None:
            eval_task_id = self._routing_eval_task_id
        if eval_task_id is None:
            return None
        try:
            return int(eval_task_id)
        except (TypeError, ValueError):
            return None

    def _record_eval_routing(
        self,
        *,
        predicted_task_id: int,
        eval_task_id: Optional[int],
        batch_size: int,
        routing_source: str,
        mask_signal: Optional[List[float]] = None,
    ) -> None:
        predicted = int(predicted_task_id)
        if mask_signal is None:
            mask_signal = self._one_hot_signal(predicted)
        else:
            mask_signal = [float(v) for v in mask_signal[: self.task_num]]
            if len(mask_signal) < self.task_num:
                mask_signal = mask_signal + [0.0] * (self.task_num - len(mask_signal))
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
                    "eval_hard_routing" if self.top1_expert_routing else "eval_soft_routing"
                ),
                "mask_signal": mask_signal,
                "primary_lora": f"lora_{predicted}",
                "predicted_expert_id": predicted,
                "eval_task_id": eval_task_id,
                "routing_match": (
                    predicted == int(eval_task_id) if eval_task_id is not None else None
                ),
            }
        metadata["method"] = self._hide_method_label()
        metadata["routing_source"] = routing_source
        metadata["oracle_expert_routing"] = bool(self.oracle_expert_routing)
        metadata["hide_hc_prototypes"] = bool(self.hide_hc_prototypes)
        metadata["hide_router"] = self.hide_router
        metadata["top1_expert_routing"] = bool(self.top1_expert_routing)
        metadata["mixture_logit_scale"] = float(self.mixture_logit_scale)
        if self._feature_router_enabled() and self._last_classifier_routing:
            metadata.update(self._last_classifier_routing)
        if self.hide_hc_prototypes:
            metadata["hide_hc_num_prototypes"] = int(self.hide_hc_num_prototypes)
        if self.oracle_expert_routing:
            metadata["mode"] = "eval_oracle_routing"
        elif not self.top1_expert_routing:
            metadata["mode"] = "eval_soft_routing"
        self._last_routing_metadata = metadata

        if eval_task_id is None:
            return
        n = max(int(batch_size), 1)
        self._routing_match_total += n
        if predicted == int(eval_task_id):
            self._routing_match_correct += n
        for i, value in enumerate(mask_signal):
            self._routing_mask_sum[i] += float(value) * n

    def _append_hc_feature_chunk(
        self,
        storage: Dict[int, List[torch.Tensor]],
        task_id: int,
        feat: Optional[torch.Tensor],
    ) -> None:
        if not self.hide_hc_prototypes or feat is None:
            return
        tid = int(task_id)
        seen = int(self._hc_seen_samples.get(tid, 0))
        remaining = int(self.hide_hc_max_samples) - seen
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
        image_feat: torch.Tensor,
        text_feat: Optional[torch.Tensor],
        task_id: int,
    ) -> None:
        if not self.hide_hc_prototypes:
            return
        tid = int(task_id)
        self._append_hc_feature_chunk(self._hc_image_features, tid, image_feat)
        self._append_hc_feature_chunk(self._hc_text_features, tid, text_feat)
        counts = []
        if tid in self._hc_image_features:
            counts.append(sum(int(x.shape[0]) for x in self._hc_image_features[tid]))
        if tid in self._hc_text_features:
            counts.append(sum(int(x.shape[0]) for x in self._hc_text_features[tid]))
        if counts:
            self._hc_seen_samples[tid] = min(max(counts), int(self.hide_hc_max_samples))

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
        out: List[torch.Tensor] = []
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
            raise ValueError("_cluster_feature_tensor received an empty feature tensor")
        n = int(feats.shape[0])
        k = max(1, min(int(target_k), n))
        if n <= k:
            return feats.contiguous()

        x = F.normalize(feats, dim=1).numpy()
        try:
            if n <= int(self.hide_hc_agglomerative_limit):
                labels = self._agglomerative_labels(x, k)
                return self._centroids_from_labels(feats, labels, k)

            from sklearn.cluster import MiniBatchKMeans

            micro_k = min(n, max(k, int(self.hide_hc_microclusters)))
            km = MiniBatchKMeans(
                n_clusters=micro_k,
                batch_size=min(2048, n),
                n_init=3,
                random_state=20260703,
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
                labels = self._agglomerative_labels(
                    micro_centers / np.maximum(norms, 1e-8),
                    k,
                )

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
            print(f"[hide_hc] clustering fallback: {type(exc).__name__}: {exc}", flush=True)

        step = max(1, math.floor(n / k))
        idx = torch.arange(0, n, step, dtype=torch.long)[:k]
        return feats.index_select(0, idx).contiguous()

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
        if not self.hide_hc_prototypes:
            return
        tid = int(task_id)
        if tid in self._hc_finalized_tasks:
            return
        if self.image_anchors is None or self.text_anchors is None:
            return

        changed = False
        if tid in self._hc_image_features and self._hc_image_features[tid]:
            image_features = torch.cat(self._hc_image_features.pop(tid), dim=0)
            image_proto = self._cluster_feature_tensor(image_features, self.hide_hc_num_prototypes)
            self._hc_image_anchors[tid] = image_proto.detach().cpu().contiguous()
            self._update_anchor_mean(self.image_anchors, tid, image_proto)
            if self.image_boundary is not None:
                self.image_boundary[tid].data.copy_(
                    torch.tensor(
                        [image_features.shape[0]],
                        device=self.image_boundary[tid].device,
                        dtype=self.image_boundary[tid].dtype,
                    )
                )
            changed = True

        if tid in self._hc_text_features and self._hc_text_features[tid]:
            text_features = torch.cat(self._hc_text_features.pop(tid), dim=0)
            text_proto = self._cluster_feature_tensor(text_features, self.hide_hc_num_prototypes)
            self._hc_text_anchors[tid] = text_proto.detach().cpu().contiguous()
            self._update_anchor_mean(self.text_anchors, tid, text_proto)
            if self.text_boundary is not None:
                self.text_boundary[tid].data.copy_(
                    torch.tensor(
                        [text_features.shape[0]],
                        device=self.text_boundary[tid].device,
                        dtype=self.text_boundary[tid].dtype,
                    )
                )
            changed = True

        if changed:
            self._hc_finalized_tasks.add(tid)
            if model is not None:
                model.image_anchors = self.image_anchors
                model.text_anchors = self.text_anchors
            image_k = int(self._hc_image_anchors.get(tid, self.image_anchors[tid]).shape[0])
            text_k = int(self._hc_text_anchors.get(tid, self.text_anchors[tid]).shape[0])
            print(
                f"[hide_hc] task {tid}: finalized image prototypes={image_k}, text prototypes={text_k}",
                flush=True,
            )

    def _task_cosine_max_vs_anchor(
        self, feat: torch.Tensor, anchors: torch.nn.ParameterList, t: int
    ) -> float:
        anchor = anchors[t].to(feat.device)
        return F.cosine_similarity(
            feat.unsqueeze(1),
            anchor.unsqueeze(0),
            dim=2,
        ).max().item()

    def _task_cosine_max_vs_tensor(self, feat: torch.Tensor, anchor: torch.Tensor) -> float:
        anchor = anchor.to(device=feat.device, dtype=feat.dtype)
        return F.cosine_similarity(
            feat.unsqueeze(1),
            anchor.unsqueeze(0),
            dim=2,
        ).max().item()

    def _image_anchor_for_task(self, task_id: int) -> torch.Tensor:
        if self.hide_hc_prototypes and task_id in self._hc_image_anchors:
            return self._hc_image_anchors[task_id]
        return self.image_anchors[task_id]

    def _text_anchor_for_task(self, task_id: int) -> torch.Tensor:
        if self.hide_hc_prototypes and task_id in self._hc_text_anchors:
            return self._hc_text_anchors[task_id]
        return self.text_anchors[task_id]

    def _predict_task(
        self,
        model,
        image_feat: torch.Tensor,
        text_feat: Optional[torch.Tensor],
        context: CLContext,
    ) -> int:
        eval_task_id = self._resolve_eval_task_id(context)
        batch_size = int(image_feat.shape[0]) if image_feat is not None and image_feat.dim() > 1 else 1

        def _finish(mix: torch.Tensor, source: str) -> int:
            weights = self._mix_to_list(mix)
            predicted = int(max(range(len(weights)), key=lambda i: weights[i])) if weights else 0
            self._propagate_expert_weights(model, weights)
            self._record_eval_routing(
                predicted_task_id=predicted,
                eval_task_id=eval_task_id,
                batch_size=batch_size,
                routing_source=source,
                mask_signal=weights,
            )
            return predicted

        if self.force_expert_id is not None:
            mix = torch.tensor(self._one_hot_signal(self.force_expert_id), dtype=torch.float32)
            return _finish(mix, "forced_expert")
        if self.oracle_expert_routing and eval_task_id is not None and 0 <= eval_task_id < self.task_num:
            mix = torch.tensor(self._one_hot_signal(eval_task_id), dtype=torch.float32)
            return _finish(mix, "oracle_gt_task")

        if self._feature_router_enabled():
            mix = self._classifier_mixture(image_feat, text_feat)
            suffix = "top1" if self.top1_expert_routing else "mixture"
            return _finish(mix, f"{self._hide_method_label()}_{suffix}")
        if self._stage1_module_enabled() and self._stage1_router is not None:
            use_text = _as_bool(getattr(self.config, "ddas_use_text", True))
            router_input = (
                self._concat_modal_features(image_feat, text_feat)
                if use_text
                else image_feat
            )
            logits = self._stage1_router.logits(router_input)
            logits = logits.detach().float().reshape(-1)
            mix = self._similarities_to_mixture(logits)
            return _finish(
                mix,
                "hide_llava_ddas_soft" if not self.top1_expert_routing else "hide_llava_ddas_argmax",
            )

        image_sims = [
            self._task_cosine_max_vs_tensor(image_feat, self._image_anchor_for_task(t))
            for t in range(self.task_num)
        ]

        if text_feat is None:
            mix = self._similarities_to_mixture(torch.tensor(image_sims, dtype=torch.float32))
            src = "hide_hc_image_prototype" if self.hide_hc_prototypes else "hide_image_prototype"
            if not self.top1_expert_routing:
                src = f"{src}_soft"
            return _finish(mix, src)

        text_sims = [
            self._task_cosine_max_vs_tensor(text_feat, self._text_anchor_for_task(t))
            for t in range(self.task_num)
        ]
        combined = [0.5 * img + 0.5 * txt for img, txt in zip(image_sims, text_sims)]
        mix = self._similarities_to_mixture(torch.tensor(combined, dtype=torch.float32))
        src = "hide_hc_image_text_prototype" if self.hide_hc_prototypes else "hide_image_text_prototype"
        if not self.top1_expert_routing:
            src = f"{src}_soft"
        return _finish(mix, src)

    def _router_scores(self, logits: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if logits is None:
            return None
        scores = logits.detach().float().reshape(-1)
        if scores.numel() < self.task_num:
            scores = F.pad(scores, (0, self.task_num - scores.numel()), value=-1e9)
        return scores[: self.task_num]

    def _router_weights(self, scores: Optional[torch.Tensor]) -> torch.Tensor:
        out = torch.zeros(self.task_num, dtype=torch.float32)
        if scores is None:
            return out
        valid = torch.isfinite(scores) & (scores > -1e8)
        if not bool(valid.any()):
            return out
        masked = scores.clone()
        masked[~valid] = -torch.inf
        # Keep legacy classifier temperature for ranpac/hcsoinn diagnostics.
        temperature = max(float(self.hide_router_temperature), 1e-8)
        return F.softmax(masked / temperature, dim=0).cpu()

    def _classifier_mixture(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        image_scores = self._router_scores(
            self._image_router.logits(image_feat)
            if self._image_router is not None and image_feat is not None
            else None
        )
        text_scores = self._router_scores(
            self._text_router.logits(text_feat)
            if self._text_router is not None and text_feat is not None
            else None
        )
        image_weights = self._router_weights(image_scores)
        text_weights = self._router_weights(text_scores)

        if self.hide_router_fusion == "prob":
            fused = (
                float(self.hide_router_image_weight) * image_weights
                + float(self.hide_router_text_weight) * text_weights
            )
        elif image_scores is not None and text_scores is not None:
            fused = (
                float(self.hide_router_image_weight) * image_scores
                + float(self.hide_router_text_weight) * text_scores
            )
        elif text_scores is not None:
            fused = text_scores
        elif image_scores is not None:
            fused = image_scores
        else:
            fused = torch.zeros(self.task_num, dtype=torch.float32)

        self._last_classifier_routing = {
            "hide_router": self.hide_router,
            "hide_router_image_weight": float(self.hide_router_image_weight),
            "hide_router_text_weight": float(self.hide_router_text_weight),
            "hide_router_temperature": float(self.hide_router_temperature),
            "hide_router_fusion": self.hide_router_fusion,
            "hide_router_hard_match": bool(self.top1_expert_routing),
            "mixture_logit_scale": float(self.mixture_logit_scale),
            "image_mask_signal": [float(v) for v in image_weights.tolist()],
            "text_mask_signal": [float(v) for v in text_weights.tolist()],
        }
        # For classifier fusion: if fused is already a probability mixture (prob fusion),
        # optionally sharpen/one-hot via top1; if logits, apply mixture_logit_scale.
        fused = fused.to(dtype=torch.float32).reshape(-1)[: self.task_num]
        if self.hide_router_fusion == "prob":
            if float(fused.sum().item()) <= 0:
                mix = torch.zeros(self.task_num, dtype=torch.float32)
                mix[0] = 1.0
                return self._apply_top1_expert_routing(mix)
            mix = fused / fused.sum().clamp_min(1e-8)
            return self._apply_top1_expert_routing(mix)
        return self._similarities_to_mixture(fused)

    def _predict_task_with_classifier(
        self,
        image_feat: Optional[torch.Tensor],
        text_feat: Optional[torch.Tensor],
    ) -> int:
        mix = self._classifier_mixture(image_feat, text_feat)
        weights = self._mix_to_list(mix)
        return int(max(range(len(weights)), key=lambda i: weights[i])) if weights else 0

    def _propagate_expert_weights(self, model, weights: List[float]):
        w = [float(v) for v in weights[: self.task_num]]
        if len(w) < self.task_num:
            w = w + [0.0] * (self.task_num - len(w))
        predicted = int(max(range(len(w)), key=lambda i: w[i])) if w else 0
        for module in model.modules():
            if hasattr(module, "expert_weight") or hasattr(module, "predicted_task_id"):
                n = int(getattr(module, "expert_num", self.task_num) or self.task_num)
                padded = (w + [0.0] * n)[:n]
                if hasattr(module, "expert_weight"):
                    module.expert_weight = list(padded)
                if hasattr(module, "predicted_task_id"):
                    module.predicted_task_id = predicted
        peft = getattr(model, "base_model", None)
        if peft is not None and hasattr(peft, "set_expert_weight"):
            try:
                peft.set_expert_weight(w)
            except Exception:
                pass
        self._last_predicted_task_id = predicted
        self._last_expert_weights = list(w)
        model._last_predicted_task_id = predicted
        model._last_expert_weights = list(w)

    def _propagate_task_id(self, model, task_id: int):
        self._propagate_expert_weights(model, self._one_hot_signal(int(task_id)))

    def _inference_routing_fallback_task_id(self, model) -> int:
        last = getattr(model, "_last_predicted_task_id", None)
        if last is not None and isinstance(last, int) and 0 <= last < self.task_num:
            return last
        return 0

    def _text_only_routing(self, model, input_ids, clip_tokenizer, text_tower):
        eval_task_id = self._resolve_eval_task_id(getattr(model, "_cl_context", None))
        if self.force_expert_id is not None:
            self._propagate_task_id(model, int(self.force_expert_id))
            self._record_eval_routing(
                predicted_task_id=int(self.force_expert_id),
                eval_task_id=eval_task_id,
                batch_size=1,
                routing_source="forced_expert",
                mask_signal=self._one_hot_signal(int(self.force_expert_id)),
            )
            return
        if self.oracle_expert_routing and eval_task_id is not None and 0 <= eval_task_id < self.task_num:
            self._propagate_task_id(model, int(eval_task_id))
            self._record_eval_routing(
                predicted_task_id=int(eval_task_id),
                eval_task_id=int(eval_task_id),
                batch_size=1,
                routing_source="oracle_gt_task",
                mask_signal=self._one_hot_signal(int(eval_task_id)),
            )
            return

        if input_ids is None or input_ids.shape[1] <= 1:
            last_w = getattr(model, "_last_expert_weights", None) or self._last_expert_weights
            if last_w is not None:
                self._propagate_expert_weights(model, last_w)
            elif hasattr(model, '_last_predicted_task_id') and model._last_predicted_task_id is not None:
                self._propagate_task_id(model, model._last_predicted_task_id)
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
            decoded_clip,
            padding="longest",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            text_feat = text_tower(clip_inputs)
            if isinstance(text_feat, tuple):
                text_feat = text_feat[0]
            text_feat = text_feat.to(device)

        batch_size = int(text_feat.shape[0]) if text_feat.dim() > 1 else 1

        if self._feature_router_enabled():
            mix = self._classifier_mixture(None, text_feat)
            weights = self._mix_to_list(mix)
            predicted = int(max(range(len(weights)), key=lambda i: weights[i])) if weights else 0
            self._propagate_expert_weights(model, weights)
            self._record_eval_routing(
                predicted_task_id=predicted,
                eval_task_id=eval_task_id,
                batch_size=batch_size,
                routing_source=f"{self._hide_method_label()}_text_"
                + ("top1" if self.top1_expert_routing else "mixture"),
                mask_signal=weights,
            )
            return
        if self._stage1_module_enabled() and self._stage1_router is not None:
            if not _as_bool(getattr(self.config, "ddas_use_text", True)):
                last_w = getattr(model, "_last_expert_weights", None) or self._last_expert_weights
                if last_w is not None:
                    self._propagate_expert_weights(model, last_w)
                elif getattr(model, "_last_predicted_task_id", None) is not None:
                    self._propagate_task_id(model, model._last_predicted_task_id)
                return
            logits = self._stage1_router.logits(
                self._concat_modal_features(None, text_feat)
            ).to(device=device, dtype=torch.float32)
            if logits.dim() > 1:
                logits = logits.reshape(-1)
            mix = self._similarities_to_mixture(logits)
            weights = self._mix_to_list(mix)
            predicted = int(max(range(len(weights)), key=lambda i: weights[i])) if weights else 0
            self._propagate_expert_weights(model, weights)
            self._record_eval_routing(
                predicted_task_id=predicted,
                eval_task_id=eval_task_id,
                batch_size=batch_size,
                routing_source="hide_llava_ddas_text_soft"
                if not self.top1_expert_routing
                else "hide_llava_ddas_argmax_text_only",
                mask_signal=weights,
            )
            return

        for t in range(self.task_num):
            if hasattr(self.text_anchors[t], 'to'):
                self.text_anchors[t] = self.text_anchors[t].to(device)

        text_sims = []
        for t in range(self.task_num):
            text_feat_device = text_feat.device
            anchor = self._text_anchor_for_task(t)
            anchor_device = anchor.device

            if text_feat_device != anchor_device:
                anchor = anchor.to(text_feat_device)

            sim = F.cosine_similarity(
                text_feat.unsqueeze(1),
                anchor.unsqueeze(0),
                dim=2
            ).max().item()
            text_sims.append(sim)

        mix = self._similarities_to_mixture(torch.tensor(text_sims, dtype=torch.float32))
        weights = self._mix_to_list(mix)
        predicted_task_id = int(max(range(len(weights)), key=lambda i: weights[i])) if weights else 0
        self._propagate_expert_weights(model, weights)
        src = "hide_hc_text_prototype" if self.hide_hc_prototypes else "hide_text_prototype"
        if not self.top1_expert_routing:
            src = f"{src}_soft"
        self._record_eval_routing(
            predicted_task_id=predicted_task_id,
            eval_task_id=eval_task_id,
            batch_size=batch_size,
            routing_source=src,
            mask_signal=weights,
        )
        return

    def on_forward_start(self,model, context: CLContext):
        pass

    def on_forward_end(self, model, outputs, context: CLContext):
        return outputs

    def on_step_end(self, model, context: CLContext, loss=None):
        pass

    def on_task_end(self, model, context: CLContext, task_id: int):
        if self._feature_router_enabled():
            if self._image_router is not None:
                self._image_router.finalize_task(int(task_id))
            if self._text_router is not None:
                self._text_router.finalize_task(int(task_id))
        if self._stage1_module_enabled() and self._stage1_router is not None:
            self._stage1_router.finalize_task(int(task_id))
        self.finalize_task_prototypes(model, task_id)

    def get_inference_config(self) -> Dict:
        return {
            "task_num": self.task_num,
            "feature_dim": self.feature_dim,
            "oracle_expert_routing": bool(self.oracle_expert_routing),
            "mixture_logit_scale": float(self.mixture_logit_scale),
            "top1_expert_routing": bool(self.top1_expert_routing),
            "hide_hc_prototypes": bool(self.hide_hc_prototypes),
            "hide_hc_num_prototypes": int(self.hide_hc_num_prototypes),
            "hide_router": self.hide_router,
            "hide_router_image_weight": float(self.hide_router_image_weight),
            "hide_router_text_weight": float(self.hide_router_text_weight),
            "hide_router_fusion": self.hide_router_fusion,
        }

    def save_extra_state(self, output_dir: str, model=None):
        import os
        import torch

        os.makedirs(output_dir, exist_ok=True)

        state = {}

        if self.image_anchors is not None:
            state['image_anchors'] = [p.cpu().clone() for p in self.image_anchors]

        if self.text_anchors is not None:
            state['text_anchors'] = [p.cpu().clone() for p in self.text_anchors]

        if self.image_boundary is not None:
            state['image_boundary'] = [p.cpu().clone() for p in self.image_boundary]

        if self.text_boundary is not None:
            state['text_boundary'] = [p.cpu().clone() for p in self.text_boundary]

        if self._hc_image_anchors:
            state['image_hc_anchors'] = [
                self._hc_image_anchors.get(i, torch.empty(0, self.feature_dim)).detach().cpu().clone()
                for i in range(self.task_num)
            ]

        if self._hc_text_anchors:
            state['text_hc_anchors'] = [
                self._hc_text_anchors.get(i, torch.empty(0, self.feature_dim)).detach().cpu().clone()
                for i in range(self.task_num)
            ]

        state["task_num"] = self.task_num
        state["expert_num"] = self.task_num
        state['_last_predicted_task_id'] = self._last_predicted_task_id
        state["hide_hc_prototypes"] = bool(self.hide_hc_prototypes)
        state["hide_hc_num_prototypes"] = int(self.hide_hc_num_prototypes)
        if self._feature_router_enabled():
            state["hide_router"] = self.hide_router
            state["hide_router_image_weight"] = float(self.hide_router_image_weight)
            state["hide_router_text_weight"] = float(self.hide_router_text_weight)
            state["hide_router_temperature"] = float(self.hide_router_temperature)
            state["hide_router_fusion"] = self.hide_router_fusion
            state["hide_router_hard_match"] = True
            state["hide_router_state"] = {
                "image": self._image_router.state_dict() if self._image_router is not None else None,
                "text": self._text_router.state_dict() if self._text_router is not None else None,
            }
        elif self._stage1_module_enabled() and self._stage1_router is not None:
            state["hide_router"] = self.hide_router
            state["hide_router_temperature"] = float(self.hide_router_temperature)
            state["hide_router_state"] = {
                "module": self._stage1_router.state_dict(),
            }

        if state:
            save_path = os.path.join(output_dir, 'hide_state.pt')
            torch.save(state, save_path)
            return True
        else:
            return False

    def load_extra_state(self, load_dir: str, model=None):
        import os
        import torch

        load_path = os.path.join(load_dir, 'hide_state.pt')
        if not os.path.exists(load_path):
            return False

        state = torch.load(load_path, map_location='cpu')

        if 'image_anchors' in state and self.image_anchors is not None:
            for i, p in enumerate(state['image_anchors']):
                if i < len(self.image_anchors):
                    self.image_anchors[i].data.copy_(p)

        if 'text_anchors' in state and self.text_anchors is not None:
            for i, p in enumerate(state['text_anchors']):
                if i < len(self.text_anchors):
                    self.text_anchors[i].data.copy_(p)

        if 'image_boundary' in state and self.image_boundary is not None:
            for i, p in enumerate(state['image_boundary']):
                if i < len(self.image_boundary):
                    self.image_boundary[i].data.copy_(p)
        if 'text_boundary' in state and self.text_boundary is not None:
            for i, p in enumerate(state['text_boundary']):
                if i < len(self.text_boundary):
                    self.text_boundary[i].data.copy_(p)

        if 'image_hc_anchors' in state and isinstance(state['image_hc_anchors'], (list, tuple)):
            self._hc_image_anchors = {}
            for i, p in enumerate(state['image_hc_anchors']):
                if isinstance(p, torch.Tensor) and p.numel() > 0:
                    self._hc_image_anchors[i] = p.detach().cpu().to(dtype=torch.float32).contiguous()

        if 'text_hc_anchors' in state and isinstance(state['text_hc_anchors'], (list, tuple)):
            self._hc_text_anchors = {}
            for i, p in enumerate(state['text_hc_anchors']):
                if isinstance(p, torch.Tensor) and p.numel() > 0:
                    self._hc_text_anchors[i] = p.detach().cpu().to(dtype=torch.float32).contiguous()

        router_state = state.get("hide_router_state")
        if self._feature_router_enabled() and isinstance(router_state, dict):
            image_state = router_state.get("image")
            text_state = router_state.get("text")
            if self._image_router is not None and isinstance(image_state, dict):
                self._image_router.load_state_dict(image_state)
            if self._text_router is not None and isinstance(text_state, dict):
                self._text_router.load_state_dict(text_state)
        elif self._feature_router_enabled():
            print(
                f"[{self._hide_method_label()}] warning: checkpoint has no hide_router_state",
                flush=True,
            )

        last = state.get('_last_predicted_task_id')
        if isinstance(last, int):
            self._last_predicted_task_id = last

        router_state = state.get("hide_router_state")
        if self._stage1_module_enabled():
            if isinstance(router_state, dict) and self._stage1_router is not None:
                module_state = router_state.get("module", router_state)
                if isinstance(module_state, dict):
                    self._stage1_router.load_state_dict(module_state)
            else:
                print(
                    f"[{self._hide_method_label()}] warning: checkpoint has no "
                    "hide_router_state.module for DDAS.",
                    flush=True,
                )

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
        # Route exactly once per generated sample.  Subsequent forward/decode
        # calls reuse the cached expert in ``on_input_prep``.
        self._generation_routing_active = True
        clip_tokenizer = getattr(model, "clip_tokenizer", None)
        text_tower = getattr(model, "text_tower", None)
        _base_model = getattr(model, "_base_model", None)
        if _base_model is not None:
            if clip_tokenizer is None:
                clip_tokenizer = getattr(_base_model, "clip_tokenizer", None)
            if text_tower is None:
                text_tower = getattr(_base_model, "text_tower", None)
        if _base_model is not None and hasattr(_base_model, "base_model"):
            if clip_tokenizer is None:
                clip_tokenizer = getattr(_base_model.base_model, "clip_tokenizer", None)
            if text_tower is None:
                text_tower = getattr(_base_model.base_model, "text_tower", None)

        if images is None:
            if clip_tokenizer is None or text_tower is None:
                fb = self._inference_routing_fallback_task_id(model)
                self._propagate_task_id(model, fb)
                self._record_eval_routing(
                    predicted_task_id=fb,
                    eval_task_id=self._resolve_eval_task_id(context),
                    batch_size=(
                        int(input_ids.shape[0])
                        if input_ids is not None and hasattr(input_ids, "shape")
                        else 1
                    ),
                    routing_source="fallback_cached_expert",
                )
                return True
            self._text_only_routing(model, input_ids, clip_tokenizer, text_tower)
            return True

        if clip_tokenizer is None or text_tower is None:
            fb = self._inference_routing_fallback_task_id(model)
            self._propagate_task_id(model, fb)
            self._record_eval_routing(
                predicted_task_id=fb,
                eval_task_id=self._resolve_eval_task_id(context),
                batch_size=int(images.shape[0]) if hasattr(images, "shape") else 1,
                routing_source="fallback_cached_expert",
            )
            return True

        image_guide_features, text_guide_features = self._extract_clip_features(
            model, images, input_ids, clip_tokenizer, text_tower
        )
        self._predict_task(
            model, image_guide_features, text_guide_features, context
        )
        return True
