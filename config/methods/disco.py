"""
Defaults for method: disco

DISCO (ICLR 2025) — Continual Instruction Tuning for Multimodal LLMs.
Uses MoE-LoRA with soft routing via lora_AB diagonal mask + CLIP prototype matching.
"""
import os

from PEFT.utils.peft_scope_defaults import EXCLUDE_FOR_LLM_ONLY_INJECTION


TRAIN_FLAG_OVERRIDES = {
    "--method": "disco",
    # Match PureLoRA's controlled setup: keep the pretrained multimodal
    # projector fixed for the entire continual-training sequence.
    "--freeze_mm_mlp_adapter": "True",
    "--mm_projector_lr": "2e-5",
    "--num_train_epochs": "1",
    "--learning_rate": "2e-4",
    "--weight_decay": "0.0",
    "--warmup_ratio": "0.03",
    "--lr_scheduler_type": "cosine",
    "--logging_steps": "1",
    "--model_max_length": "2048",
    "--dataloader_num_workers": "4",
}

TRAIN_EXTRA_ARGS: list[str] = []

from utils.infer_paths import DEFAULT_ROUTING_VISION_TOWER_PATH, DEFAULT_TEXT_TOWER_PATH

INFER_DEFAULTS = {
    "clmethod": "disco",
    "batch_size": 1,
    "routing_vision_tower": DEFAULT_ROUTING_VISION_TOWER_PATH,
    "text_tower": DEFAULT_TEXT_TOWER_PATH,
}

from config.benchmarks.TFP import TFP_TRAIN_BATCH_SIZES
from config.benchmarks.TFPv2 import TFPV2_TRAIN_BATCH_SIZES
from config.benchmarks.TFPv3 import TFPV3_TRAIN_BATCH_SIZES
from config.benchmarks.UCCOTR import compose_train_batch_sizes, trigap_batch_slice

TRAIN_BATCH_SIZES = {
    "coin": {i: 8 for i in range(8)},
    "ucit": {i: 6 for i in range(6)},
}
TRAIN_BATCH_SIZES["uccotr"] = compose_train_batch_sizes(
    TRAIN_BATCH_SIZES["ucit"],
    TRAIN_BATCH_SIZES["coin"],
    trigap_batch_slice(TRAIN_BATCH_SIZES.get("trigap"), fallback=6),
)
TRAIN_BATCH_SIZES["tfp"] = dict(TFP_TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["tfpv2"] = dict(TFPV2_TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["tfpv3"] = dict(TFPV3_TRAIN_BATCH_SIZES)

_TFPV2_DISCO_EXPERT_NUM = int(os.environ.get("PRISM_TFPV2_DISCO_EXPERT_NUM", "35"))

METHOD_CONFIG = {
    # Adapt both attention and FFN projections, matching the actual historical
    # DISCO checkpoints and the PureLoRA base comparison.
    "peft_target_modules": "attn_and_ffn",
    "clip_feature_dim": 768,
    "cur_task": 0,
    "lora_r": 96,
    "lora_alpha": 192,
    "lora_dropout": 0.05,
    "routing_temperature": 0.05,
    # Optional PureLoRA-compatible one-stage prototype routing.  The
    # defaults preserve native DISCO (text-only, temperature=0.05).
    "disco_router_fusion": os.environ.get("DISCO_ROUTER_FUSION", "prob"),
    "disco_router_temperature": float(
        os.environ.get("DISCO_ROUTER_TEMPERATURE", "0.05")
    ),
    "disco_router_use_image": os.environ.get("DISCO_ROUTER_USE_IMAGE", "false").lower()
    in {"1", "true", "yes", "y", "on"},
    "disco_router_image_weight": float(
        os.environ.get("DISCO_ROUTER_IMAGE_WEIGHT", "0.0")
    ),
    "disco_router_text_weight": float(
        os.environ.get("DISCO_ROUTER_TEXT_WEIGHT", "1.0")
    ),
    "disco_router_normalize_mixture": True,
    "exclude_module_path_segments": list(EXCLUDE_FOR_LLM_ONLY_INJECTION),
}
METHOD_CONFIG_BY_BENCHMARK = {
    "coin": {
        "lora_r": 64,
        "lora_alpha": 128,
    },
    "ucit": {
        "lora_r": 48,
        "lora_alpha": 96,
    },
    "trigap": {
        "lora_r": 80,
        "lora_alpha": 160,
    },
    "uccotr": {
        # 19 UCCOTR tasks after dropping ImageNet; keep per-expert rank at 8.
        "lora_r": 152,
        "lora_alpha": 304,
    },
    "tfp": {
        # 40 formal TFP tasks after dropping ImageNet-R, rank 8 per expert.
        "lora_r": 320,
        "lora_alpha": 640,
    },
    "tfpv2": {
        # 35 TFPv2 tasks by default, rank 8 per expert.  When continuing
        # from the legacy TFP Task4 checkpoint, set PRISM_TFPV2_DISCO_EXPERT_NUM=41.
        "lora_r": _TFPV2_DISCO_EXPERT_NUM * 8,
        "lora_alpha": _TFPV2_DISCO_EXPERT_NUM * 16,
    },
    "tfpv3": {
        # 34 formal TFPv3 tasks, rank 8 per expert.
        "lora_r": 272,
        "lora_alpha": 544,
    },
}
