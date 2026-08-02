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

from config.benchmarks.FLEX import FLEX_TRAIN_BATCH_SIZES

TRAIN_BATCH_SIZES = {
    "coin": {i: 8 for i in range(8)},
    "ucit": {i: 6 for i in range(6)},
}
TRAIN_BATCH_SIZES["flex"] = dict(FLEX_TRAIN_BATCH_SIZES)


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
    "flex": {
        # 34 FLEX tasks, rank 8 per expert.
        "lora_r": 272,
        "lora_alpha": 544,
    },
}
