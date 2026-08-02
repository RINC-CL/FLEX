"""PureLoRA FFN-only experts with DDAS autoencoder routing."""

from __future__ import annotations

import os

from config.methods.purelora_ffn import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {
        "1", "true", "yes", "y", "on",
    }


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_ffn_ddas"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_ffn_ddas"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "peft_target_modules": "ffn",
        "purelora_router": "ddas",
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_DDAS_TEMPERATURE", "0.2")
        ),
        "purelora_router_image_weight": 1.0,
        "purelora_router_text_weight": 0.0,
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE", "true"
        ),
        "ddas_code_dim": int(os.environ.get("PURELORA_DDAS_CODE_DIM", "128")),
        "ddas_normalize_features": _env_bool(
            "PURELORA_DDAS_NORMALIZE_FEATURES", "true"
        ),
        "ddas_use_text": _env_bool("PURELORA_DDAS_USE_TEXT", "true"),
        "ddas_train_steps": int(os.environ.get("PURELORA_DDAS_STEPS", "400")),
        "ddas_lr": float(os.environ.get("PURELORA_DDAS_LR", "1e-3")),
        "ddas_score_scale": float(os.environ.get("PURELORA_DDAS_SCORE_SCALE", "1e5")),
        "ddas_recon_margin": float(os.environ.get("PURELORA_DDAS_RECON_MARGIN", "0.0")),
        "purelora_hc_prototypes": False,
    }
)
