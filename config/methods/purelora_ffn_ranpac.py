"""PureLoRA FFN-only experts with dual-modality RanPAC routing."""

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
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_ffn_ranpac"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_ffn_ranpac"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "peft_target_modules": "ffn",
        "purelora_router": "ranpac",
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_RANPAC_TEMPERATURE", "0.03")
        ),
        "purelora_router_image_weight": float(
            os.environ.get("PURELORA_ROUTER_IMAGE_WEIGHT", "0.5")
        ),
        "purelora_router_text_weight": float(
            os.environ.get("PURELORA_ROUTER_TEXT_WEIGHT", "0.5")
        ),
        "purelora_router_fusion": os.environ.get(
            "PURELORA_ROUTER_FUSION",
            "logit",
        ),
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE",
            "true",
        ),
        "purelora_hc_prototypes": False,
        "ranpac_projection_dim": int(
            os.environ.get("PURELORA_RANPAC_PROJECTION_DIM", "1024")
        ),
        "ranpac_ridge_lambda": float(
            os.environ.get("PURELORA_RANPAC_RIDGE_LAMBDA", "1.0")
        ),
        "ranpac_seed": int(
            os.environ.get("PURELORA_RANPAC_SEED", "20260710")
        ),
        "ranpac_normalize_features": _env_bool(
            "PURELORA_RANPAC_NORMALIZE_FEATURES",
            "true",
        ),
        "ranpac_projection_scale": os.environ.get(
            "PURELORA_RANPAC_PROJECTION_SCALE",
            "sqrt_dim",
        ),
        "ranpac_use_relu": _env_bool(
            "PURELORA_RANPAC_USE_RELU",
            "true",
        ),
    }
)
