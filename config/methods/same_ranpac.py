"""SAME with dual-modality RanPAC LoRA routing."""

from __future__ import annotations

import os

from config.methods.same import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BACKBONE,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "same_ranpac"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "same_ranpac"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "same_router": "ranpac",
        "same_router_temperature": float(os.environ.get("SAME_RANPAC_TEMPERATURE", "0.03")),
        "same_router_image_weight": float(os.environ.get("SAME_ROUTER_IMAGE_WEIGHT", "0.2")),
        "same_router_text_weight": float(os.environ.get("SAME_ROUTER_TEXT_WEIGHT", "0.8")),
        "same_router_fusion": os.environ.get("SAME_ROUTER_FUSION", "logit"),
        "same_router_normalize_mixture": _env_bool("SAME_ROUTER_NORMALIZE_MIXTURE", "true"),
        "ranpac_projection_dim": int(os.environ.get("SAME_RANPAC_PROJECTION_DIM", "1024")),
        "ranpac_ridge_lambda": float(os.environ.get("SAME_RANPAC_RIDGE_LAMBDA", "1.0")),
        "ranpac_seed": int(os.environ.get("SAME_RANPAC_SEED", "20260710")),
        "ranpac_normalize_features": _env_bool("SAME_RANPAC_NORMALIZE_FEATURES", "true"),
        "ranpac_projection_scale": os.environ.get("SAME_RANPAC_PROJECTION_SCALE", "sqrt_dim"),
        "ranpac_use_relu": _env_bool("SAME_RANPAC_USE_RELU", "true"),
    }
)
