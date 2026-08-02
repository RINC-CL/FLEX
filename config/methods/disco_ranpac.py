"""DISCO with RanPAC random-projection LoRA routing."""

from __future__ import annotations

import os

from config.methods.disco import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "disco_ranpac"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "disco_ranpac"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "disco_router": "ranpac",
        "disco_router_temperature": float(os.environ.get("DISCO_RANPAC_TEMPERATURE", "0.03")),
        "disco_router_use_image": False,
        "disco_router_image_weight": 0.0,
        "disco_router_text_weight": float(os.environ.get("DISCO_ROUTER_TEXT_WEIGHT", "1.0")),
        "disco_router_normalize_mixture": _env_bool("DISCO_ROUTER_NORMALIZE_MIXTURE", "true"),
        "ranpac_projection_dim": int(os.environ.get("DISCO_RANPAC_PROJECTION_DIM", "1024")),
        "ranpac_ridge_lambda": float(os.environ.get("DISCO_RANPAC_RIDGE_LAMBDA", "1.0")),
        "ranpac_seed": int(os.environ.get("DISCO_RANPAC_SEED", "20260710")),
        "ranpac_normalize_features": _env_bool("DISCO_RANPAC_NORMALIZE_FEATURES", "true"),
        "ranpac_projection_scale": os.environ.get("DISCO_RANPAC_PROJECTION_SCALE", "sqrt_dim"),
        "ranpac_use_relu": _env_bool("DISCO_RANPAC_USE_RELU", "true"),
    }
)
