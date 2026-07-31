"""HiDe-LLaVA with dual-modality RanPAC hard routing."""

from __future__ import annotations

import os

from config.methods.hide_llava import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "hide_llava_ranpac"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "hide_llava_ranpac"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "hide_router": "ranpac",
        "hide_router_image_weight": 0.5,
        "hide_router_text_weight": 0.5,
        "hide_router_temperature": float(os.environ.get("HIDE_RANPAC_TEMPERATURE", "0.03")),
        "hide_router_fusion": os.environ.get("HIDE_RANPAC_FUSION", "logit"),
        "ranpac_projection_dim": int(os.environ.get("HIDE_RANPAC_PROJECTION_DIM", "1024")),
        "ranpac_ridge_lambda": float(os.environ.get("HIDE_RANPAC_RIDGE_LAMBDA", "1.0")),
        "ranpac_seed": int(os.environ.get("HIDE_RANPAC_SEED", "20260710")),
        "ranpac_normalize_features": True,
        "ranpac_projection_scale": "sqrt_dim",
        "ranpac_use_relu": True,
        "oracle_expert_routing": False,
    }
)
