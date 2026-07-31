"""DISCO experts with the exact PureLoRA base first-stage router."""

from __future__ import annotations

import os

from config.methods.disco import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "disco_purelora_stage1"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "disco_router": "purelora_stage1",
        "disco_router_temperature": 1.0 / 28.0,
        "disco_router_use_image": True,
        "disco_router_image_weight": 0.5,
        "disco_router_text_weight": 0.5,
        "disco_router_fusion": "logit",
        "disco_router_normalize_mixture": True,
        "purelora_stage1_state_path": os.environ.get(
            "DISCO_PURELORA_STAGE1_STATE", ""
        ),
    }
)
