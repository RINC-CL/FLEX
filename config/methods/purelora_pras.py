"""PureLoRA with PRAS (prototype-guided) stage-1 routing."""

from __future__ import annotations

import os

from config.methods.purelora import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {
        "1", "true", "yes", "y", "on",
    }


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_pras"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_pras"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "purelora_router": "pras",
        # Match base NCM: softmax(cos * mixture_logit_scale), scale=28 -> T=1/28
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_PRAS_TEMPERATURE", str(1.0 / 28.0))
        ),
        "pras_logit_scale": float(
            os.environ.get("PURELORA_PRAS_LOGIT_SCALE", "28.0")
        ),
        "purelora_router_image_weight": float(
            os.environ.get("PURELORA_ROUTER_IMAGE_WEIGHT", "0.5")
        ),
        "purelora_router_text_weight": float(
            os.environ.get("PURELORA_ROUTER_TEXT_WEIGHT", "0.5")
        ),
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE", "true"
        ),
        "pras_confidence_threshold": float(
            os.environ.get("PURELORA_PRAS_CONFIDENCE", "0.0")
        ),
        "pras_normalize_features": _env_bool(
            "PURELORA_PRAS_NORMALIZE_FEATURES", "true"
        ),
        "purelora_hc_prototypes": False,
    }
)
