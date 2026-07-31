"""DISCO with FeCAM covariance-aware LoRA routing."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "disco_fecam"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "disco_fecam"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "disco_router": "fecam",
        "disco_router_temperature": float(os.environ.get("DISCO_FECAM_TEMPERATURE", "0.03")),
        "disco_router_use_image": False,
        "disco_router_image_weight": 0.0,
        "disco_router_text_weight": float(os.environ.get("DISCO_ROUTER_TEXT_WEIGHT", "1.0")),
        "disco_router_normalize_mixture": _env_bool("DISCO_ROUTER_NORMALIZE_MIXTURE", "true"),
        "fecam_covariance_mode": os.environ.get("DISCO_FECAM_COVARIANCE_MODE", "full"),
        "fecam_alpha1": float(os.environ.get("DISCO_FECAM_ALPHA1", "1.0")),
        "fecam_alpha2": float(os.environ.get("DISCO_FECAM_ALPHA2", "1.0")),
        "fecam_normalize_covariance": _env_bool("DISCO_FECAM_NORMALIZE_COVARIANCE", "true"),
        "fecam_normalize_features": _env_bool("DISCO_FECAM_NORMALIZE_FEATURES", "true"),
        "fecam_eps": float(os.environ.get("DISCO_FECAM_EPS", "1e-5")),
    }
)
