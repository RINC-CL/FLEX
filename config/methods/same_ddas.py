"""SAME with DDAS autoencoder soft routing (migrated PureLoRA DDAS router)."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "same_ddas"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "same_ddas"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "same_router": "ddas",
        "same_router_temperature": float(
            os.environ.get("SAME_DDAS_TEMPERATURE", os.environ.get("PURELORA_DDAS_TEMPERATURE", "0.2"))
        ),
        "same_router_normalize_mixture": _env_bool("SAME_ROUTER_NORMALIZE_MIXTURE", "true"),
        "ddas_code_dim": int(os.environ.get("SAME_DDAS_CODE_DIM", os.environ.get("PURELORA_DDAS_CODE_DIM", "128"))),
        "ddas_normalize_features": _env_bool(
            "SAME_DDAS_NORMALIZE_FEATURES",
            os.environ.get("PURELORA_DDAS_NORMALIZE_FEATURES", "true"),
        ),
        "ddas_use_text": _env_bool(
            "SAME_DDAS_USE_TEXT",
            os.environ.get("PURELORA_DDAS_USE_TEXT", "true"),
        ),
        "ddas_score_scale": float(
            os.environ.get("SAME_DDAS_SCORE_SCALE", os.environ.get("PURELORA_DDAS_SCORE_SCALE", "1e5"))
        ),
        "ddas_recon_margin": float(
            os.environ.get("SAME_DDAS_RECON_MARGIN", os.environ.get("PURELORA_DDAS_RECON_MARGIN", "0.0"))
        ),
        "same_hc_prototypes": False,
    }
)
