"""PureLoRA with PTL (VAE Task Locator) stage-1 routing."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_ptl"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_ptl"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "purelora_router": "ptl",
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_PTL_TEMPERATURE", "0.05")
        ),
        "purelora_router_image_weight": 0.5,
        "purelora_router_text_weight": 0.5,
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE", "true"
        ),
        "ptl_latent_dim": int(os.environ.get("PURELORA_PTL_LATENT_DIM", "64")),
        "ptl_kl_weight": float(os.environ.get("PURELORA_PTL_KL_WEIGHT", "0.01")),
        "ptl_normalize_features": _env_bool(
            "PURELORA_PTL_NORMALIZE_FEATURES", "true"
        ),
        "ptl_train_steps": int(os.environ.get("PURELORA_PTL_STEPS", "800")),
        "ptl_lr": float(os.environ.get("PURELORA_PTL_LR", "1e-3")),
        "ptl_score_scale": float(os.environ.get("PURELORA_PTL_SCORE_SCALE", "1e5")),
        "ptl_recon_margin": float(os.environ.get("PURELORA_PTL_RECON_MARGIN", "0.01")),
        "purelora_hc_prototypes": False,
    }
)
