"""PureLoRA with TPPT textual-prototype + visual-prompt stage-1 routing."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_tppt"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_tppt"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "purelora_router": "tppt",
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_TPPT_TEMPERATURE", "1.0")
        ),
        "purelora_router_image_weight": 1.0,
        "purelora_router_text_weight": 0.0,
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE", "true"
        ),
        "tppt_prompt_dim": int(os.environ.get("PURELORA_TPPT_PROMPT_DIM", "768")),
        "tppt_logit_scale": float(os.environ.get("PURELORA_TPPT_LOGIT_SCALE", "28.0")),
        "tppt_normalize_features": _env_bool(
            "PURELORA_TPPT_NORMALIZE_FEATURES", "true"
        ),
        "tppt_train_steps": int(os.environ.get("PURELORA_TPPT_STEPS", "800")),
        "tppt_lr": float(os.environ.get("PURELORA_TPPT_LR", "1e-3")),
        "purelora_hc_prototypes": False,
    }
)
