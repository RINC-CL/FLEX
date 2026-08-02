"""HiDe-LLaVA with hard-argmax DDAS task routing (alias: hide_ddas)."""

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


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "hide_llava_ddas"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "hide_llava_ddas"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "hide_router": "ddas",
        "hide_router_temperature": float(
            os.environ.get("HIDE_DDAS_TEMPERATURE", os.environ.get("PURELORA_DDAS_TEMPERATURE", "0.2"))
        ),
        "ddas_code_dim": int(os.environ.get("HIDE_DDAS_CODE_DIM", os.environ.get("PURELORA_DDAS_CODE_DIM", "128"))),
        "ddas_normalize_features": _env_bool(
            "HIDE_DDAS_NORMALIZE_FEATURES",
            os.environ.get("PURELORA_DDAS_NORMALIZE_FEATURES", "true"),
        ),
        "ddas_use_text": _env_bool(
            "HIDE_DDAS_USE_TEXT",
            os.environ.get("PURELORA_DDAS_USE_TEXT", "true"),
        ),
        "ddas_score_scale": float(
            os.environ.get("HIDE_DDAS_SCORE_SCALE", os.environ.get("PURELORA_DDAS_SCORE_SCALE", "1e5"))
        ),
        "ddas_recon_margin": float(
            os.environ.get("HIDE_DDAS_RECON_MARGIN", os.environ.get("PURELORA_DDAS_RECON_MARGIN", "0.0"))
        ),
        "hide_hc_prototypes": False,
        "oracle_expert_routing": False,
    }
)
