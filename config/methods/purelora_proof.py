"""PureLoRA with PROOF projection-fusion stage-1 routing."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_proof"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_proof"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "purelora_router": "proof",
        # Sharper soft routing for CIL (scores are closer than joint-fit).
        "purelora_router_temperature": float(
            os.environ.get("PURELORA_PROOF_TEMPERATURE", "0.05")
        ),
        "purelora_router_image_weight": 0.5,
        "purelora_router_text_weight": 0.5,
        "purelora_router_normalize_mixture": _env_bool(
            "PURELORA_ROUTER_NORMALIZE_MIXTURE", "true"
        ),
        "proof_proj_dim": int(os.environ.get("PURELORA_PROOF_PROJ_DIM", "256")),
        "proof_normalize_features": _env_bool(
            "PURELORA_PROOF_NORMALIZE_FEATURES", "true"
        ),
        "proof_train_steps": int(os.environ.get("PURELORA_PROOF_STEPS", "800")),
        "proof_lr": float(os.environ.get("PURELORA_PROOF_LR", "2e-3")),
        "proof_logit_scale": float(os.environ.get("PURELORA_PROOF_LOGIT_SCALE", "40")),
        "proof_proto_pull": float(os.environ.get("PURELORA_PROOF_PROTO_PULL", "0.05")),
        "proof_margin": float(os.environ.get("PURELORA_PROOF_MARGIN", "0.5")),
        "purelora_hc_prototypes": False,
    }
)
