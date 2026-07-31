"""PureLoRA FFN-only experts with dual-modality HC-SOINN routing."""

from __future__ import annotations

import os

from config.methods.purelora_ffn import (  # noqa: F401
    INFER_DEFAULTS as _BASE_INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: str) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_ffn_hcsoinn"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "purelora_ffn_hcsoinn"

_KINIT = _env_int("PURELORA_HCSOINN_KINIT", os.environ.get("HCSOINN_KINIT", "500"))
_TSOINN = _env_int(
    "PURELORA_HCSOINN_TSOINN",
    os.environ.get("HCSOINN_TSOINN", os.environ.get("PURELORA_HCSOINN_MAX_DEGREE_FOR_REMOVAL", "2")),
)

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "peft_target_modules": "ffn",
        "purelora_router": "hcsoinn",
        "purelora_router_temperature": _env_float("PURELORA_HCSOINN_TEMPERATURE", "0.03"),
        "purelora_router_image_weight": _env_float("PURELORA_HCSOINN_IMAGE_WEIGHT", "0.5"),
        "purelora_router_text_weight": _env_float("PURELORA_HCSOINN_TEXT_WEIGHT", "0.5"),
        "purelora_router_fusion": os.environ.get("PURELORA_HCSOINN_FUSION", "logit"),
        "purelora_router_normalize_mixture": _env_bool("PURELORA_HCSOINN_NORMALIZE_MIXTURE", "true"),
        "purelora_hc_prototypes": False,
        "hcsoinn_max_proto_per_class": _KINIT,
        "hcsoinn_alpha": _env_float("PURELORA_HCSOINN_ALPHA", os.environ.get("HCSOINN_ALPHA", "0.5")),
        "hcsoinn_max_samples": _env_int(
            "PURELORA_HCSOINN_MAX_SAMPLES",
            os.environ.get("HCSOINN_MAX_SAMPLES", "10000"),
        ),
        "hcsoinn_agglomerative_limit": _env_int(
            "PURELORA_HCSOINN_AGGLOMERATIVE_LIMIT",
            os.environ.get("HCSOINN_AGGLOMERATIVE_LIMIT", "4000"),
        ),
        "hcsoinn_microclusters": _env_int(
            "PURELORA_HCSOINN_MICROCLUSTERS",
            os.environ.get("HCSOINN_MICROCLUSTERS", str(max(_KINIT * 10, _KINIT))),
        ),
        "hcsoinn_linkage": os.environ.get("PURELORA_HCSOINN_LINKAGE", os.environ.get("HCSOINN_LINKAGE", "average")),
        "hcsoinn_distance": os.environ.get("PURELORA_HCSOINN_DISTANCE", os.environ.get("HCSOINN_DISTANCE", "cosine")),
        "hcsoinn_use_soinn_refinement": _env_bool(
            "PURELORA_HCSOINN_USE_SOINN",
            os.environ.get("HCSOINN_USE_SOINN", "true"),
        ),
        "hcsoinn_soinn_ad": _env_int("PURELORA_HCSOINN_SOINN_AD", os.environ.get("HCSOINN_SOINN_AD", "20")),
        "hcsoinn_soinn_lam": _env_int("PURELORA_HCSOINN_SOINN_LAM", os.environ.get("HCSOINN_SOINN_LAM", "20")),
        "hcsoinn_soinn_threshold_scale": _env_float(
            "PURELORA_HCSOINN_SOINN_THRESHOLD_SCALE",
            os.environ.get("HCSOINN_SOINN_THRESHOLD_SCALE", "0.5"),
        ),
        "hcsoinn_soinn_max_iter": _env_int(
            "PURELORA_HCSOINN_SOINN_MAX_ITER",
            os.environ.get("HCSOINN_SOINN_MAX_ITER", "1"),
        ),
        "hcsoinn_soinn_max_degree_for_removal": _TSOINN,
        "hcsoinn_normalize_features": _env_bool(
            "PURELORA_HCSOINN_NORMALIZE_FEATURES",
            os.environ.get("HCSOINN_NORMALIZE_FEATURES", "false"),
        ),
        "hcsoinn_seed": _env_int("PURELORA_HCSOINN_SEED", os.environ.get("HCSOINN_SEED", "20260713")),
    }
)
