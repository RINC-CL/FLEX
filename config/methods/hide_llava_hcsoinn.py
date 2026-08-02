"""HiDe-LLaVA with dual-modality HC-SOINN hard routing."""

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
TRAIN_FLAG_OVERRIDES["--method"] = "hide_llava_hcsoinn"

INFER_DEFAULTS = dict(_BASE_INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "hide_llava_hcsoinn"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "hide_router": "hcsoinn",
        "hide_router_image_weight": 0.5,
        "hide_router_text_weight": 0.5,
        "hide_router_temperature": float(os.environ.get("HIDE_HCSOINN_TEMPERATURE", "0.03")),
        "hide_router_fusion": os.environ.get("HIDE_HCSOINN_FUSION", "logit"),
        "hcsoinn_max_proto_per_class": int(os.environ.get("HIDE_HCSOINN_KINIT", "500")),
        "hcsoinn_alpha": float(os.environ.get("HIDE_HCSOINN_ALPHA", "0.5")),
        "hcsoinn_max_samples": int(os.environ.get("HIDE_HCSOINN_MAX_SAMPLES", "10000")),
        "hcsoinn_agglomerative_limit": int(os.environ.get("HIDE_HCSOINN_AGGLOMERATIVE_LIMIT", "4000")),
        "hcsoinn_microclusters": int(os.environ.get("HIDE_HCSOINN_MICROCLUSTERS", "5000")),
        "hcsoinn_linkage": "average",
        "hcsoinn_distance": "cosine",
        "hcsoinn_use_soinn_refinement": True,
        "hcsoinn_soinn_ad": 20,
        "hcsoinn_soinn_lam": 20,
        "hcsoinn_soinn_threshold_scale": 0.5,
        "hcsoinn_soinn_max_iter": 1,
        "hcsoinn_soinn_max_degree_for_removal": 1,
        "hcsoinn_normalize_features": False,
        "hcsoinn_seed": int(os.environ.get("HIDE_HCSOINN_SEED", "20260713")),
        "oracle_expert_routing": False,
    }
)
