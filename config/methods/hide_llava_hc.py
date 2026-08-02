"""HiDeLLaVA with hierarchical-clustered routing prototypes enabled."""

from __future__ import annotations

import os

from config.methods.hide_llava import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "hide_llava_hc"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "hide_hc_prototypes": True,
        "hide_hc_num_prototypes": int(os.environ.get("HIDE_HC_NUM_PROTOTYPES", "100")),
        "hide_hc_max_samples": int(os.environ.get("HIDE_HC_MAX_SAMPLES", "10000")),
        "hide_hc_agglomerative_limit": int(
            os.environ.get("HIDE_HC_AGGLOMERATIVE_LIMIT", "4000")
        ),
        "hide_hc_microclusters": int(os.environ.get("HIDE_HC_MICROCLUSTERS", "1000")),
        "oracle_expert_routing": False,
    }
)
