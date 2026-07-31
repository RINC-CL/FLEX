"""DISCO with hierarchical-clustered text routing prototypes enabled."""

from __future__ import annotations

import os

from config.methods.disco import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "disco_hc"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "disco_hc_prototypes": True,
        "disco_hc_num_prototypes": int(os.environ.get("DISCO_HC_NUM_PROTOTYPES", "100")),
        "disco_hc_max_samples": int(os.environ.get("DISCO_HC_MAX_SAMPLES", "10000")),
        "disco_hc_agglomerative_limit": int(
            os.environ.get("DISCO_HC_AGGLOMERATIVE_LIMIT", "4000")
        ),
        "disco_hc_microclusters": int(os.environ.get("DISCO_HC_MICROCLUSTERS", "1000")),
    }
)
