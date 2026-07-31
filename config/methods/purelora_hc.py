"""PureLoRA with hierarchical-clustered routing prototypes enabled."""

from __future__ import annotations

import os

from config.methods.purelora import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_hc"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG.update(
    {
        "purelora_hc_prototypes": True,
        "purelora_hc_num_prototypes": int(
            os.environ.get(
                "PURELORA_HC_NUM_PROTOTYPES",
                "100",
            )
        ),
        "purelora_hc_max_samples": int(
            os.environ.get(
                "PURELORA_HC_MAX_SAMPLES",
                "10000",
            )
        ),
        "purelora_hc_agglomerative_limit": int(
            os.environ.get(
                "PURELORA_HC_AGGLOMERATIVE_LIMIT",
                "4000",
            )
        ),
        "purelora_hc_microclusters": int(
            os.environ.get(
                "PURELORA_HC_MICROCLUSTERS",
                "1000",
            )
        ),
        "oracle_expert_routing": False,
    }
)
