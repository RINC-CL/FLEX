"""Isolated checkpoint namespace for formal A8 DISCO fingerprint training.

The actual model method remains ``disco``; only ``run.py``'s checkpoint
namespace is changed to prevent overwriting the main TFPv2 checkpoints.
"""

from config.methods.disco import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)

TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "disco"
TRAIN_FLAG_OVERRIDES["--report_to"] = "none"
