"""Alias for hide_llava_ddas."""

from config.methods.hide_llava_ddas import *  # noqa: F401,F403
from config.methods.hide_llava_ddas import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
)

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "hide_ddas"
INFER_DEFAULTS = dict(INFER_DEFAULTS)
INFER_DEFAULTS["clmethod"] = "hide_ddas"
