"""Isolated namespace for the 2026-07-15 TFPv2 DISCO base rerun."""

from __future__ import annotations

from config.methods.disco import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "disco_base_0715"
