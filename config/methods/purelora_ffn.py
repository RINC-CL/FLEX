"""PureLoRA trained with FFN-only LoRA target modules."""

from __future__ import annotations

from config.methods.purelora import (  # noqa: F401
    INFER_DEFAULTS,
    METHOD_CONFIG as _BASE_METHOD_CONFIG,
    METHOD_CONFIG_BY_BENCHMARK,
    TRAIN_BATCH_SIZES,
    TRAIN_EXTRA_ARGS,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
    TRAIN_FLAG_OVERRIDES as _BASE_TRAIN_FLAG_OVERRIDES,
)


TRAIN_FLAG_OVERRIDES = dict(_BASE_TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES["--method"] = "purelora_ffn"

METHOD_CONFIG = dict(_BASE_METHOD_CONFIG)
METHOD_CONFIG["peft_target_modules"] = "ffn"
