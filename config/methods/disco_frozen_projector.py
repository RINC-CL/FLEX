"""DISCO ablation trained with the pretrained MM Projector frozen throughout."""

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
TRAIN_FLAG_OVERRIDES.update(
    {
        "--method": "disco_frozen_projector",
        "--freeze_mm_mlp_adapter": "True",
        # W&B initialization on rank 0 can block while the other ranks enter
        # DeepSpeed collectives, eventually causing an NCCL timeout.
        "--report_to": "none",
    }
)
