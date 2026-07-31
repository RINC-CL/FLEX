"""DISCO ablation with the shared MM projector trained at every task."""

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
        # Keep the native DISCO training/integration path while run.py uses the
        # outer method name for an isolated checkpoint/output directory.
        "--method": "disco",
        "--freeze_mm_mlp_adapter": "False",
        "--mm_projector_lr": "2e-5",
        "--report_to": "none",
    }
)
