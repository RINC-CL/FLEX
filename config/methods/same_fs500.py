"""
SAME with reduced capacity for 500-sample-per-task UCCOTR training (FS500 experiment).

Uses the same integration as ``same``; checkpoints live under ``checkpoints/UCCOTR/same_fs500/``.

Small-data training notes (500 samples, 16 GPUs):
- Global batch must stay small so each task gets enough optimizer steps
  (500 / global_batch * num_epochs). With global=128 and 3 epochs → ~12 steps/task (too few).
- Default here: per_device_batch=1 → global=16 → ~31 steps/epoch → 30 epochs ≈ 930 steps/task.
"""

from PEFT.utils.peft_scope_defaults import EXCLUDE_FOR_LLM_ONLY_INJECTION

from config.methods.same import INFER_DEFAULTS  # noqa: F401
from config.methods.same import TRAIN_BATCH_SIZES, TRAIN_EXTRA_ARGS, TRAIN_FLAG_OVERRIDES

TRAIN_FLAG_OVERRIDES = dict(TRAIN_FLAG_OVERRIDES)
TRAIN_FLAG_OVERRIDES.update(
    {
        "--method": "same_fs500",
        # Enough passes over 500 samples (see module docstring).
        "--num_train_epochs": "30",
        # Lower LR + more steps: avoids loss bouncing on tiny datasets.
        "--learning_rate": "5e-5",
        "--warmup_ratio": "0.1",
        "--lr_scheduler_type": "cosine",
    }
)

METHOD_CONFIG = {
    "lora_dropout": 0.08,
    "peft_target_modules": "ffn",
    "top1_expert_routing": False,
    "curvature_mu": 0.9,
    "window_size": 3,
    "max_components": 64,
    "cumulative_energy_ratio": 0.9,
    "exclude_module_path_segments": list(EXCLUDE_FOR_LLM_ONLY_INJECTION),
}

METHOD_CONFIG_BY_BACKBONE = {
    "llava": {"tau_score": 0.1},
    "internvl": {"tau_score": 0.1},
}

METHOD_CONFIG_BY_BENCHMARK = {
    "coin": {"lora_r": 64, "lora_alpha": 128},
    "ucit": {"lora_r": 48, "lora_alpha": 96},
    "trigap": {"lora_r": 80, "lora_alpha": 160},
    "uccotr": {"lora_r": 76, "lora_alpha": 152},
    "uccotr_fs500": {"lora_r": 76, "lora_alpha": 152},
}

TRAIN_BATCH_SIZES = dict(TRAIN_BATCH_SIZES)
# per_device × 16 GPUs → global 16; ~31 optimizer steps/epoch on 500 samples.
TRAIN_BATCH_SIZES["uccotr_fs500"] = {i: 1 for i in range(19)}

# Cap steps per task (~10 passes over 500 @ global=16); comparable to full-data single-epoch counts.
TRAIN_EXTRA_ARGS = list(TRAIN_EXTRA_ARGS) + ["--max_steps", "300"]
