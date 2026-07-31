"""
Defaults for method: moelora
"""

from PEFT.utils.peft_scope_defaults import EXCLUDE_FOR_LLM_ONLY_INJECTION

TRAIN_FLAG_OVERRIDES = {
    "--method": "moelora",
    "--freeze_mm_mlp_adapter": "True",
    "--mm_projector_lr": "2e-5",
    "--num_train_epochs": "1",
    "--learning_rate": "2e-4",
    "--warmup_ratio": "0.03",
    "--lr_scheduler_type": "cosine",
    "--logging_steps": "1",
    "--model_max_length": "2048",
    "--dataloader_num_workers": "4",
}

TRAIN_EXTRA_ARGS: list[str] = []

INFER_DEFAULTS = {
    "batch_size": 1,
}

from config.benchmarks.TFPv2 import TFPV2_TRAIN_BATCH_SIZES
from config.benchmarks.TFPv3 import TFPV3_TRAIN_BATCH_SIZES
from config.benchmarks.UCCOTR import compose_train_batch_sizes, trigap_batch_slice

TRAIN_BATCH_SIZES = {
    "coin": {
        0: 6,
        1: 6,
        2: 6,
        3: 6,
        4: 6,
        5: 6,
        6: 6,
        7: 6,
    },
    "ucit": {
        0: 4,
        1: 4,
        2: 4,
        3: 4,
        4: 4,
        5: 4,
    },
}
TRAIN_BATCH_SIZES["uccotr"] = compose_train_batch_sizes(
    TRAIN_BATCH_SIZES["ucit"],
    TRAIN_BATCH_SIZES["coin"],
    trigap_batch_slice(TRAIN_BATCH_SIZES.get("trigap")),
)
TRAIN_BATCH_SIZES["tfpv2"] = dict(TFPV2_TRAIN_BATCH_SIZES)
TRAIN_BATCH_SIZES["tfpv3"] = dict(TFPV3_TRAIN_BATCH_SIZES)

METHOD_CONFIG = {
    "lora_dropout": 0.05,
    "peft_target_modules": "attn_and_ffn",
    "exclude_module_path_segments": list(EXCLUDE_FOR_LLM_ONLY_INJECTION),
}

METHOD_CONFIG_BY_BENCHMARK = {
    "coin": {
        "lora_r": 64,
        "lora_alpha": 128,
    },
    "ucit": {
        "lora_r": 96,
        "lora_alpha": 192,
    },
    "trigap": {
        "lora_r": 80,
        "lora_alpha": 160,
    },
    "uccotr": {
        "lora_r": 80,
        "lora_alpha": 160,
    },
    "tfpv2": {
        # 35 TFPv2 tasks; keep rank 8 per expert.
        "lora_r": 280,
        "lora_alpha": 560,
    },
    "tfpv3": {
        # 34 formal TFPv3 tasks; keep rank 8 per expert.
        "lora_r": 272,
        "lora_alpha": 544,
    },
}
