# config/benchmarks/__init__.py
from .CoIN import (
    COIN_10TYPE_GQA_INSTR_EVAL_TASKS,
    COIN_10TYPE_TEXTVQA_INSTR_EVAL_TASKS,
    COIN_10TYPE_TASKS,
    COIN_DIVERSE_TASKS,
    COIN_TASKS,
)
from .UCIT import UCIT_TASKS
from .TriGap import TRIGAP_TASKS
from .TFP import TFP_TASKS
from .TFPv2 import TFPV2_TASKS
from .TFPv3 import TFPV3_TASKS
from .TFPv3_TQA import TFPV3_TQA_TASKS
from .UCCOTR import UCCOTR_TASKS
from .UCCOTR_FS500 import UCCOTR_FS500_TASKS
from .UCCOTR_TFP import UCCOTR_TFP_TASKS
from .UCCOTR_TFP_ACL_50K import UCCOTR_TFP_ACL_50K_TASKS
from .UCCOTR_TFP_ACL_FULL import UCCOTR_TFP_ACL_FULL_TASKS

# 可以继续添加其他benchmark
# from .other import OTHER_TASKS

BENCHMARKS = {
    "coin": COIN_TASKS,
    "coin_diverse": COIN_DIVERSE_TASKS,
    "coin_10type": COIN_10TYPE_TASKS,
    "coin_10type_gqa_instr_eval": COIN_10TYPE_GQA_INSTR_EVAL_TASKS,
    "coin_10type_textvqa_instr_eval": COIN_10TYPE_TEXTVQA_INSTR_EVAL_TASKS,
    "ucit": UCIT_TASKS,
    "trigap": TRIGAP_TASKS,
    "tfp": TFP_TASKS,
    "tfpv2": TFPV2_TASKS,
    "tfpv3": TFPV3_TASKS,
    "tfpv3_tqa": TFPV3_TQA_TASKS,
    "uccotr": UCCOTR_TASKS,
    "uccotr_fs500": UCCOTR_FS500_TASKS,
    "uccotr_tfp": UCCOTR_TFP_TASKS,
    "uccotr_tfp_acl_50k": UCCOTR_TFP_ACL_50K_TASKS,
    "uccotr_tfp_acl_full": UCCOTR_TFP_ACL_FULL_TASKS,
}

# Variants share method hyperparameters with their benchmark family while using
# distinct checkpoint/result namespaces.
BENCHMARK_FAMILIES = {
    "coin_diverse": "coin",
    "coin_10type": "coin",
    "coin_10type_gqa_instr_eval": "coin",
    "coin_10type_textvqa_instr_eval": "coin",
    "uccotr_tfp_acl_50k": "uccotr_tfp",
    "uccotr_tfp_acl_full": "uccotr_tfp",
    "tfpv3_tqa": "tfpv2",
}

# 与 BENCHMARKS 中任务列表长度一致；
BENCHMARK_TASK_NUM: dict[str, int] = {
    name: len(tasks) for name, tasks in BENCHMARKS.items()}
