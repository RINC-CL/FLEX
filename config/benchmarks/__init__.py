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
from .FLEX import FLEX_TASKS

BENCHMARKS = {
    "coin": COIN_TASKS,
    "coin_diverse": COIN_DIVERSE_TASKS,
    "coin_10type": COIN_10TYPE_TASKS,
    "coin_10type_gqa_instr_eval": COIN_10TYPE_GQA_INSTR_EVAL_TASKS,
    "coin_10type_textvqa_instr_eval": COIN_10TYPE_TEXTVQA_INSTR_EVAL_TASKS,
    "ucit": UCIT_TASKS,
    "trigap": TRIGAP_TASKS,
    "flex": FLEX_TASKS,
}

BENCHMARK_FAMILIES = {
    "coin_diverse": "coin",
    "coin_10type": "coin",
    "coin_10type_gqa_instr_eval": "coin",
    "coin_10type_textvqa_instr_eval": "coin",
}

BENCHMARK_TASK_NUM: dict[str, int] = {
    name: len(tasks) for name, tasks in BENCHMARKS.items()
}
