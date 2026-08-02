import os
from copy import deepcopy

from ..paths.common import CHECKPOINT_DIR

# CoIN data roots. Environment overrides keep the benchmark portable while the
# defaults point at the shared CoIN installation used by this workspace.
COIN_ROOT = os.path.expanduser(
    os.environ.get("PRISM_COIN_ROOT", "/path/to/datasets/CoIN")
)
COIN_PLAYGROUND_DIR = os.path.expanduser(
    os.environ.get("PRISM_COIN_PLAYGROUND_DIR", f"{COIN_ROOT}/playground")
)
COIN_IMAGE_DIR = os.path.expanduser(
    os.environ.get("PRISM_COIN_IMAGE_DIR", COIN_ROOT)
)

COIN_INSTRUCTION_DIRS = {
    "original": f"{COIN_PLAYGROUND_DIR}/Instructions_Original",
    "diverse": f"{COIN_PLAYGROUND_DIR}/Instructions_Diverse",
    "10type": f"{COIN_PLAYGROUND_DIR}/Instructions_10Type",
    "10type_gqa_instr_eval": f"{COIN_PLAYGROUND_DIR}/Instructions_10Type_GQAInstrEval",
    "10type_textvqa_instr_eval": f"{COIN_PLAYGROUND_DIR}/Instructions_10Type_TextVQAInstrEval",
}
COIN_INSTRUCTION_DIR = COIN_INSTRUCTION_DIRS["original"]

# CoIN benchmark: 8 sequential tasks
# Task0 ``pretrain_mm_mlp_adapter`` is injected at runtime from the active backbone paths.
COIN_TASKS = [
    {
        "cur_task": 0,
        "name": "ScienceQA",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/ScienceQA/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/ScienceQA/test.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/ScienceQA",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task0_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": None,
        "eval": {
            "inference_args": [
                "--mm-text-select-layer", "-1",
                "--single-pred-prompt"
            ],
            "eval_args": [
                "--base-dir", "{eval_annotation_path}",
                "--result-file", "{result_file}",
                "--output-file", "{output_dir}/output.jsonl",
                "--output-result", "{output_dir}/output_result.jsonl",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 1,
        "name": "TextVQA",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/TextVQA/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/TextVQA/val.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/TextVQA/val.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task1_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task0_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--annotation-file", "{eval_annotation_path}",
                "--result-file", "{result_file}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 2,
        "name": "ImageNet",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/ImageNet/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/ImageNet/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task2_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task1_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--test-file", "{test_data_path}",
                "--result-file", "{result_file}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 3,
        "name": "GQA",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/GQA/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/GQA/test.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/GQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task3_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task2_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--annotation-file", "{test_data_path}",
            ],
        }
    },
    {
        "cur_task": 4,
        "name": "VizWiz",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/VizWiz/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/VizWiz/val.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/VizWiz/val.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task4_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task3_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--result-file", "{result_file}",
                "--annotation-file", "{eval_annotation_path}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 5,
        "name": "Grounding",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/Grounding/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/Grounding/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task5_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task4_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--test-file", "{test_data_path}",
                "--result-file", "{result_file}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 6,
        "name": "VQAv2",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/VQAv2/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/VQAv2/val.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/VQAv2/val.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task6_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task5_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--result-file", "{result_file}",
                "--annotation-file", "{eval_annotation_path}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
    {
        "cur_task": 7,
        "name": "OCRVQA",
        "train_data_path": f"{COIN_INSTRUCTION_DIR}/OCRVQA/train.json",
        "test_data_path": f"{COIN_INSTRUCTION_DIR}/OCRVQA/test.json",
        "eval_annotation_path": f"{COIN_INSTRUCTION_DIR}/OCRVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/CoIN/Task7_llava",
        "image_folder": COIN_IMAGE_DIR,
        "previous_task": f"{CHECKPOINT_DIR}/CoIN/Task6_llava",
        "eval": {
            "inference_args": [],
            "eval_args": [
                "--annotation-file", "{eval_annotation_path}",
                "--result-file", "{result_file}",
                "--output-dir", "{output_dir}"
            ],
            "needs_conversion": False,
        }
    },
]


def build_coin_instruction_tasks(instruction_set: str) -> list[dict]:
    """Return the CoIN task sequence backed by one complete instruction variant."""
    key = str(instruction_set).strip().lower()
    if key not in COIN_INSTRUCTION_DIRS:
        raise ValueError(
            f"Unknown CoIN instruction set {instruction_set!r}; "
            f"expected one of {sorted(COIN_INSTRUCTION_DIRS)}"
        )

    source_dir = COIN_INSTRUCTION_DIRS["original"]
    target_dir = COIN_INSTRUCTION_DIRS[key]
    checkpoint_namespace = {
        "original": "CoIN",
        "diverse": "CoIN_Diverse",
        "10type": "CoIN_10Type",
        "10type_gqa_instr_eval": "CoIN_10Type_GQAInstrEval",
        "10type_textvqa_instr_eval": "CoIN_10Type_TextVQAInstrEval",
    }[key]

    def replace_paths(value):
        if isinstance(value, str):
            value = value.replace(source_dir, target_dir)
            return value.replace(
                f"{CHECKPOINT_DIR}/CoIN/",
                f"{CHECKPOINT_DIR}/{checkpoint_namespace}/",
            )
        if isinstance(value, list):
            return [replace_paths(item) for item in value]
        if isinstance(value, dict):
            return {name: replace_paths(item) for name, item in value.items()}
        return value

    tasks = replace_paths(deepcopy(COIN_TASKS))
    for task in tasks:
        task["instruction_set"] = key
    return tasks


COIN_DIVERSE_TASKS = build_coin_instruction_tasks("diverse")
COIN_10TYPE_TASKS = build_coin_instruction_tasks("10type")
COIN_10TYPE_GQA_INSTR_EVAL_TASKS = build_coin_instruction_tasks("10type_gqa_instr_eval")
COIN_10TYPE_TEXTVQA_INSTR_EVAL_TASKS = build_coin_instruction_tasks("10type_textvqa_instr_eval")
