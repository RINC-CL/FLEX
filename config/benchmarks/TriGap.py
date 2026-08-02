from ..paths.common import CHECKPOINT_DIR

TRIGAP_INSTRUCTION_DIR = "/path/to/datasets/TriGap/instructions"
TRIGAP_IMAGE_DIR = "/path/to/datasets/TriGap/images"

TRIGAP_TASKS = [
    {
        "cur_task": 0,
        "name": "PMCVQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/PMCVQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/PMCVQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/PMCVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task0_llava",
        "batch_size": 12,
        "image_folder": TRIGAP_IMAGE_DIR,
        "previous_task": None,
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
        "cur_task": 1,
        "name": "DocVQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/DocVQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/DocVQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/DocVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task1_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task0_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "name": "ChartQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ChartQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ChartQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/ChartQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task2_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task1_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 3,
        "name": "IconQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/IconQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/IconQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/IconQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task3_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task2_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 4,
        "name": "InfographicVQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/InfographicVQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/InfographicVQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/InfographicVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task4_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task3_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 5,
        "name": "ArxivQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ArxivQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ArxivQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/ArxivQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task5_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task4_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 6,
        "name": "Roadside",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/Roadside/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/Roadside/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/Roadside/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task6_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task5_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 7,
        "name": "ChemVQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ChemVQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/ChemVQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/ChemVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task7_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task6_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 8,
        "name": "FloodNetVQA",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/FloodNetVQA/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/FloodNetVQA/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/FloodNetVQA/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task8_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task7_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
        "cur_task": 9,
        "name": "CLEVR",
        "train_data_path": f"{TRIGAP_INSTRUCTION_DIR}/CLEVR/train.json",
        "test_data_path": f"{TRIGAP_INSTRUCTION_DIR}/CLEVR/test.json",
        "eval_annotation_path": f"{TRIGAP_INSTRUCTION_DIR}/CLEVR/test.json",
        "output_dir": f"{CHECKPOINT_DIR}/TriGap/Task9_llava",
        "batch_size": 12,
        "previous_task": f"{CHECKPOINT_DIR}/TriGap/Task8_llava",
        "image_folder": TRIGAP_IMAGE_DIR,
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
