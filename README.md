# Anonymous Code Release (AAAI Submission)

This repository accompanies an anonymous AAAI submission on **expert routing** in multimodal continual instruction tuning (MCIT).

**Paper contributions (high level)**
- **FLEX**: a 34-task long-horizon MCIT benchmark with weakened textual fingerprints (code name: `tfpv3`).
- **Soft task-as-class MCIL**: progressive LoRA routing formulated as multimodal class-incremental learning, so CIL classifiers can plug into MCIT routers.
- **PureLoRA**: a controlled progressive-LoRA baseline with multimodal task identification and soft expert composition.
- **Plug-in CIL routers**: HC, HC-SOINN, RanPAC, and DDAS transferred into PureLoRA, DISCO, SAME, and HiDe-LLaVA without changing trained experts or generation.

> **Anonymity.** This README intentionally omits author names, affiliations, emails, personal repositories, and project websites. Please do not request identity-revealing information during review.

---

## Repository Overview

A single entry point (`run.py`) orchestrates sequential task training, inference, and evaluation across multiple MCIT benchmarks and methods.

| Component | Path | Role |
| :--- | :--- | :--- |
| Entry | `run.py` | `train` / `infer` (+eval) over task indices |
| Benchmarks | `config/benchmarks/` | Task lists, data paths, eval hooks |
| Methods | `method/custom/<id>/` | Continual-learning integrations |
| Method defaults | `config/methods/<id>.py` | Hyperparameters, batch sizes, router flags |
| Run defaults | `config/run_config.py` | Default benchmark / GPUs / backbone / method |
| Backbones | `backbone/`, `config/paths/` | LLaVA / InternVL loading & local model paths |
| Custom PEFT | `PEFT/` | Vendored PEFT (do not replace with a mismatched PyPI-only install) |

Large artifacts are excluded via `.gitignore` (e.g. `results/`, `checkpoints/`, `data/`, `experiments/`, logs, and local paper drafts).

---

## Environment Setup

Python **≥ 3.10** and a CUDA GPU are required.

### Conda / pip setup (recommended)

From the repository root:

```bash
conda create -n prism python=3.10 -y
conda activate prism
pip install -r requirements.txt
pip install -e ".[train,eval]"
```

See [`requirements/README.md`](requirements/README.md) for CUDA / PyTorch variants and optional flash-attn notes.

```bash
python -c "import torch; import transformers; import deepspeed; print(torch.__version__, transformers.__version__)"
```

### Shared hosts (system PyTorch / vLLM)

If system packages must not be upgraded:

```bash
python3 -m venv .venv --system-site-packages --prompt prism
source .venv/bin/activate
python -m pip install -U pip wheel
python -m pip install "setuptools>=77.0.3,<81.0.0"
python -m pip install -r requirements/train.txt -r requirements/eval.txt \
  -c requirements/constraints-system.txt
python -m pip install -e ".[train,eval]" --no-deps \
  -c requirements/constraints-system.txt
# optional: patch local accelerate if needed
```

---

## Paths and Configuration

1. **Backbones.** Edit `config/paths/llava_paths.py` and/or `config/paths/internvl_paths.py` to point to local LLaVA / InternVL / CLIP checkpoints. Select the backbone in `config/run_config.py` (`llava` or `internvl`) or via CLI `--backbone`.
2. **Benchmarks.** Set image / instruction roots in `config/benchmarks/<benchmark>.py`. For FLEX (`tfpv3`), prefer environment overrides such as `TFPV3_INSTRUCTION_ROOT` where supported, and replace any absolute local paths with your own data layout.
3. **Run defaults.** Tune `config/run_config.py` (benchmark, GPUs, method, precision, W&B). CLI flags override config defaults.

Quick sanity check (base MLLM only):

```bash
python run.py infer 0 --method zeroshot --backbone llava
```

---

## Benchmarks

| Benchmark (paper / common name) | `--benchmark` | #Tasks | Notes |
| :--- | :--- | :---: | :--- |
| **FLEX** (main paper) | `tfpv3` | 34 | Fingerprint-reduced long-horizon setting used in the main tables |
| CoIN | `coin` | 8 | Established MCIT benchmark |
| UCIT | `ucit` | 6 | Established MCIT benchmark |
| TriGap | `trigap` | 10 | Established MCIT benchmark |
| Earlier FLEX drafts | `tfp`, `tfpv2` | 40 / 35 | Development predecessors; prefer `tfpv3` for paper reproduction |

A benchmark typically needs an **image folder** and an **instruction folder**. JSON files reference relative image paths, so the on-disk layout must match.

For small debug splits, sample instruction JSON with a `_sub` suffix and set `"use_sub_dataset": true` in `config/run_config.py` (UCIT path rewriting is supported in code).

### FLEX data layout (`tfpv3`)

Prepare a 34-task instruction tree (dataset names follow `config/benchmarks/TFPv3.py`), for example:

```text
<FLEX_ROOT>/
  instructions/
    ImageNet200_1/{train.json,test_3000.json}
    ...
    Vizcap/ ...
    Flickr30k/ ...
    ...
  # plus image roots referenced by each task
```

Point the benchmark config (and any related CoIN / MLLM-CL image roots used by individual tasks) to your local copies. FLEX keeps native per-dataset metrics and uses long-horizon evaluation after the full sequence.

---

## Methods for the Paper Experiments

Select a method with `--method <id>` (folder under `method/custom/<id>/`).

### Host MCIT frameworks

| Host | `--method` (Base) | Role in the paper |
| :--- | :--- | :--- |
| PureLoRA | `purelora` | Controlled progressive-LoRA baseline |
| DISCO | `disco` | Progressive LoRA host (**freeze mm projector** for the main FLEX setting) |
| SAME | `same` | Fixed expert-pool MoE host |
| HiDe-LLaVA | `hide_llava` | Hierarchical top / remain LoRA host (`delta_mean` + soft top in main tables) |

### Plug-in CIL routers

Routers replace only first-stage task scoring. Naming pattern: `<host>_<router>`.

| Router | PureLoRA | DISCO | SAME | HiDe-LLaVA |
| :--- | :--- | :--- | :--- | :--- |
| HC | `purelora_hc` | `disco_hc` | `same_hc` | `hide_llava_hc` |
| HC-SOINN | `purelora_hcsoinn` | `disco_hcsoinn` | `same_hcsoinn` | `hide_llava_hcsoinn` |
| RanPAC | `purelora_ranpac` | `disco_ranpac` | `same_ranpac` | `hide_llava_ranpac` |
| DDAS | `purelora_ddas` | `disco_ddas` | `same_ddas` | `hide_llava_ddas` |

Additional method IDs exist for ablations (e.g. projector freeze variants, FFN-only PureLoRA). Use the Base / CIL IDs above for the main paper tables.

---

## How to Run

Task IDs are indices in `config/benchmarks/<benchmark>.py`. Stage *k* resumes from the checkpoint of stage *k*−1.

### Train

```bash
# Example: PureLoRA Base on FLEX, tasks 0–33
python run.py train 0 1 2 --benchmark tfpv3 --method purelora --backbone llava --gpus 0,1,2,3

# Continue later tasks after interruption
python run.py train 10 11 12 --benchmark tfpv3 --method purelora --backbone llava --gpus 0,1,2,3
```

Multi-GPU training uses DeepSpeed via `run.py`. Optional accelerated in-process carry-over is available as `--accel-train` (contiguous task order required).

### Infer + evaluate

```bash
# Evaluate after the full sequence (set checkpoint stage / task in config or CLI)
python run.py infer 0 1 2 --benchmark tfpv3 --method purelora --backbone llava \
  --checkpoint-task 33 --gpus 0
```

Useful knobs (see `python run.py train -h` / `infer -h`):

- `--method`, `--benchmark`, `--backbone`, `--gpus`
- Inference checkpoint: `--checkpoint-task`, `--checkpoint-suffix`, `--stage`
- Precision: train / infer bf16–fp16 / 4bit–8bit options in `config/run_config.py` and CLI

Outputs land under `results/` and `checkpoints/` (gitignored). Routing metrics (`R`, `G`) and MacroScore (`M`) are computed from per-task eval artifacts as described in the paper.

### Example: CIL router transfer

Train (or reuse) a host checkpoint, then run inference with a router method that shares the same experts:

```bash
# After PureLoRA Base training on tfpv3
python run.py infer 0 1 2 --benchmark tfpv3 --method purelora_ranpac --backbone llava \
  --checkpoint-task 33 --gpus 0
```

Router-specific hyperparameters live in `config/methods/<method>.py` (temperatures, modality fusion, DDAS autoencoder settings, etc.).

---

## Other Supported Baselines

The codebase also integrates common MCIT / CL methods for broader comparison (not all appear in the main paper table):

| `--method` | Notes |
| :--- | :--- |
| `moelora` | MoE-style LoRA (CoIN) |
| `olora` / `smolora` / `clmoe` / `modal_prompt` / `ewc` | Additional continual adapters / regularizers |
| `ft_lora` / `replay_lora` | Plain / replay LoRA |
| `zeroshot` | Base MLLM without continual adapters |

To add a method, implement `method/custom/<your_method>/integration.py` and register with `@CLMethodFactory.register("your_method")`.

---

## Reproducing the Main FLEX Experiments (Checklist)

1. Install the environment and set backbone paths.
2. Prepare FLEX data and wire `tfpv3` paths (no absolute lab paths).
3. Train Base hosts: `purelora`, `disco`, `same`, `hide_llava` on `--benchmark tfpv3`.
4. Build / inject CIL routers and evaluate the 16 host×router combinations (plus Bases → 20 configurations in the main table).
5. For HiDe-LLaVA main-table numbers, use the corrected remain protocol (`delta_mean` + soft top) documented in the paper appendix.
6. For DISCO main-table numbers, keep the multimodal projector frozen across the continual sequence.

Detailed protocols, ablations, and additional analyses are described in the anonymous paper and supplementary material.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Third-party Acknowledgments

We thank the authors and maintainers of public MCIT benchmarks and reference implementations that this codebase builds upon, including CoIN, UCIT / HiDe-LLaVA, TriGap / SAME, DISCO, LLaVA, InternVL, and related CIL router literature (HC / HC-SOINN, RanPAC, DDAS). Please cite those works when using the corresponding components.
