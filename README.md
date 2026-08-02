# Soft Task-as-Class Routing for Multimodal Continual Instruction Tuning

Code and tooling for **FLEX** and soft task-as-class expert routing in multimodal continual instruction tuning (MCIT).

**Paper:** *Beyond Routing Saturation: A Long-Horizon Class-Incremental Perspective on Expert Routing in Multimodal Continual Instruction Tuning*  
**Code:** [RINC-CL/FLEX](https://github.com/RINC-CL/FLEX)  
**FLEX instructions (text JSON):** [Hugging Face · yhyet/FLEX](https://huggingface.co/datasets/yhyet/FLEX)

**Paper main figure:** [open the PDF](docs/assets/images/flex-main-figure.pdf)

> Images are **not** redistributed. Download FLEX instruction JSON from Hugging Face, then obtain images from the original dataset providers (see [`data/FLEX/IMAGE_SOURCES.md`](data/FLEX/IMAGE_SOURCES.md)).

---

## Highlights

- **FLEX** — 34-task long-horizon MCIT benchmark with weakened textual fingerprints (`--benchmark flex`).
- **Soft task-as-class MCIL** — progressive LoRA routing cast as multimodal class-incremental learning so CIL classifiers can plug into MCIT routers.
- **PureLoRA** — controlled progressive-LoRA baseline with multimodal task identification and soft expert composition.
- **Plug-in CIL routers** — HC, HC-SOINN, RanPAC, and DDAS on PureLoRA / DISCO / SAME / HiDe-LLaVA without retraining experts.

---

## Repository layout

| Component | Path | Role |
| :--- | :--- | :--- |
| Entry | `run.py` | `train` / `infer` (+eval) over task indices |
| Benchmarks | `config/benchmarks/` | Task lists, paths, eval hooks (`FLEX.py`, CoIN, UCIT, TriGap) |
| FLEX data docs | `data/FLEX/` | `manifest.json`, image-source guide, checksum |
| Methods | `method/custom/<id>/` | Continual-learning integrations |
| Method defaults | `config/methods/<id>.py` | Hyperparameters, batch sizes, router flags |
| Run defaults | `config/run_config.py` | Default benchmark / GPUs / backbone / method |
| Backbones | `backbone/`, `config/paths/` | LLaVA / InternVL loading |
| Custom PEFT | `PEFT/` | Vendored PEFT (keep in sync with this repo) |

---

## Quick start

### 1. Environment

Python **≥ 3.10** and a CUDA GPU are required.

```bash
conda create -n flex-mcit python=3.10 -y
conda activate flex-mcit
pip install -r requirements.txt
pip install -e ".[train,eval]"
```

See [`requirements/README.md`](requirements/README.md) for CUDA / PyTorch variants.

### 2. Download FLEX instruction JSON (Hugging Face)

Instruction text for all 34 tasks (~21 MB zip; ~293 MB uncompressed):

- Dataset card: https://huggingface.co/datasets/yhyet/FLEX  
- Direct file: https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip  

```bash
# Option A: huggingface Hub CLI
pip install -U huggingface_hub
huggingface-cli download yhyet/FLEX FLEX_instructions.zip --repo-type dataset --local-dir ./downloads

# Option B: wget
wget -O FLEX_instructions.zip \
  https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip

unzip FLEX_instructions.zip -d /path/to/datasets
# → /path/to/datasets/FLEX/instructions/<TaskName>/{train.json,test_3000.json,...}
# → /path/to/datasets/FLEX/manifest.json
# → /path/to/datasets/FLEX/IMAGE_SOURCES.md

export FLEX_ROOT=/path/to/datasets/FLEX
export FLEX_INSTRUCTION_ROOT=$FLEX_ROOT/instructions
```

Optional integrity check (checksum also in [`data/FLEX/FLEX_instructions.sha256`](data/FLEX/FLEX_instructions.sha256)):

```bash
sha256sum FLEX_instructions.zip
# expected: e8da4ed7af4736c63af0cb29fcda526002bb2ae407d81605abf5114f3fd6d4cf
```

### 3. Prepare images

FLEX JSON entries store **relative** image paths. Point four roots at your local copies:

```bash
export PRISM_COIN_ROOT=/path/to/datasets/CoIN
export PRISM_UCIT_ROOT=/path/to/datasets/UCIT/UCIT
export PRISM_TRIGAP_IMAGE_ROOT=/path/to/datasets/TriGap/images
export PRISM_MLLM_CL_ROOT=/path/to/datasets/MLLM-CL
```

Full per-task mapping, example paths, and layout tips: **[`data/FLEX/IMAGE_SOURCES.md`](data/FLEX/IMAGE_SOURCES.md)**.

### 4. Backbones

Edit `config/paths/llava_paths.py` and/or `config/paths/internvl_paths.py` to local checkpoints, or set paths via your usual layout. Choose backbone with `--backbone llava` / `internvl`.

### 5. Run

```bash
# Train PureLoRA Base on FLEX (example: first few tasks)
python run.py train 0 1 2 --benchmark flex --method purelora --backbone llava --gpus 0,1,2,3

# After the full 0–33 sequence, evaluate with the final checkpoint
python run.py infer 0 1 2 --benchmark flex --method purelora --backbone llava \
  --checkpoint-task 33 --gpus 0

# Plug-in router (reuse the same host experts)
python run.py infer 0 1 2 --benchmark flex --method purelora_ranpac --backbone llava \
  --checkpoint-task 33 --gpus 0
```

Defaults live in `config/run_config.py` (CLI overrides config).

---

## FLEX at a glance

| | |
| :--- | :--- |
| Tasks | 34 (IDs `0`–`33`) |
| Train / test (caps) | up to 10k / 3k per task (ImageNet shards: 30k / 3k) |
| Totals in this release | **388,856** train · **85,037** test |
| CLI | `--benchmark flex` |
| Config | `config/benchmarks/FLEX.py` |
| Text package | [HF `FLEX_instructions.zip`](https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip) |
| Manifest | [`data/FLEX/manifest.json`](data/FLEX/manifest.json) |

Task order (0→33): ImageNet200_1…5 → ArxivQA → Vizcap → IconQA → CLEVR → Flickr30k → ScienceQA → TextVQA → GQA → VQAv2 → OCRVQA → PMCVQA → DocVQA → ChartQA → InfographicVQA → Roadside → ChemVQA → FloodNetVQA → AI2D → AOKVQA → OKVQA → ArtVQA → MathVista → PathVQA → PlantVillageVQA → SLAKE → VQARAD → ACL_OCR → TQA → StockQA.

The public names above follow the paper. For compatibility with existing
benchmark code, the four corresponding instruction directories retain their
internal `_v2` names (`DocVQA_v2`, `AI2D_v2`, `MathVista_v2`, `ACL_OCR_v2`).

Also supported for comparison: CoIN (`coin`), UCIT (`ucit`), TriGap (`trigap`).

---

## Methods (paper setting)

### Hosts

| Host | `--method` | Notes |
| :--- | :--- | :--- |
| PureLoRA | `purelora` | Progressive-LoRA baseline |
| DISCO | `disco` | Freeze mm projector for the main FLEX setting |
| SAME | `same` | Fixed expert-pool MoE |
| HiDe-LLaVA | `hide_llava` | Hierarchical top / remain LoRA (`delta_mean` + soft top in main tables) |

### Routers (`<host>_<router>`)

| Router | PureLoRA | DISCO | SAME | HiDe-LLaVA |
| :--- | :--- | :--- | :--- | :--- |
| HC | `purelora_hc` | `disco_hc` | `same_hc` | `hide_llava_hc` |
| HC-SOINN | `purelora_hcsoinn` | `disco_hcsoinn` | `same_hcsoinn` | `hide_llava_hcsoinn` |
| RanPAC | `purelora_ranpac` | `disco_ranpac` | `same_ranpac` | `hide_llava_ranpac` |
| DDAS | `purelora_ddas` | `disco_ddas` | `same_ddas` | `hide_llava_ddas` |

Other baselines (`moelora`, `olora`, `ewc`, `ft_lora`, `replay_lora`, `zeroshot`, …) are integrated for broader comparison.

---

## How to Run

Task IDs are indices in `config/benchmarks/<benchmark>.py`. Stage *k* resumes from the checkpoint of stage *k*−1.

### Train

```bash
# Train PureLoRA Base on FLEX (example: first few tasks)
python run.py train 0 1 2 --benchmark flex --method purelora --backbone llava --gpus 0,1,2,3

# Continue later tasks after interruption
python run.py train 10 11 12 --benchmark flex --method purelora --backbone llava --gpus 0,1,2,3
```

Multi-GPU training uses DeepSpeed via `run.py`. Optional accelerated in-process carry-over is available as `--accel-train` (contiguous task order required).

### Infer + evaluate

```bash
# Evaluate after the full sequence (set checkpoint stage / task in config or CLI)
python run.py infer 0 1 2 --benchmark flex --method purelora --backbone llava \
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
# After PureLoRA Base training on FLEX
python run.py infer 0 1 2 --benchmark flex --method purelora_ranpac --backbone llava \
  --checkpoint-task 33 --gpus 0
```

Router-specific hyperparameters live in `config/methods/<method>.py` (temperatures, modality fusion, DDAS autoencoder settings, etc.).

---

## Reproducing the Main FLEX Experiments (Checklist)

1. Install deps; set backbone paths.  
2. Download **FLEX_instructions.zip** from Hugging Face; set `FLEX_INSTRUCTION_ROOT`.  
3. Prepare image roots; verify a few `image_root / relative_path` joins.  
4. Train hosts: `purelora`, `disco`, `same`, `hide_llava` on `--benchmark flex` (tasks `0`–`33`).  
5. Run Base + 16 host×router evaluations (20 configs in the main table).  
6. HiDe-LLaVA: corrected remain protocol (`delta_mean` + soft top) documented in the paper appendix.  
7. DISCO: keep the multimodal projector frozen across the sequence.

Detailed protocols, ablations, and additional analyses are described in the paper and supplementary material.

---

## License

Code is released under the [MIT License](LICENSE).

FLEX **instruction JSON** is a derived research release; **images** remain under their original dataset licenses and must be obtained separately.

---

## Acknowledgments

We thank the authors and maintainers of CoIN, UCIT / HiDe-LLaVA, TriGap / SAME, DISCO, LLaVA, InternVL, MLLM-CL, and related CIL router literature (HC / HC-SOINN, RanPAC, DDAS).
