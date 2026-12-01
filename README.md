# [AAAI 2027] FLEX: Soft Task-as-Class Routing for Multimodal Continual Instruction Tuning

**Beyond Routing Saturation: A Long-Horizon Class-Incremental Perspective on Expert Routing in Multimodal Continual Instruction Tuning**

This repository contains the official implementation of **FLEX**
(*Fingerprint-reduced Long-horizon EXpert-routing*), a 34-task benchmark and
training toolkit for multimodal continual instruction tuning (MCIT).

- **Paper:** [arXiv](https://arxiv.org/abs/2608.01437) · [PDF](https://arxiv.org/pdf/2608.01437)
- **Code:** [RINC-CL/FLEX](https://github.com/RINC-CL/FLEX)
- **FLEX instruction data:** [Hugging Face · yhyet/FLEX](https://huggingface.co/datasets/yhyet/FLEX)
- **Figure PDF:** [open the high-resolution figure](docs/assets/images/flex-main-figure.pdf)

[![FLEX main figure](docs/assets/images/flex-main-figure.png)](docs/assets/images/flex-main-figure.pdf)

The repository releases instruction JSON only. Images are not redistributed;
download them from the original dataset providers listed in
[`data/FLEX/IMAGE_SOURCES.md`](data/FLEX/IMAGE_SOURCES.md).

## News

- **2026-12-01:** FLEX has been accepted to [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/)!

## What is included

- The FLEX benchmark configuration (`--benchmark flex`) and evaluation code.
- Progressive-LoRA hosts: PureLoRA, DISCO, SAME, and HiDe-LLaVA.
- CIL router integrations: HC, HC-SOINN, RanPAC, and DDAS.
- The FLEX v1.0.1 instruction manifest, checksum, and image-layout guide.

FLEX is the only benchmark release in this repository. The task order is fixed
from ID 0 to 33:

`ImageNet200_1`–`ImageNet200_5`, `ArxivQA`, `Vizcap`, `IconQA`, `CLEVR`,
`Flickr30k`, `ScienceQA`, `TextVQA`, `GQA`, `VQAv2`, `OCRVQA`, `PMCVQA`,
`DocVQA`, `ChartQA`, `InfographicVQA`, `Roadside`, `ChemVQA`, `FloodNetVQA`,
`AI2D`, `AOKVQA`, `OKVQA`, `ArtVQA`, `MathVista`, `PathVQA`,
`PlantVillageVQA`, `SLAKE`, `VQARAD`, `ACL_OCR`, `TQA`, and `StockQA`.

## Repository layout

| Path | Purpose |
| :--- | :--- |
| `run.py` | Training and inference entry point |
| `config/benchmarks/FLEX.py` | FLEX task list, paths, and evaluation hooks |
| `data/FLEX/` | Manifest, checksum, dataset card, and image-source guide |
| `config/methods/` | Method defaults and hyperparameters |
| `method/custom/` | Continual-learning method integrations |
| `backbone/` and `PEFT/` | Backbone loading and PEFT components |

## Installation

Python **≥ 3.10** and a CUDA-capable GPU are recommended.

```bash
conda create -n flex-mcit python=3.10 -y
conda activate flex-mcit
pip install -r requirements.txt
pip install -e ".[train,eval]"
```

See [`requirements/README.md`](requirements/README.md) for PyTorch and CUDA
variants. Set the local model paths in `config/paths/` before training.

## Download FLEX instructions

The instruction package contains all 34 tasks (about 21 MiB compressed).

```bash
pip install -U huggingface_hub
huggingface-cli download yhyet/FLEX FLEX_instructions.zip \
  --repo-type dataset --local-dir ./downloads
unzip downloads/FLEX_instructions.zip -d /path/to/datasets

export FLEX_ROOT=/path/to/datasets/FLEX
export FLEX_INSTRUCTION_ROOT=$FLEX_ROOT/instructions
```

Direct download: [FLEX_instructions.zip](https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip)

Verify the archive when needed:

```bash
sha256sum FLEX_instructions.zip
# e8da4ed7af4736c63af0cb29fcda526002bb2ae407d81605abf5114f3fd6d4cf
```

## Prepare images

FLEX records store relative image paths. Set the four image roots to your local
copies, then follow the per-task links and path examples in
[`data/FLEX/IMAGE_SOURCES.md`](data/FLEX/IMAGE_SOURCES.md).

```bash
export PRISM_COIN_ROOT=/path/to/datasets/CoIN
export PRISM_UCIT_ROOT=/path/to/datasets/UCIT/UCIT
export PRISM_TRIGAP_IMAGE_ROOT=/path/to/datasets/TriGap/images
export PRISM_MLLM_CL_ROOT=/path/to/datasets/MLLM-CL
```

The image-source guide links the upstream CoIN, UCIT, TriGap, MLLM-CL, and
individual dataset releases. Check each upstream license before use.

## Run FLEX

Task IDs are indices in `config/benchmarks/FLEX.py`.

```bash
# Train PureLoRA on the first tasks as a smoke test
python run.py train 0 1 2 --benchmark flex --method purelora \
  --backbone llava --gpus 0,1,2,3

# Evaluate a checkpoint after the full sequence
python run.py infer 0 1 2 --benchmark flex --method purelora \
  --backbone llava --checkpoint-task 33 --gpus 0

# Run a router using the same host experts
python run.py infer 0 1 2 --benchmark flex --method purelora_ranpac \
  --backbone llava --checkpoint-task 33 --gpus 0
```

Available host methods include `purelora`, `disco`, `same`, and `hide_llava`.
Router variants use the `<host>_<router>` naming convention, for example
`purelora_hc`, `purelora_hcsoinn`, `purelora_ranpac`, and `purelora_ddas`.
Use `python run.py train -h` and `python run.py infer -h` for all options.

Outputs are written to the gitignored `results/` and `checkpoints/`
directories.

## Citation

If you use FLEX in your research, please cite our paper:

```bibtex
@inproceedings{yi2027flex,
  title     = {Beyond Routing Saturation: A Long-Horizon Class-Incremental Perspective on Expert Routing in Multimodal Continual Instruction Tuning},
  author    = {Yi, Huiyu and Xu, Yongqi and Zhang, Bogang and Tu, Dunwei and Xu, Zhiming and Xie, Zhen-Hao and Xu, Baile and Shen, Furao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2608.01437},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url       = {https://arxiv.org/abs/2608.01437}
}
```

## License

Code is released under the [MIT License](LICENSE). FLEX instruction JSON is a
derived research release; images remain under their original dataset licenses.
