---
pretty_name: FLEX
license: other
task_categories:
  - visual-question-answering
  - image-to-text
language:
  - en
tags:
  - continual-learning
  - multimodal
  - instruction-tuning
  - mcit
  - expert-routing
size_categories:
  - 100K<n<1M
viewer: false
---

# FLEX

**FLEX** (*Fingerprint-reduced Long-horizon EXpert-routing*) is a 34-task,
long-horizon benchmark for multimodal continual instruction tuning (MCIT). It
reduces task-specific textual fingerprints while retaining a diverse sequence
of classification, captioning, general VQA, document, scientific, medical,
remote-sensing, and financial tasks.

This repository releases the **instruction annotations only**. Images are not
redistributed and remain subject to the licenses and access conditions of the
upstream datasets.

## Files and download

- `FLEX_instructions.zip`: about 21 MiB compressed; 34 task folders and 388,856
  training plus 85,037 test examples.
- Inside the archive: `FLEX/instructions/<Task>/...`, `FLEX/manifest.json`, and
  `FLEX/IMAGE_SOURCES.md`.

```bash
huggingface-cli download yhyet/FLEX FLEX_instructions.zip --repo-type dataset --local-dir .
unzip FLEX_instructions.zip -d /path/to/datasets

export FLEX_ROOT=/path/to/datasets/FLEX
export FLEX_INSTRUCTION_ROOT=$FLEX_ROOT/instructions
```

Direct download: [FLEX_instructions.zip](https://huggingface.co/datasets/yhyet/FLEX/resolve/main/FLEX_instructions.zip)

## Benchmark sequence and image sources

The task order is fixed. Several tasks share one upstream image release; the
same downloaded images can therefore be reused across tasks.

| ID | FLEX task | Upstream image download | Source family |
| ---: | :--- | :--- | :--- |
| 0 | `ImageNet200_1` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) | CoIN |
| 1 | `ImageNet200_2` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) | CoIN |
| 2 | `ImageNet200_3` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) | CoIN |
| 3 | `ImageNet200_4` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) | CoIN |
| 4 | `ImageNet200_5` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) | CoIN |
| 5 | `ArxivQA` | [MMInstruction/ArxivQA](https://huggingface.co/datasets/MMInstruction/ArxivQA/tree/main) | UCIT |
| 6 | `Vizcap` | [VizWiz image-captioning data](https://vizwiz.org/tasks-and-datasets/image-captioning/) | UCIT / CoIN |
| 7 | `IconQA` | [IconQA project](https://iconqa.github.io/) | UCIT |
| 8 | `CLEVR` | [dali-does/clevr-math](https://huggingface.co/datasets/dali-does/clevr-math/tree/main) | UCIT |
| 9 | `Flickr30k` | [UCIT/Flickr30k](https://huggingface.co/datasets/HaiyangGuo/UCIT/tree/main/UCIT/Flickr30k) | UCIT |
| 10 | `ScienceQA` | [official Google Drive folder](https://drive.google.com/drive/folders/16kuhXdM-MOhYcFIyRj91WvnDnjnF-xHw?usp=sharing) | CoIN |
| 11 | `TextVQA` | [train/val images](https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip), [test images](https://dl.fbaipublicfiles.com/textvqa/images/test_images.zip) | CoIN |
| 12 | `GQA` | [GQA images.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip) | CoIN |
| 13 | `VQAv2` | [COCO train2014](http://images.cocodataset.org/zips/train2014.zip), [COCO val2014](http://images.cocodataset.org/zips/val2014.zip) | CoIN |
| 14 | `OCRVQA` | [CoIN-provided Google Drive link](https://drive.google.com/drive/folders/1_GYPY5UkUy7HIcR0zq3ZCFgeZN7BAfm_) | CoIN |
| 15 | `PMCVQA` | [PMC-VQA repository](https://github.com/xiaoman-zhang/PMC-VQA) | TriGap |
| 16 | `DocVQA` | [DocVQA project/download](https://www.docvqa.org/) | TriGap |
| 17 | `ChartQA` | [ChartQA repository](https://github.com/vis-nlp/ChartQA) | TriGap |
| 18 | `InfographicVQA` | [DocVQA project/download](https://www.docvqa.org/) | TriGap |
| 19 | `Roadside` | [RS-VQA repository](https://github.com/GuanRunwei/RS-VQA) | TriGap |
| 20 | `ChemVQA` | [chandrabhuma/ChemVQA-2K](https://huggingface.co/datasets/chandrabhuma/ChemVQA-2K) | TriGap |
| 21 | `FloodNetVQA` | [FloodNet-VQA repository](https://github.com/BinaLab/FloodNet-VQA/tree/main) | TriGap |
| 22 | `AI2D` | [lmms-lab/ai2d](https://huggingface.co/datasets/lmms-lab/ai2d) | FLEX |
| 23 | `AOKVQA` | [HuggingFaceM4/A-OKVQA](https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA) | FLEX |
| 24 | `OKVQA` | [lmms-lab/OK-VQA](https://huggingface.co/datasets/lmms-lab/OK-VQA) | FLEX |
| 25 | `ArtVQA` | [SemArt images](https://researchdata.aston.ac.uk/380/1/SemArt.zip), [ArtVQA annotations](https://github.com/noagarcia/ArtVQA/tree/master/AQUA) | FLEX |
| 26 | `MathVista` | [AI4Math/MathVista](https://huggingface.co/datasets/AI4Math/MathVista) | FLEX |
| 27 | `PathVQA` | [flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa) | FLEX |
| 28 | `PlantVillageVQA` | [SyedNazmusSakib/PlantVillageVQA](https://huggingface.co/datasets/SyedNazmusSakib/PlantVillageVQA) | FLEX |
| 29 | `SLAKE` | [mdwiratathya/SLAKE-vqa-english](https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english) | FLEX |
| 30 | `VQARAD` | [flaviagiammarino/vqa-rad](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) | FLEX |
| 31 | `ACL_OCR` | [MLLM-CL ability/OCR](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/ability/OCR) | MLLM-CL |
| 32 | `TQA` | [MLLM-CL domain/Sci](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/domain/Sci) | MLLM-CL |
| 33 | `StockQA` | [MLLM-CL domain/Fin](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/domain/Fin) | MLLM-CL |

For exact relative paths, environment-variable mapping, and directory layout,
see [`IMAGE_SOURCES.md`](IMAGE_SOURCES.md).

### Internal directory compatibility

Public task names follow the paper: `DocVQA`, `AI2D`, `MathVista`, and
`ACL_OCR`. For compatibility with the released benchmark code, their archive
directories retain the internal names `DocVQA_v2`, `AI2D_v2`,
`MathVista_v2`, and `ACL_OCR_v2`. The archive manifest provides both
`display_name` and the internal `name`. `VQAv2` is the official dataset name
and is unchanged.

## Data format

Training data follows the LLaVA supervised fine-tuning format:

```json
{
  "id": "example-id",
  "image": "relative/path/to/image.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nQuestion ..."},
    {"from": "gpt", "value": "Answer ..."}
  ]
}
```

Test records contain a relative image path, question text, annotation/answer,
and task-specific metadata. Field details vary slightly because FLEX preserves
the native evaluation protocol of each constituent task.

## Sampling

- Deterministic sampling seed: `20260629`.
- Default cap: 10,000 training and 3,000 test examples per task.
- The five disjoint ImageNet shards use 30,000 / 3,000 examples each.
- Smaller source datasets keep all available examples.
- `TQA` replaces the earlier mixed-science alias `DCL_Sci`; `StockQA` reuses
  the earlier `DCL_Fin` split.

## Licenses and responsible use

The archive contains derived instruction annotations, not upstream images.
Before downloading or using images, review each source dataset's license, terms
of access, and intended-use restrictions. Medical and other domain-specific
tasks are research benchmarks and must not be treated as professional advice.

## Citation

Please cite the FLEX/Prism paper when using this benchmark and cite the
constituent datasets whose images or annotations you use. The final FLEX BibTeX
entry will be added with the public paper release.
