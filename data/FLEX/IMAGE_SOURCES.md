# FLEX image sources and layout

FLEX releases instruction JSON only. Every `image` field is relative to one of
four image roots. Download images from the upstream sources in the dataset card
and preserve (or symlink) the prefixes shown below.

## Image-root environment variables

| Environment variable | Example root | FLEX tasks |
| :--- | :--- | :--- |
| `PRISM_COIN_ROOT` | `/path/to/datasets/CoIN` | ImageNet shards, Vizcap, CoIN tasks, and FLEX-native VQA tasks |
| `PRISM_UCIT_ROOT` | `/path/to/datasets/UCIT/UCIT` | ArxivQA, IconQA, CLEVR, Flickr30k |
| `PRISM_TRIGAP_IMAGE_ROOT` | `/path/to/datasets/TriGap/images` | Seven TriGap-derived tasks |
| `PRISM_MLLM_CL_ROOT` | `/path/to/datasets/MLLM-CL` | ACL_OCR, TQA, StockQA |

The release-side benchmark config is `config/benchmarks/FLEX.py`. Set
`FLEX_INSTRUCTION_ROOT` to the extracted `FLEX/instructions` directory.

## Reusable benchmark releases

These four releases cover most FLEX image trees or point to their original
providers:

- [CoIN dataset/instructions](https://huggingface.co/datasets/Zacks-Chen/CoIN/tree/main)
  and [CoIN image-download table](https://github.com/zackschen/CoIN#dataset).
- [UCIT benchmark](https://huggingface.co/datasets/HaiyangGuo/UCIT) and
  [HiDe-LLaVA image-download table](https://github.com/Ghy0501/HiDe-LLaVA#ucit-benchmark).
- [TriGap benchmark](https://huggingface.co/datasets/JuntaoTang/TriGap/tree/main),
  whose dataset card lists all ten upstream image providers.
- [MLLM-CL benchmark](https://huggingface.co/datasets/MLLM-CL/MLLM-CL),
  including `ability/OCR`, `domain/Sci`, and `domain/Fin`.

## Upstream downloads by FLEX task

| FLEX task(s) | Image download |
| :--- | :--- |
| `ImageNet200_1`–`ImageNet200_5` | [ImageNet / ILSVRC](https://image-net.org/challenges/LSVRC/index.php) |
| `ArxivQA` | [MMInstruction/ArxivQA](https://huggingface.co/datasets/MMInstruction/ArxivQA/tree/main) |
| `Vizcap` | [VizWiz image-captioning data](https://vizwiz.org/tasks-and-datasets/image-captioning/) |
| `IconQA` | [IconQA project](https://iconqa.github.io/) |
| `CLEVR` | [dali-does/clevr-math](https://huggingface.co/datasets/dali-does/clevr-math/tree/main) |
| `Flickr30k` | [UCIT/Flickr30k](https://huggingface.co/datasets/HaiyangGuo/UCIT/tree/main/UCIT/Flickr30k) |
| `ScienceQA` | [official Google Drive folder](https://drive.google.com/drive/folders/16kuhXdM-MOhYcFIyRj91WvnDnjnF-xHw?usp=sharing) |
| `TextVQA` | [train/val](https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip), [test](https://dl.fbaipublicfiles.com/textvqa/images/test_images.zip) |
| `GQA` | [images.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip) |
| `VQAv2` | [COCO train2014](http://images.cocodataset.org/zips/train2014.zip), [COCO val2014](http://images.cocodataset.org/zips/val2014.zip) |
| `OCRVQA` | [Google Drive link from CoIN](https://drive.google.com/drive/folders/1_GYPY5UkUy7HIcR0zq3ZCFgeZN7BAfm_) |
| `PMCVQA` | [PMC-VQA](https://github.com/xiaoman-zhang/PMC-VQA) |
| `DocVQA` | [DocVQA](https://www.docvqa.org/) |
| `ChartQA` | [ChartQA](https://github.com/vis-nlp/ChartQA) |
| `InfographicVQA` | [DocVQA](https://www.docvqa.org/) |
| `Roadside` | [RS-VQA](https://github.com/GuanRunwei/RS-VQA) |
| `ChemVQA` | [ChemVQA-2K](https://huggingface.co/datasets/chandrabhuma/ChemVQA-2K) |
| `FloodNetVQA` | [FloodNet-VQA](https://github.com/BinaLab/FloodNet-VQA/tree/main) |
| `AI2D` | [lmms-lab/ai2d](https://huggingface.co/datasets/lmms-lab/ai2d) |
| `AOKVQA` | [HuggingFaceM4/A-OKVQA](https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA) |
| `OKVQA` | [lmms-lab/OK-VQA](https://huggingface.co/datasets/lmms-lab/OK-VQA) |
| `ArtVQA` | [SemArt images](https://researchdata.aston.ac.uk/380/1/SemArt.zip), [AQUA annotations](https://github.com/noagarcia/ArtVQA/tree/master/AQUA) |
| `MathVista` | [AI4Math/MathVista](https://huggingface.co/datasets/AI4Math/MathVista) |
| `PathVQA` | [flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa) |
| `PlantVillageVQA` | [SyedNazmusSakib/PlantVillageVQA](https://huggingface.co/datasets/SyedNazmusSakib/PlantVillageVQA) |
| `SLAKE` | [mdwiratathya/SLAKE-vqa-english](https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english) |
| `VQARAD` | [flaviagiammarino/vqa-rad](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) |
| `ACL_OCR` | [MLLM-CL ability/OCR](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/ability/OCR) |
| `TQA` | [MLLM-CL domain/Sci](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/domain/Sci) |
| `StockQA` | [MLLM-CL domain/Fin](https://huggingface.co/datasets/MLLM-CL/MLLM-CL/tree/main/domain/Fin) |

## Per-task path check

After arranging the downloads, joining the image root and the example relative
path must produce a readable file.

| ID | Task | Root | Example relative path | Train | Test |
| ---: | :--- | :--- | :--- | ---: | ---: |
| 0 | `ImageNet200_1` | `PRISM_COIN_ROOT` | `ImageNet_withlabel/ImageNet-1K/train/n01440764/n01440764_10074.JPEG` | 30000 | 3000 |
| 1 | `ImageNet200_2` | `PRISM_COIN_ROOT` | `ImageNet_withlabel/ImageNet-1K/train/n02097474/n02097474_10124.JPEG` | 30000 | 3000 |
| 2 | `ImageNet200_3` | `PRISM_COIN_ROOT` | `ImageNet_withlabel/ImageNet-1K/train/n02669723/n02669723_10007.JPEG` | 30000 | 3000 |
| 3 | `ImageNet200_4` | `PRISM_COIN_ROOT` | `ImageNet_withlabel/ImageNet-1K/train/n03532672/n03532672_10823.JPEG` | 30000 | 3000 |
| 4 | `ImageNet200_5` | `PRISM_COIN_ROOT` | `ImageNet_withlabel/ImageNet-1K/train/n04243546/n04243546_10045.JPEG` | 30000 | 3000 |
| 5 | `ArxivQA` | `PRISM_UCIT_ROOT` | `ArxivQA/images/1508.03067_0.jpg` | 10000 | 3000 |
| 6 | `Vizcap` | `PRISM_COIN_ROOT` | `VizWiz/train/VizWiz_train_00000291.jpg` | 10000 | 3000 |
| 7 | `IconQA` | `PRISM_UCIT_ROOT` | `IconQA/iconqa_data/iconqa/train/fill_in_blank/34550/image.png` | 10000 | 3000 |
| 8 | `CLEVR` | `PRISM_UCIT_ROOT` | `CLEVR/images/train/CLEVR_train_037571.png` | 10000 | 3000 |
| 9 | `Flickr30k` | `PRISM_UCIT_ROOT` | `Flickr30k/train/823425327.jpg` | 10000 | 3000 |
| 10 | `ScienceQA` | `PRISM_COIN_ROOT` | `ScienceQA/images/train/1/image.png` | 10000 | 3000 |
| 11 | `TextVQA` | `PRISM_COIN_ROOT` | `TextVQA/train_images/006d10667d17b924.jpg` | 10000 | 3000 |
| 12 | `GQA` | `PRISM_COIN_ROOT` | `GQA/images/2410353.jpg` | 10000 | 3000 |
| 13 | `VQAv2` | `PRISM_COIN_ROOT` | `COCO2014/train2014/COCO_train2014_000000524311.jpg` | 10000 | 3000 |
| 14 | `OCRVQA` | `PRISM_COIN_ROOT` | `OCR-VQA/images/B00O80WCHC.jpg` | 10000 | 3000 |
| 15 | `PMCVQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `PMCVQA/PMC7898375_FIG4.jpg` | 10000 | 3000 |
| 16 | `DocVQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `DocVQA/spdocvqa_images/xnbl0037_1.png` | 10000 | 3000 |
| 17 | `ChartQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `ChartQA/train_0020952.jpg` | 10000 | 2500 |
| 18 | `InfographicVQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `InfographicVQA/20471.jpeg` | 10000 | 2801 |
| 19 | `Roadside` | `PRISM_TRIGAP_IMAGE_ROOT` | `Roadside/train_img/1784_fa2sd4adatasetWest152_420_1621245269_1621245419_268_obstacle.jpg` | 10000 | 3000 |
| 20 | `ChemVQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `ChemVQA/train/mol_1684.png` | 10000 | 3000 |
| 21 | `FloodNetVQA` | `PRISM_TRIGAP_IMAGE_ROOT` | `FloodNetVQA/train_images/10165.JPG` | 5898 | 1833 |
| 22 | `AI2D` | `PRISM_COIN_ROOT` | `AI2D/all_0000002.jpg` | 1926 | 481 |
| 23 | `AOKVQA` | `PRISM_COIN_ROOT` | `AOKVQA/all_0000000.jpg` | 10000 | 3000 |
| 24 | `OKVQA` | `PRISM_COIN_ROOT` | `OKVQA/all_0000001.jpg` | 4037 | 1009 |
| 25 | `ArtVQA` | `PRISM_COIN_ROOT` | `ArtVQA/train_0000017.jpg` | 10000 | 3000 |
| 26 | `MathVista` | `PRISM_COIN_ROOT` | `MathVista/all_0000000.jpg` | 500 | 500 |
| 27 | `PathVQA` | `PRISM_COIN_ROOT` | `PathVQA/train_0000000.jpg` | 10000 | 3000 |
| 28 | `PlantVillageVQA` | `PRISM_COIN_ROOT` | `PlantVillageVQA/train_0000003.JPG` | 10000 | 3000 |
| 29 | `SLAKE` | `PRISM_COIN_ROOT` | `SLAKE/train_0000000.jpg` | 4890 | 1052 |
| 30 | `VQARAD` | `PRISM_COIN_ROOT` | `VQARAD/train_0000000.jpg` | 1792 | 451 |
| 31 | `ACL_OCR` | `PRISM_MLLM_CL_ROOT` | `OCR/images/Monkey_150k/DUE_Benchmark/DocVQA/pngs/xnvd0227_27.png` | 1976 | 461 |
| 32 | `TQA` | `PRISM_MLLM_CL_ROOT` | `Sci/images/TQA_parts_leaf_3137_4.png` | 7837 | 1949 |
| 33 | `StockQA` | `PRISM_MLLM_CL_ROOT` | `Fin/images/train/2.png` | 10000 | 3000 |

## Important extraction notes

- CoIN calls the ImageNet tree `ImageNet_withlabel/ImageNet-1K`; create that
  directory or a symlink after downloading ILSVRC images.
- UCIT supplies Flickr30k image archives directly. ArxivQA, IconQA, and CLEVR
  images come from the upstream links in the dataset card.
- TriGap's Hugging Face repository contains instruction JSON, not a combined
  image archive. Download the seven relevant image datasets separately and
  place them below `TriGap/images`.
- MLLM-CL stores OCR images in seven tar shards. `Sci/images.tar` supplies TQA,
  and `Fin/images.tar` supplies StockQA.
- The FLEX-native image directories (`AI2D`, `AOKVQA`, etc.) are normalized
  export layouts. Download upstream data and arrange or symlink the images to
  match the relative paths in the released JSON.

## Internal directory names

The public task names are `DocVQA`, `AI2D`, `MathVista`, and `ACL_OCR`.
Their instruction directories retain the implementation identifiers
`DocVQA_v2`, `AI2D_v2`, `MathVista_v2`, and `ACL_OCR_v2` so that existing
benchmark code continues to work. `VQAv2` is an official dataset name and is
not an internal version suffix.
