"""Known-missing image paths and helpers (aligned with my_MCIT dataset handling)."""
from __future__ import annotations

import os
from typing import Iterable

# VizWiz images that cannot be downloaded in the CoIN snapshot (see my_MCIT).
VIZWIZ_MISSING_IMAGES: frozenset[str] = frozenset(
    {
        "VizWiz/train/VizWiz_train_00004170.jpg",
    }
)

OCRVQA_MISSING_IMAGES: frozenset[str] = frozenset(
    {
        "OCR-VQA/images/1421539896.jpg",
        "OCR-VQA/images/141393394.jpg",
        "OCR-VQA/images/316881791.jpg",
        "OCR-VQA/images/140445692.jpg",
        "OCR-VQA/images/142153990X.jpg",
        "OCR-VQA/images/689852649.jpg",
    }
)

KNOWN_MISSING_IMAGES: frozenset[str] = VIZWIZ_MISSING_IMAGES | OCRVQA_MISSING_IMAGES

# CoIN JSON uses ImageNet_withlabel/{train,val}/... but images live under ImageNet-1K/.
IMAGENET_PATH_ALIASES: tuple[tuple[str, str], ...] = (
    ("ImageNet_withlabel/train/", "ImageNet_withlabel/ImageNet-1K/train/"),
    ("ImageNet_withlabel/val/", "ImageNet_withlabel/ImageNet-1K/val/"),
)


def normalize_image_file(image_file: str) -> str:
    rel = str(image_file).replace("./", "", 1).replace(".jpg.jpg", ".jpg")
    for old, new in IMAGENET_PATH_ALIASES:
        if rel.startswith(old):
            return new + rel[len(old) :]
    return rel


def resolve_image_path(image_folder: str, image_file: str) -> str:
    image_file = normalize_image_file(image_file)
    if os.path.isabs(image_file):
        return image_file
    return os.path.join(image_folder, image_file)


def is_missing_image(image_folder: str, image_file: str) -> bool:
    rel = normalize_image_file(image_file)
    if rel in KNOWN_MISSING_IMAGES:
        return True
    return not os.path.isfile(resolve_image_path(image_folder, rel))


def filter_samples_with_existing_images(
    samples: list[dict],
    image_folder: str,
    *,
    data_path: str = "",
) -> tuple[list[dict], list[str]]:
    """Drop samples whose image file is known-missing or absent on disk."""
    kept: list[dict] = []
    skipped: list[str] = []
    for sample in samples:
        image_file = sample.get("image")
        if not image_file:
            kept.append(sample)
            continue
        rel = normalize_image_file(image_file)
        if is_missing_image(image_folder, rel):
            skipped.append(rel)
            continue
        kept.append(sample)
    if skipped:
        src = f" ({data_path})" if data_path else ""
        print(
            f"[dataset] Skipped {len(skipped)} sample(s) with missing images{src}:",
            flush=True,
        )
        for path in skipped:
            print(f"  - {path}", flush=True)
    return kept, skipped
