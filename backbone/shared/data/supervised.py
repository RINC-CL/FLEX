"""Supervised training dataset / collator (CL-agnostic)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
import transformers
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

from config.backbone.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from utils.missing_images import filter_samples_with_existing_images, resolve_image_path
from utils.truncated_image_stats import record_truncated_image
from backbone.shared.multimodal.data_processor import (
    expand2square,
    preprocess,
    preprocess_multimodal,
    tokenizer_image_token,
)
from backbone.shared.multimodal.data_processor import conversation_lib


def _render_conversation_prompt(source: List[Dict[str, str]]) -> str:
    """Render exactly the prompt whose input ids are produced by ``preprocess``."""
    conv = conversation_lib.default_conversation.copy()

    if conv.sep_style == conversation_lib.SeparatorStyle.PLAIN:
        if len(source) != 2:
            raise ValueError("PLAIN conversation samples must contain exactly two turns")
        return "<image>" + source[1]["value"] + conv.sep

    if (
        conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2
        or conv.version.startswith("v1")
        or conv.version == "mpt"
    ):
        roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
        if roles[source[0]["from"]] != conv.roles[0]:
            source = source[1:]
        conv.messages = []
        for turn_index, sentence in enumerate(source):
            role = roles[sentence["from"]]
            if role != conv.roles[turn_index % 2]:
                raise ValueError(f"Conversation roles do not alternate at turn {turn_index}")
            conv.append_message(role, sentence["value"])
        return conv.get_prompt()

    header = f"{conv.system}\n\n"
    parts = [header]
    for sentence in source:
        speaker = sentence["from"].lower()
        if speaker == "human":
            role = conv.roles[0]
        elif speaker == "gpt":
            role = conv.roles[1]
        else:
            role = "unknown"
        parts.append(f"### {role}: {sentence['value']}\n")
    parts.append("### ")
    return "".join(parts)


def _path_signature(path: str | None) -> Dict[str, Any] | None:
    if not path:
        return None
    resolved = os.path.abspath(path)
    stat = os.stat(resolved)
    return {"path": resolved, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _is_local_main_process() -> bool:
    try:
        return int(os.environ.get("LOCAL_RANK", "0")) in (-1, 0)
    except ValueError:
        return True

class LazySupervisedDataset(Dataset):
    """Lazy JSON-backed supervised dataset."""

    def __init__(self, data_path: str, tokenizer, data_args):
        super().__init__()
        raw = json.load(open(data_path, "r"))
        if data_args.memory_data_path is not None:
            memory_data = json.load(open(data_args.memory_data_path, "r"))
            raw.extend(memory_data)
            # Every distributed rank must see the same dataset order.  The
            # sampler supplies epoch randomness; a process-local shuffle here
            # made cached lengths refer to different samples on different ranks.
            random.Random(0).shuffle(raw)
        image_folder = getattr(data_args, "image_folder", "") or ""
        self.list_data_dict, _ = filter_samples_with_existing_images(
            raw, image_folder, data_path=data_path
        )
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.data_path = data_path
        self._token_lengths: List[int] | None = None

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        return list(self._get_token_lengths())

    @property
    def modality_lengths(self):
        token_lengths = self._get_token_lengths()
        return [
            length if "image" in sample else -length
            for sample, length in zip(self.list_data_dict, token_lengths)
        ]

    def _length_cache_path(self) -> Path:
        conv = conversation_lib.default_conversation
        metadata = {
            "format": 2,
            "data": _path_signature(self.data_path),
            "memory": _path_signature(getattr(self.data_args, "memory_data_path", None)),
            "sample_count": len(self.list_data_dict),
            "tokenizer": str(getattr(self.tokenizer, "name_or_path", type(self.tokenizer).__name__)),
            "tokenizer_class": type(self.tokenizer).__name__,
            "vocab_size": int(getattr(self.tokenizer, "vocab_size", 0) or 0),
            "model_max_length": int(self.tokenizer.model_max_length),
            "conversation": {
                "version": conv.version,
                "sep_style": str(conv.sep_style),
                "system": conv.system,
                "roles": list(conv.roles),
                "sep": conv.sep,
                "sep2": conv.sep2,
            },
            "mm_use_im_start_end": bool(getattr(self.data_args, "mm_use_im_start_end", False)),
            "image_token_length": int(getattr(self.data_args, "image_token_length", 1) or 1),
        }
        digest = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:24]
        cache_root = Path(
            os.environ.get(
                "PRISM_TOKEN_LENGTH_CACHE_DIR",
                os.path.join(tempfile.gettempdir(), "prism-token-lengths"),
            )
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root / f"{digest}.json"

    def _compute_token_lengths(self) -> List[int]:
        max_length = int(self.tokenizer.model_max_length)
        image_token_length = max(1, int(getattr(self.data_args, "image_token_length", 1) or 1))
        lengths: List[int] = []
        for sample in self.list_data_dict:
            has_image = "image" in sample
            sources = copy.deepcopy([sample["conversations"]])
            if has_image:
                sources = preprocess_multimodal(sources, self.data_args)
            prompt = _render_conversation_prompt(sources[0])
            if has_image:
                input_ids = tokenizer_image_token(prompt, self.tokenizer)
            else:
                input_ids = self.tokenizer(
                    prompt,
                    max_length=max_length,
                    truncation=True,
                ).input_ids

            # The collator truncates textual ids first.  LLaVA then replaces
            # each IMAGE_TOKEN_INDEX (-200) with the vision patch sequence and
            # truncates the expanded sequence to the same model maximum.
            input_ids = input_ids[:max_length]
            image_count = sum(token_id == IMAGE_TOKEN_INDEX for token_id in input_ids)
            expanded = len(input_ids) + image_count * (image_token_length - 1)
            lengths.append(max(1, min(expanded, max_length)))
        return lengths

    def _get_token_lengths(self) -> List[int]:
        if self._token_lengths is not None:
            return self._token_lengths

        cache_path = self._length_cache_path()
        lock_path = cache_path.with_suffix(".lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass

            cached = None
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                pass
            if (
                isinstance(cached, list)
                and len(cached) == len(self.list_data_dict)
                and all(isinstance(length, int) and length > 0 for length in cached)
            ):
                self._token_lengths = cached
                return self._token_lengths

            if _is_local_main_process():
                print(
                    f"[length-cache] computing token-aware lengths for {len(self.list_data_dict)} samples",
                    flush=True,
                )
            computed = self._compute_token_lengths()
            temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(computed, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, cache_path)
            self._token_lengths = computed
            return self._token_lengths

    @staticmethod
    def _open_rgb_image(image_path: str) -> Image.Image:
        truncated = False
        prev = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(image_path) as probe:
                probe.load()
        except OSError as exc:
            if "truncated" in str(exc).lower():
                truncated = True
            else:
                raise
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = prev

        if truncated:
            record_truncated_image(image_path)

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        return Image.open(image_path).convert("RGB")

    def _getitem_skip_missing(self, i: int, depth: int = 0) -> Dict[str, torch.Tensor]:
        if depth >= len(self.list_data_dict):
            raise RuntimeError("All dataset samples were skipped (missing/corrupt images).")
        return self.__getitem__((i + 1) % len(self.list_data_dict), depth=depth + 1)

    def __getitem__(self, i, depth: int = 0) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]

        has_image = "image" in sources[0]

        if has_image:
            image_file = self.list_data_dict[i]["image"]
            image_folder = self.data_args.image_folder
            processor = self.data_args.image_processor
            image_path = resolve_image_path(image_folder, image_file)
            if not os.path.isfile(image_path):
                print(f"[dataset] Skipping missing image at runtime: {image_path}", flush=True)
                return self._getitem_skip_missing(i, depth=depth)
            try:
                image = self._open_rgb_image(image_path)
            except FileNotFoundError:
                print(f"[dataset] Skipping missing image at runtime: {image_path}", flush=True)
                return self._getitem_skip_missing(i, depth=depth)

            if self.data_args.image_aspect_ratio == "pad":
                image = expand2square(image, tuple(int(x * 255) for x in processor.image_mean))
                image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            else:
                image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

            sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])

        data_dict = preprocess(sources, self.tokenizer, has_image=has_image)

        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        if has_image:
            data_dict["image"] = image
        elif self.data_args.is_multimodal:
            crop_size = self.data_args.image_processor.crop_size
            data_dict["image"] = torch.zeros(3, crop_size["height"], crop_size["width"])

        # JSON copy of the same row for CL buffers after backward; this row still trains this step.
        data_dict["cl_raw_example"] = copy.deepcopy(self.list_data_dict[i])

        return data_dict


@dataclass
class DataCollatorForSupervisedDataset:
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        if "image" in instances[0]:
            images = [instance["image"] for instance in instances]
            if all(x is not None and x.shape == images[0].shape for x in images):
                batch["images"] = torch.stack(images)
            else:
                batch["images"] = images

        if instances and "cl_raw_example" in instances[0]:
            batch["cl_raw_example"] = [instance.get("cl_raw_example") for instance in instances]

        return batch


def make_supervised_data_module(tokenizer, data_args):
    train_dataset = LazySupervisedDataset(
        tokenizer=tokenizer,
        data_path=data_args.data_path,
        data_args=data_args,
    )
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
