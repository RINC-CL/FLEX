"""Question list loading for inference (CL-agnostic)."""
import os
from typing import Any, Dict, Iterator, List, Optional

from backbone.shared.multimodal.data_processor import get_chunk
from utils.missing_images import filter_samples_with_existing_images

from .io import load_questions


class InferenceDataset:
    def __init__(
        self,
        question_file: str,
        num_chunks: int = 1,
        chunk_idx: int = 0,
        *,
        image_folder: Optional[str] = None,
    ) -> None:
        self.question_file = os.path.expanduser(question_file)
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        self.image_folder = image_folder
        self._samples: List[Dict[str, Any]] | None = None

    def load(self) -> List[Dict[str, Any]]:
        if self._samples is None:
            samples = load_questions(self.question_file)
            if self.image_folder:
                samples, _ = filter_samples_with_existing_images(
                    samples,
                    self.image_folder,
                    data_path=self.question_file,
                )
            self._samples = get_chunk(samples, self.num_chunks, self.chunk_idx)
        return self._samples

    def __len__(self) -> int:
        return len(self.load())

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.load())

    @property
    def samples(self) -> List[Dict[str, Any]]:
        return self.load()
