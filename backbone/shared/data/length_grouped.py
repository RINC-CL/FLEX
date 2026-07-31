"""Padding-aware length-grouped training sampler (CL-agnostic)."""
from typing import Iterable, List, Optional

import torch
from torch.utils.data import Sampler


def split_to_even_chunks(indices, lengths, num_chunks):
    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks
    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]

    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += abs(lengths[index])
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks


def _normalize_generator(generator):
    if generator is None or isinstance(generator, torch.Generator):
        return generator
    normalized = torch.Generator()
    normalized.manual_seed(int(generator))
    return normalized


def _random_order(size: int, generator) -> List[int]:
    if size <= 0:
        return []
    return torch.randperm(size, generator=generator).tolist()


def _make_length_buckets(
    indices: Iterable[int],
    lengths: List[int],
    megabatch_size: int,
    generator,
) -> List[List[int]]:
    """Globally bucket examples by length, with random tie-breaking.

    The previous implementation first formed *random* global batches and only
    sorted inside each one.  A single long example therefore padded one rank in
    almost every step.  Sorting before forming global batches concentrates the
    long tail into a small number of similarly-sized steps instead.
    """
    indices = list(indices)
    tie_broken = [indices[i] for i in _random_order(len(indices), generator)]
    ordered = sorted(tie_broken, key=lambda i: abs(lengths[i]), reverse=True)
    return [ordered[i : i + megabatch_size] for i in range(0, len(ordered), megabatch_size)]


def _shuffle_buckets_keep_largest_first(buckets, lengths, generator):
    if len(buckets) <= 1:
        return buckets
    full_size = max(len(bucket) for bucket in buckets)
    full = [bucket for bucket in buckets if len(bucket) == full_size]
    partial = [bucket for bucket in buckets if len(bucket) != full_size]
    largest = max(range(len(full)), key=lambda i: max(abs(lengths[j]) for j in full[i]))
    first = full[largest]
    rest = full[:largest] + full[largest + 1 :]
    rest = [rest[i] for i in _random_order(len(rest), generator)]
    # Keep the maximum-memory batch first so an OOM is discovered immediately.
    # A partial bucket must remain last; placing it in the middle shifts all
    # following DataLoader batch boundaries and destroys length homogeneity.
    return [first, *rest, *partial]


def _flatten_balanced_buckets(buckets, lengths, world_size, generator):
    flattened = []
    for bucket in buckets:
        bucket = sorted(bucket, key=lambda i: abs(lengths[i]), reverse=True)
        chunks = split_to_even_chunks(bucket, lengths, world_size)
        # The old deterministic chunk order always assigned the longest sample
        # to the same rank.  Rotate/randomize rank-sized chunks per global batch.
        chunks = [chunks[i] for i in _random_order(len(chunks), generator)]
        flattened.extend(i for chunk in chunks for i in chunk)
    return flattened


def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    del merge  # compatibility with the historical signature
    if batch_size <= 0 or world_size <= 0:
        raise ValueError("batch_size and world_size must both be positive")
    generator = _normalize_generator(generator)
    megabatch_size = world_size * batch_size
    buckets = _make_length_buckets(range(len(lengths)), lengths, megabatch_size, generator)
    buckets = _shuffle_buckets_keep_largest_first(buckets, lengths, generator)
    return _flatten_balanced_buckets(buckets, lengths, world_size, generator)


def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    assert all(l != 0 for l in lengths), "Should not have zero length."

    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)

    generator = _normalize_generator(generator)
    megabatch_size = world_size * batch_size
    mm_indices = [i for i, length in enumerate(lengths) if length > 0]
    lang_indices = [i for i, length in enumerate(lengths) if length < 0]
    mm_buckets = _make_length_buckets(mm_indices, lengths, megabatch_size, generator)
    lang_buckets = _make_length_buckets(lang_indices, lengths, megabatch_size, generator)

    full_buckets = []
    leftovers = []
    for modality_buckets in (mm_buckets, lang_buckets):
        for bucket in modality_buckets:
            if len(bucket) == megabatch_size:
                full_buckets.append(bucket)
            else:
                leftovers.extend(bucket)

    # At most one partial bucket per modality.  Combining those avoids many
    # uneven/empty rank batches while keeping every full batch single-modality.
    leftover_buckets = [
        leftovers[i : i + megabatch_size]
        for i in range(0, len(leftovers), megabatch_size)
    ]
    buckets = _shuffle_buckets_keep_largest_first(
        full_buckets + leftover_buckets, lengths, generator
    )
    return _flatten_balanced_buckets(buckets, lengths, world_size, generator)


class LengthGroupedSampler(Sampler):
    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        # Keep one Generator so a numeric data seed is deterministic across
        # runs while still advancing to a new order on every epoch.
        self.generator = _normalize_generator(generator)
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        else:
            indices = get_length_grouped_indices(
                self.lengths, self.batch_size, self.world_size, generator=self.generator
            )
        return iter(indices)
