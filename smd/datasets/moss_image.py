# SPDX-License-Identifier: Apache-2.0
"""Prompt-only MOSS inputs with source-bound native canvas metadata."""

import hashlib
import json
import math
from functools import partial
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset

from smd.datasets.samplers import InfiniteSampler
from smd.utils.distributed import get_rank, world_size


class MOSSImagePromptDataset(Dataset):
    def __init__(self, dataset_path, metadata_path, prompt_key="moss_prompt"):
        if prompt_key != "moss_prompt":
            raise ValueError("MOSS distillation requires the enhanced moss_prompt column.")
        self.dataset_path = Path(dataset_path)
        rows = pq.read_table(self.dataset_path, columns=["source_prompt", prompt_key]).to_pylist()
        metadata = pq.read_table(metadata_path).to_pylist()
        if not rows or len(rows) != len(metadata):
            raise ValueError("MOSS prompt table and canvas metadata must align row for row.")
        self.records = []
        identities = set()
        for index, (row, meta) in enumerate(zip(rows, metadata)):
            prompt = row[prompt_key]
            if meta["row_id"] != index or not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid MOSS input row {index}.")
            if hashlib.sha256(prompt.encode()).hexdigest() != meta["prompt_sha256"]:
                raise ValueError(f"MOSS prompt/canvas binding differs at row {index}.")
            width, height = meta["width"], meta["height"]
            if any(type(v) is not int or v <= 0 or v % 16 for v in (width, height)):
                raise ValueError(f"Invalid native MOSS canvas at row {index}.")
            if meta["source_row"] in identities:
                raise ValueError(f"Duplicate source identity at row {index}.")
            identities.add(meta["source_row"])
            self.records.append({
                "condition": prompt,
                "moss_input_shape": [128, height // 16, width // 16],
                "meta": {"row_id": index, "source_row": meta["source_row"],
                         "category": meta["category"], "output_format": meta["output_format"],
                         "width": width, "height": height},
            })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def collate_moss(rows, canvas_mode="native", max_canvas_pixels=1048576):
    if not rows:
        raise ValueError("MOSS cannot collate an empty batch.")
    shapes = {tuple(row["moss_input_shape"]) for row in rows}
    if canvas_mode not in ("native", "first", "bucket"):
        raise ValueError("MOSS canvas_mode must be native, first or bucket.")
    if canvas_mode in ("native", "bucket") and len(shapes) != 1:
        raise ValueError("A MOSS microbatch must retain one shared native canvas; resizing is not allowed.")
    shape = list(rows[0]["moss_input_shape"])
    if canvas_mode in ("first", "bucket"):
        # These are condition-only trajectories, with no paired image to resize.
        # Preserve the first condition's aspect ratio, with a bounded token budget.
        pixels = shape[-2] * shape[-1] * 256
        scale = min(1.0, math.sqrt(max_canvas_pixels / pixels))
        shape[-2:] = [max(1, int(v * scale)) for v in shape[-2:]]
    identities = [row["meta"]["row_id"] for row in rows]
    return {"condition": [row["condition"] for row in rows],
            "moss_input_shape": shape,
            "meta": [dict(row["meta"]) for row in rows],
            "moss_repeated_row_ids": sorted({i for i in identities if identities.count(i) > 1})}


class MOSSCanvasBatchSampler:
    """Weighted native-canvas batches, reproducible from global consumed samples.

    A shuffled source-row anchor stream selects canvases in their exact source
    proportions. Each canvas owns a shuffled cyclic row stream, traversing every
    member before repeating. Full anchor epochs give every source row exactly
    B*R occurrences. Tiny buckets retain their probability mass and real IDs.
    """

    def __init__(self, dataset, batch_size, *, seed=0, shuffle=True, start_idx=0,
                 rank=None, num_replicas=None):
        self.batch_size = int(batch_size)
        self.rank = get_rank() if rank is None else int(rank)
        self.num_replicas = world_size() if num_replicas is None else int(num_replicas)
        if self.batch_size < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("Invalid MOSS microbatch or distributed topology.")
        self.global_batch_size = self.batch_size * self.num_replicas
        if start_idx < 0 or start_idx % self.global_batch_size:
            raise ValueError("MOSS resumed consumed samples must align to a global microbatch.")
        self.start_batch = int(start_idx) // self.global_batch_size
        self.seed, self.shuffle = int(seed), bool(shuffle)
        grouped = defaultdict(list)
        for index, row in enumerate(dataset.records):
            grouped[tuple(row["moss_input_shape"])].append(index)
        self.buckets = [np.array(grouped[key], dtype=np.int64) for key in sorted(grouped)]
        self.sizes = np.array([len(bucket) for bucket in self.buckets], dtype=np.int64)
        self.cumulative = np.cumsum(self.sizes)
        self.total = int(self.sizes.sum())
        self.index_to_bucket = np.empty(self.total, dtype=np.int64)
        for index, bucket in enumerate(self.buckets):
            self.index_to_bucket[bucket] = index
        self._epoch = None

    def _prepare_epoch(self, epoch):
        if self._epoch == epoch:
            return
        anchor_rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 0x4D4F5353]))
        anchors = anchor_rng.permutation(self.total)
        self._anchor_buckets = self.index_to_bucket[anchors]
        self._bucket_visits = np.empty(self.total, dtype=np.int64)
        counts = np.zeros(len(self.buckets), dtype=np.int64)
        for position, bucket_index in enumerate(self._anchor_buckets):
            self._bucket_visits[position] = counts[bucket_index]
            counts[bucket_index] += 1
        self._epoch_buckets = [
            np.random.default_rng(np.random.SeedSequence([self.seed, epoch, index, 0x43414E56])).permutation(bucket)
            for index, bucket in enumerate(self.buckets)
        ]
        self._epoch = epoch

    def global_indices(self, batch_index):
        if self.shuffle:
            epoch, position = divmod(int(batch_index), self.total)
            self._prepare_epoch(epoch)
            bucket_index = int(self._anchor_buckets[position])
            bucket = self._epoch_buckets[bucket_index]
            visit = int(self._bucket_visits[position])
            selected = bucket[(visit * self.global_batch_size + np.arange(self.global_batch_size)) % len(bucket)]
        else:
            position = int(batch_index) % self.total
            bucket_index = int(np.searchsorted(self.cumulative, position, side="right"))
            bucket = self.buckets[bucket_index]
            lower = 0 if bucket_index == 0 else int(self.cumulative[bucket_index - 1])
            visit = (int(batch_index) // self.total) * len(bucket) + position - lower
            selected = bucket[(visit * self.global_batch_size + np.arange(self.global_batch_size)) % len(bucket)]
        return [int(index) for index in selected]

    def __iter__(self):
        batch_index = self.start_batch
        lo = self.rank * self.batch_size
        while True:
            yield self.global_indices(batch_index)[lo:lo + self.batch_size]
            batch_index += 1


class MOSSBufferedCanvasBatchSampler:
    """Shuffle once, accumulate resolution buckets, yield only full batches.

    A global stream is identical on all ranks. Pending tails carry across epochs;
    rows are neither dropped nor selected again to artificially fill a bucket.
    Resuming reconstructs the small buffers from the deterministic source stream.
    """

    def __init__(self, dataset, batch_size, *, seed=0, shuffle=True, start_idx=0,
                 rank=None, num_replicas=None):
        self.dataset, self.batch_size = dataset, int(batch_size)
        self.rank = get_rank() if rank is None else int(rank)
        self.num_replicas = world_size() if num_replicas is None else int(num_replicas)
        self.global_batch_size = self.batch_size * self.num_replicas
        if self.batch_size < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError("Invalid MOSS batch topology.")
        if start_idx < 0 or start_idx % self.global_batch_size:
            raise ValueError("Consumed samples must align to a global microbatch.")
        self.skip_batches = int(start_idx) // self.global_batch_size
        self.seed, self.shuffle = int(seed), bool(shuffle)

    def global_batches(self):
        buffers = defaultdict(deque)
        epoch = yielded = 0
        while True:
            order = np.arange(len(self.dataset))
            if self.shuffle:
                np.random.RandomState((self.seed + epoch) % (2**32 - 1)).shuffle(order)
            for index in order:
                index = int(index)
                bucket = buffers[tuple(self.dataset[index]["moss_input_shape"])]
                bucket.append(index)
                if len(bucket) == self.global_batch_size:
                    batch = [bucket.popleft() for _ in range(self.global_batch_size)]
                    if yielded >= self.skip_batches:
                        yield batch
                    yielded += 1
            epoch += 1

    def __iter__(self):
        lo = self.rank * self.batch_size
        for batch in self.global_batches():
            yield batch[lo:lo + self.batch_size]


class MOSSImagePromptLoader:
    def __init__(self, dataset_path, metadata_path, batch_size=1, prompt_key="moss_prompt",
                 sampler_start_idx=None, seed=0, shuffle=True, num_workers=0,
                 approval_manifest=None, canvas_mode="native", max_canvas_pixels=1048576, **kwargs):
        self.dataset = MOSSImagePromptDataset(dataset_path, metadata_path, prompt_key)
        if canvas_mode not in ("native", "first", "bucket") or max_canvas_pixels < 256:
            raise ValueError("Invalid MOSS canvas policy.")
        common = dict(collate_fn=partial(collate_moss, canvas_mode=canvas_mode,
                                        max_canvas_pixels=max_canvas_pixels), num_workers=num_workers,
                      pin_memory=True, persistent_workers=num_workers > 0)
        start_idx = 0 if sampler_start_idx is None else sampler_start_idx
        if canvas_mode == "bucket":
            self.loader = DataLoader(
                self.dataset, batch_sampler=MOSSBufferedCanvasBatchSampler(
                    self.dataset, batch_size, seed=seed, shuffle=shuffle, start_idx=start_idx,
                ), **common,
            )
        elif batch_size == 1 or canvas_mode == "first":
            self.loader = DataLoader(
                self.dataset, sampler=InfiniteSampler(self.dataset, shuffle=shuffle, seed=seed,
                                                      start_idx=start_idx), batch_size=batch_size, **common,
            )
        else:
            self.loader = DataLoader(
                self.dataset, batch_sampler=MOSSCanvasBatchSampler(
                    self.dataset, batch_size, seed=seed, shuffle=shuffle, start_idx=start_idx,
                ), **common,
            )

    def __iter__(self):
        return iter(self.loader)


def validate_training_manifest(dataset_path, metadata_path, approval_manifest):
    """Bind the user's retraining authorization to the exact two-column inputs."""
    if not approval_manifest:
        raise ValueError("MOSS native-canvas training needs its source-bound training manifest.")
    manifest = json.loads(Path(approval_manifest).read_text())
    if manifest.get("status") != "authorized_retraining" or manifest.get("prompt_key") != "moss_prompt":
        raise ValueError("MOSS training authorization is absent or targets a different prompt field.")
    for key, path in (("dataset", dataset_path), ("metadata", metadata_path)):
        with Path(path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != manifest[key]["sha256"]:
            raise ValueError(f"MOSS {key} differs from the source-bound training manifest.")
    dataset = MOSSImagePromptDataset(dataset_path, metadata_path)
    if len(dataset) != manifest["rows"]:
        raise ValueError("MOSS dataset row count differs from the training manifest.")
    return dataset
