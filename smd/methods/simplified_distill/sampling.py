# SPDX-License-Identifier: Apache-2.0
"""Stateless segment query sampling, preserving the legacy RNG sequence."""

import torch


def sample_query_alphas(
    mode: str,
    *,
    iteration: int,
    segment_index: int,
    batch_size: int,
    num_query_points: int,
    device: torch.device,
    dtype: torch.dtype,
    shared_batch: bool = False,
    seed: int | None = None,
    stream_index: int = 0,
) -> torch.Tensor:
    """Sample per-segment query alphas without changing the default RNG path."""
    if mode == "random":
        sample_batch = 1 if shared_batch else batch_size
        generator = None
        count = num_query_points
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(
                (seed + iteration * 1_000_003 + segment_index * 10_007 + stream_index * 1_009) % (2**63 - 1)
            )
            # Paired two/four-query ablations share their first two draws without
            # consuming the trajectory's global initial-noise RNG stream.
            count = max(4, count)
        values = torch.rand(sample_batch, count, device=device, dtype=dtype, generator=generator)
        values = values[:, :num_query_points]
        return values.expand(batch_size, -1) if shared_batch else values
    if mode != "random_endpoint":
        raise ValueError(f"query_alpha_mode must be 'random' or 'random_endpoint', got {mode!r}")
    if num_query_points != 1:
        raise ValueError(
            f"query_alpha_mode='random_endpoint' requires pivot_num_query_points=1, got {num_query_points}"
        )
    bucket = (int(iteration) * 2246822519 + int(segment_index) * 3266489917) % 1000
    endpoint = 1.0 if bucket >= 500 else 0.0
    return torch.full((batch_size, 1), endpoint, device=device, dtype=dtype)
