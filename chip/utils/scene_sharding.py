"""Cost estimation and deterministic sharding helpers for occupancy scenes."""

import os
from collections.abc import Sequence

import numpy as np

VALID_SCENE_SHARD_COST_MODES = frozenset({"surface", "file_size"})


def estimate_voxel_surface_cost(voxels: np.ndarray) -> int:
    """Estimate mesh complexity from exposed voxel faces.

    The estimate counts occupied/empty transitions along all three axes and
    occupied cells on the six outer boundaries. It is much cheaper than running
    marching cubes while remaining sensitive to scene geometry complexity.

    Args:
        voxels: Three-dimensional occupancy grid.

    Returns:
        A positive integer cost.

    Raises:
        ValueError: If ``voxels`` is not a non-empty three-dimensional grid.
    """
    occupancy = np.asarray(voxels, dtype=np.bool_)
    if occupancy.ndim != 3 or any(size == 0 for size in occupancy.shape):
        raise ValueError(f"Expected a non-empty 3D occupancy grid, got shape {occupancy.shape}.")

    cost = 0
    for axis, axis_size in enumerate(occupancy.shape):
        if axis_size > 1:
            lower = [slice(None)] * occupancy.ndim
            upper = [slice(None)] * occupancy.ndim
            lower[axis] = slice(None, -1)
            upper[axis] = slice(1, None)
            cost += int(np.count_nonzero(occupancy[tuple(lower)] != occupancy[tuple(upper)]))

        cost += int(np.count_nonzero(np.take(occupancy, 0, axis=axis)))
        cost += int(np.count_nonzero(np.take(occupancy, -1, axis=axis)))

    return max(cost, 1)


def estimate_scene_cost(file_path: str, mode: str) -> int:
    """Estimate the loading/mesh cost of one occupancy scene.

    Args:
        file_path: Path to a supported ``.npy`` or ``.npz`` occupancy file.
        mode: ``"surface"`` for voxel surface complexity or ``"file_size"``
            for a metadata-only estimate.

    Returns:
        A positive integer cost.

    Raises:
        ValueError: If the mode or file format is unsupported.
        KeyError: If an ``.npz`` scene has no ``grid`` array.
        OSError: If the file cannot be read.
    """
    if mode not in VALID_SCENE_SHARD_COST_MODES:
        valid_modes = ", ".join(sorted(VALID_SCENE_SHARD_COST_MODES))
        raise ValueError(f"Unknown scene shard cost mode '{mode}'. Expected one of: {valid_modes}.")

    if mode == "file_size":
        return max(os.path.getsize(file_path), 1)

    if file_path.endswith(".npy"):
        occupancy = np.load(file_path, mmap_mode="r", allow_pickle=False)
        return estimate_voxel_surface_cost(occupancy)

    if file_path.endswith(".npz"):
        with np.load(file_path, allow_pickle=False) as archive:
            if "grid" not in archive:
                raise KeyError(f"Scene archive has no 'grid' array: {file_path}")
            return estimate_voxel_surface_cost(archive["grid"])

    raise ValueError(f"Unsupported occupancy scene format: {file_path}")


def partition_scene_costs(costs: Sequence[int], num_shards: int) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Partition scene indices using deterministic longest-processing-time scheduling.

    Scenes are considered in descending cost order and assigned to the shard
    with the smallest current total. Ties prefer the shard with fewer scenes,
    then the lower shard index.

    Args:
        costs: Positive integer cost for each scene.
        num_shards: Number of destination shards.

    Returns:
        A tuple containing:

        - Scene-index tuples for every shard, ordered as in the input.
        - Total estimated cost for every shard.

    Raises:
        ValueError: If ``num_shards`` is not positive or any cost is not positive.
    """
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")

    normalized_costs = tuple(int(cost) for cost in costs)
    if any(cost <= 0 for cost in normalized_costs):
        raise ValueError("Every scene cost must be positive.")

    shard_indices: list[list[int]] = [[] for _ in range(num_shards)]
    shard_costs = [0] * num_shards
    descending_indices = sorted(range(len(normalized_costs)), key=lambda index: (-normalized_costs[index], index))

    for scene_index in descending_indices:
        shard_index = min(
            range(num_shards),
            key=lambda index: (shard_costs[index], len(shard_indices[index]), index),
        )
        shard_indices[shard_index].append(scene_index)
        shard_costs[shard_index] += normalized_costs[scene_index]

    ordered_shards = tuple(tuple(sorted(indices)) for indices in shard_indices)
    return ordered_shards, tuple(shard_costs)
