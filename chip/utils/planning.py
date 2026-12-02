"""Batch path planning utilities for GPU-accelerated parallel environments.

This module provides path planning algorithms optimized for batch processing
on GPU, designed for RL environments with thousands of parallel instances.
"""

from typing import Tuple

import torch
import torch.nn.functional as F


class BatchedValueIterationPlanner:
    """GPU-accelerated batch path planner using value iteration.

    Computes shortest paths for multiple environments simultaneously using
    Bellman updates on a distance field. All environments are processed
    in parallel using tensor operations.

    The algorithm:
    1. Initialize value field V with infinity, set V[goal] = 0
    2. Iteratively propagate: V[x] = min(V[x], min(V[neighbors]) + cost)
    3. Extract path by gradient descent from start to goal

    Args:
        device: Torch device for computations.
        max_iters: Maximum value iteration steps.
        use_diagonal: Whether to allow 8-connected (diagonal) movement.
    """

    def __init__(
        self,
        device: str = "cuda",
        max_iters: int = 100,
        use_diagonal: bool = True,
    ):
        self.device = device
        self.max_iters = max_iters
        self.use_diagonal = use_diagonal

        # Build convolution kernel for neighbor propagation
        if use_diagonal:
            # 8-connected: diagonal cost = sqrt(2) ≈ 1.414
            self._kernel = (
                torch.tensor(
                    [
                        [1.414, 1.0, 1.414],
                        [1.0, 0.0, 1.0],
                        [1.414, 1.0, 1.414],
                    ],
                    device=device,
                    dtype=torch.float32,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )  # (1, 1, 3, 3)
        else:
            # 4-connected
            self._kernel = (
                torch.tensor(
                    [
                        [0.0, 1.0, 0.0],
                        [1.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                    ],
                    device=device,
                    dtype=torch.float32,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )  # (1, 1, 3, 3)

        # Neighbor offsets for path extraction (8-connected)
        if use_diagonal:
            self._neighbor_offsets = torch.tensor(
                [
                    [-1, -1],
                    [-1, 0],
                    [-1, 1],
                    [0, -1],
                    [0, 1],
                    [1, -1],
                    [1, 0],
                    [1, 1],
                ],
                device=device,
                dtype=torch.long,
            )
        else:
            self._neighbor_offsets = torch.tensor(
                [[-1, 0], [1, 0], [0, -1], [0, 1]],
                device=device,
                dtype=torch.long,
            )

    def compute_value_field(
        self,
        traversability: torch.Tensor,
        goal_ij: torch.Tensor,
        convergence_threshold: float = 0.01,
    ) -> torch.Tensor:
        """Compute distance-to-goal value field for all environments.

        Args:
            traversability: Boolean tensor (N, H, W) where True = traversable.
            goal_ij: Goal grid coordinates (N, 2) as [i, j].
            convergence_threshold: Early stop when max change < threshold.

        Returns:
            Value field (N, H, W) with distance-to-goal values.
            Obstacles have value = inf.
        """
        N, H, W = traversability.shape
        INF = 1e9

        # Initialize value field: 0 at goal, inf elsewhere
        V = torch.full((N, H, W), INF, device=self.device, dtype=torch.float32)

        # Set goal cells to 0
        batch_idx = torch.arange(N, device=self.device)
        goal_i = goal_ij[:, 0].clamp(0, H - 1)
        goal_j = goal_ij[:, 1].clamp(0, W - 1)
        V[batch_idx, goal_i, goal_j] = 0.0

        # Obstacle mask (non-traversable = inf cost)
        obstacle_mask = ~traversability

        # Value iteration
        V_input = V.unsqueeze(1)  # (N, 1, H, W) for conv2d

        for iteration in range(self.max_iters):
            # Propagate values through neighbors using convolution
            # For each cell, compute min(current, min(neighbors) + step_cost)
            # We use a trick: add step costs via convolution, then take min

            # Pad with inf to handle boundaries
            V_padded = F.pad(V_input, (1, 1, 1, 1), mode="constant", value=INF)

            # Extract neighbor values + costs using convolution-like operation
            # Instead of conv (which sums), we manually compute min over neighbors
            neighbor_values = self._get_neighbor_min(V_padded.squeeze(1))  # (N, H, W)

            # Update: V = min(V, neighbor_min)
            V_new = torch.minimum(V.squeeze(1) if V.dim() == 4 else V, neighbor_values)

            # Apply obstacle mask
            V_new = torch.where(obstacle_mask, torch.full_like(V_new, INF), V_new)

            # Preserve goal values
            V_new[batch_idx, goal_i, goal_j] = 0.0

            # Check convergence
            max_change = (V_new - V).abs().max()
            V = V_new

            if max_change < convergence_threshold:
                break

            V_input = V.unsqueeze(1)

        return V

    def _get_neighbor_min(self, V_padded: torch.Tensor) -> torch.Tensor:
        """Compute minimum neighbor value + step cost for each cell.

        Args:
            V_padded: Padded value field (N, H+2, W+2).

        Returns:
            Minimum neighbor cost (N, H, W).
        """
        N, Hp, Wp = V_padded.shape
        H, W = Hp - 2, Wp - 2

        if self.use_diagonal:
            # 8-connected neighbors with costs
            neighbors = [
                (V_padded[:, 0:H, 0:W] + 1.414),  # top-left
                (V_padded[:, 0:H, 1 : W + 1] + 1.0),  # top
                (V_padded[:, 0:H, 2 : W + 2] + 1.414),  # top-right
                (V_padded[:, 1 : H + 1, 0:W] + 1.0),  # left
                (V_padded[:, 1 : H + 1, 2 : W + 2] + 1.0),  # right
                (V_padded[:, 2 : H + 2, 0:W] + 1.414),  # bottom-left
                (V_padded[:, 2 : H + 2, 1 : W + 1] + 1.0),  # bottom
                (V_padded[:, 2 : H + 2, 2 : W + 2] + 1.414),  # bottom-right
            ]
        else:
            # 4-connected neighbors
            neighbors = [
                (V_padded[:, 0:H, 1 : W + 1] + 1.0),  # top
                (V_padded[:, 1 : H + 1, 0:W] + 1.0),  # left
                (V_padded[:, 1 : H + 1, 2 : W + 2] + 1.0),  # right
                (V_padded[:, 2 : H + 2, 1 : W + 1] + 1.0),  # bottom
            ]

        # Stack and take minimum
        stacked = torch.stack(neighbors, dim=0)  # (num_neighbors, N, H, W)
        min_vals = stacked.min(dim=0).values  # (N, H, W)

        return min_vals

    def extract_paths(
        self,
        V: torch.Tensor,
        start_ij: torch.Tensor,
        goal_ij: torch.Tensor,
        max_path_length: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract paths by gradient descent on value field.

        Args:
            V: Value field (N, H, W) from compute_value_field.
            start_ij: Start grid coordinates (N, 2) as [i, j].
            goal_ij: Goal grid coordinates (N, 2) as [i, j].
            max_path_length: Maximum waypoints to extract.

        Returns:
            paths: Grid coordinates (N, max_path_length, 2).
            path_lengths: Actual path lengths (N,).
        """
        N, H, W = V.shape
        INF = 1e9

        # Initialize paths with start positions
        paths = torch.zeros(N, max_path_length, 2, device=self.device, dtype=torch.long)
        path_lengths = torch.zeros(N, device=self.device, dtype=torch.long)

        # Current positions
        current_i = start_ij[:, 0].clone().clamp(0, H - 1)
        current_j = start_ij[:, 1].clone().clamp(0, W - 1)

        # Goal positions
        goal_i = goal_ij[:, 0].clamp(0, H - 1)
        goal_j = goal_ij[:, 1].clamp(0, W - 1)

        # Track which envs are still active (haven't reached goal)
        active = torch.ones(N, dtype=torch.bool, device=self.device)

        # Pad V for safe neighbor access
        V_padded = F.pad(V, (1, 1, 1, 1), mode="constant", value=INF)

        for step in range(max_path_length):
            # Store current position
            paths[:, step, 0] = current_i
            paths[:, step, 1] = current_j

            # Update path length for active envs
            path_lengths = torch.where(active, path_lengths + 1, path_lengths)

            # Check if reached goal
            at_goal = (current_i == goal_i) & (current_j == goal_j)
            active = active & ~at_goal

            if not active.any():
                break

            # Find best neighbor (lowest V value)
            # Offset by 1 due to padding
            padded_i = current_i + 1
            padded_j = current_j + 1

            # Get neighbor values for all envs
            batch_idx = torch.arange(N, device=self.device)
            best_value = torch.full((N,), INF, device=self.device)
            best_di = torch.zeros(N, dtype=torch.long, device=self.device)
            best_dj = torch.zeros(N, dtype=torch.long, device=self.device)

            for k, offset in enumerate(self._neighbor_offsets):
                di = offset[0].item()
                dj = offset[1].item()
                ni = padded_i + di
                nj = padded_j + dj

                # Get values at neighbor positions
                neighbor_vals = V_padded[batch_idx, ni, nj]

                # Update best if this neighbor is better
                is_better = neighbor_vals < best_value
                best_value = torch.where(is_better, neighbor_vals, best_value)
                best_di = torch.where(is_better, torch.full_like(best_di, di), best_di)
                best_dj = torch.where(is_better, torch.full_like(best_dj, dj), best_dj)

            # Move to best neighbor (only for active envs)
            current_i = torch.where(active, (current_i + best_di).clamp(0, H - 1), current_i)
            current_j = torch.where(active, (current_j + best_dj).clamp(0, W - 1), current_j)

            # Check for stuck (no improvement possible)
            stuck = best_value >= INF
            active = active & ~stuck

        return paths, path_lengths

    def plan(
        self,
        traversability: torch.Tensor,
        start_ij: torch.Tensor,
        goal_ij: torch.Tensor,
        max_path_length: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Plan paths for all environments in parallel.

        Main entry point that combines value field computation and path extraction.

        Args:
            traversability: Boolean tensor (N, H, W) where True = traversable.
            start_ij: Start grid coordinates (N, 2) as [i, j].
            goal_ij: Goal grid coordinates (N, 2) as [i, j].
            max_path_length: Maximum waypoints per path.

        Returns:
            paths: Grid coordinates (N, max_path_length, 2).
            path_lengths: Actual path lengths (N,).
        """
        # Compute distance-to-goal field
        V = self.compute_value_field(traversability, goal_ij)

        # Extract paths via gradient descent
        paths, path_lengths = self.extract_paths(V, start_ij, goal_ij, max_path_length)

        return paths, path_lengths

    def plan_with_world_coords(
        self,
        traversability: torch.Tensor,
        start_xy: torch.Tensor,
        goal_xy: torch.Tensor,
        origins: torch.Tensor,
        grid_min: Tuple[float, float],
        grid_resolution: float,
        max_path_length: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Plan paths using world coordinates.

        Convenience method that handles coordinate conversion.

        Args:
            traversability: Boolean tensor (N, H, W) where True = traversable.
            start_xy: Start world coordinates (N, 2) as [x, y].
            goal_xy: Goal world coordinates (N, 2) as [x, y].
            origins: Environment origins (N, 2) or (N, 3).
            grid_min: Grid origin offset (x_min, y_min) in local coords.
            grid_resolution: Grid cell size in meters.
            max_path_length: Maximum waypoints per path.

        Returns:
            paths_world: World coordinates (N, max_path_length, 2).
            paths_grid: Grid coordinates (N, max_path_length, 2).
            path_lengths: Actual path lengths (N,).
        """
        N, H, W = traversability.shape
        x_min, y_min = grid_min

        # World to grid conversion
        local_start = start_xy - origins[:, :2]
        local_goal = goal_xy - origins[:, :2]

        start_i = ((local_start[:, 0] - x_min) / grid_resolution).long().clamp(0, H - 1)
        start_j = ((local_start[:, 1] - y_min) / grid_resolution).long().clamp(0, W - 1)
        goal_i = ((local_goal[:, 0] - x_min) / grid_resolution).long().clamp(0, H - 1)
        goal_j = ((local_goal[:, 1] - y_min) / grid_resolution).long().clamp(0, W - 1)

        start_ij = torch.stack([start_i, start_j], dim=1)
        goal_ij = torch.stack([goal_i, goal_j], dim=1)

        # Plan in grid coordinates
        paths_grid, path_lengths = self.plan(traversability, start_ij, goal_ij, max_path_length)

        # Grid to world conversion
        paths_world = torch.zeros(N, max_path_length, 2, device=self.device, dtype=torch.float32)
        paths_world[:, :, 0] = paths_grid[:, :, 0].float() * grid_resolution + x_min + origins[:, 0:1]
        paths_world[:, :, 1] = paths_grid[:, :, 1].float() * grid_resolution + y_min + origins[:, 1:2]

        return paths_world, paths_grid, path_lengths
