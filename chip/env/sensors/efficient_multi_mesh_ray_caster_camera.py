"""Efficient Warp depth camera for a small set of transformed meshes.

Isaac Lab 2.3.2's multi-mesh kernel launches one thread per
``(mesh, environment, ray)`` and atomically reduces the closest hit. This
implementation launches one thread per ``(environment, ray)`` and performs the
small closest-mesh reduction locally. It also reuses its Torch/Warp buffers and
launches on PyTorch's current CUDA stream.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import warp as wp
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera, MultiMeshRayCasterCameraCfg, RayCasterCamera
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster import MultiMeshRayCaster
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils


class RandomizableCameraExtrinsicsMixin:
    """Support per-environment camera extrinsic deltas without rebuilding ray patterns."""

    def _initialize_extrinsic_offset_buffers(self) -> None:
        """Save the configured camera transform as the immutable randomization center."""
        self._nominal_offset_pos = self._offset_pos.clone()
        self._nominal_offset_quat = self._offset_quat.clone()

    def set_extrinsic_offsets(
        self,
        position_offsets: torch.Tensor,
        orientation_offsets: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Apply local-frame pose deltas around the configured camera transform.

        Args:
            position_offsets: Translation deltas in the nominal camera frame, shaped ``(N, 3)``.
            orientation_offsets: Quaternion deltas in ``(w, x, y, z)`` order, shaped ``(N, 4)``.
            env_ids: Sensor environments to update. ``None`` updates every environment.
        """
        if not hasattr(self, "_nominal_offset_pos") or not hasattr(self, "_nominal_offset_quat"):
            raise RuntimeError("Camera extrinsic buffers are unavailable before sensor initialization.")

        if env_ids is None:
            resolved_env_ids = self._ALL_INDICES
        elif isinstance(env_ids, slice):
            resolved_env_ids = self._ALL_INDICES[env_ids]
        elif isinstance(env_ids, torch.Tensor):
            resolved_env_ids = env_ids.to(device=self.device, dtype=torch.long).flatten()
        else:
            resolved_env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long).flatten()

        position_offsets = torch.as_tensor(
            position_offsets,
            device=self.device,
            dtype=self._nominal_offset_pos.dtype,
        )
        orientation_offsets = torch.as_tensor(
            orientation_offsets,
            device=self.device,
            dtype=self._nominal_offset_quat.dtype,
        )
        expected_position_shape = (resolved_env_ids.numel(), 3)
        expected_orientation_shape = (resolved_env_ids.numel(), 4)
        if tuple(position_offsets.shape) != expected_position_shape:
            raise ValueError(
                f"Expected position_offsets shape {expected_position_shape}, got {tuple(position_offsets.shape)}."
            )
        if tuple(orientation_offsets.shape) != expected_orientation_shape:
            raise ValueError(
                "Expected orientation_offsets shape "
                f"{expected_orientation_shape}, got {tuple(orientation_offsets.shape)}."
            )

        position, orientation = math_utils.combine_frame_transforms(
            self._nominal_offset_pos[resolved_env_ids],
            self._nominal_offset_quat[resolved_env_ids],
            position_offsets,
            orientation_offsets,
        )
        self._offset_pos[resolved_env_ids] = position
        self._offset_quat[resolved_env_ids] = orientation


class PersistentRayCasterCamera(RandomizableCameraExtrinsicsMixin, RayCasterCamera):
    """Keep static-mesh hit points full-sized across partial sensor updates.

    Isaac Lab 2.3.2 replaces ``ray_hits_w`` with only the updated environment
    subset. That is harmless for its depth output, but breaks fused ray-hit
    visualization after asynchronous environment resets.
    """

    def _initialize_rays_impl(self) -> None:
        super()._initialize_rays_impl()
        self._initialize_extrinsic_offset_buffers()
        self._all_ray_hits_w = self.ray_hits_w

    def _update_buffers_impl(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            resolved_env_ids = self._ALL_INDICES
        elif isinstance(env_ids, torch.Tensor):
            resolved_env_ids = env_ids.to(device=self.device, dtype=torch.long)
        else:
            resolved_env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        super()._update_buffers_impl(resolved_env_ids)
        self._all_ray_hits_w[resolved_env_ids] = self.ray_hits_w
        self.ray_hits_w = self._all_ray_hits_w


@wp.kernel(enable_backward=False)
def _raycast_dynamic_meshes_closest_kernel(
    mesh_ids: wp.array2d(dtype=wp.uint64),
    ray_starts_w: wp.array2d(dtype=wp.vec3),
    ray_directions_w: wp.array2d(dtype=wp.vec3),
    mesh_positions_w: wp.array2d(dtype=wp.vec3),
    mesh_orientations_wxyz: wp.array2d(dtype=wp.vec4),
    mesh_bound_centers: wp.array2d(dtype=wp.vec3),
    mesh_bound_radii: wp.array2d(dtype=wp.float32),
    env_ids: wp.array(dtype=wp.int64),
    ray_hits_w: wp.array2d(dtype=wp.vec3),
    ray_distances: wp.array2d(dtype=wp.float32),
    ray_mesh_ids: wp.array2d(dtype=wp.int16),
    num_meshes: int,
    max_dist: float,
    use_broadphase: int,
    write_mesh_ids: int,
):
    """Find the closest dynamic-mesh hit without cross-thread atomics."""
    env_slot, ray_id = wp.tid()
    env_id = env_ids[env_slot]

    start_w = ray_starts_w[env_id, ray_id]
    direction_w = ray_directions_w[env_id, ray_id]
    direction_norm_sq = wp.dot(direction_w, direction_w)
    closest_distance = max_dist
    closest_mesh_id = int(-1)

    for mesh_id in range(num_meshes):
        orientation_wxyz = mesh_orientations_wxyz[env_id, mesh_id]
        orientation_xyzw = wp.quat(
            orientation_wxyz[1],
            orientation_wxyz[2],
            orientation_wxyz[3],
            orientation_wxyz[0],
        )
        mesh_pose = wp.transform(mesh_positions_w[env_id, mesh_id], orientation_xyzw)

        should_query = True
        if use_broadphase == 1:
            bound_center_w = wp.transform_point(mesh_pose, mesh_bound_centers[env_id, mesh_id])
            start_to_center = bound_center_w - start_w
            closest_bound_t = wp.dot(start_to_center, direction_w) / direction_norm_sq
            closest_bound_t = wp.clamp(closest_bound_t, float(0.0), closest_distance)
            center_delta = start_to_center - closest_bound_t * direction_w
            bound_radius = mesh_bound_radii[env_id, mesh_id]
            should_query = wp.dot(center_delta, center_delta) <= bound_radius * bound_radius

        if should_query:
            mesh_pose_inv = wp.transform_inverse(mesh_pose)
            start_mesh = wp.transform_point(mesh_pose_inv, start_w)
            direction_mesh = wp.transform_vector(mesh_pose_inv, direction_w)

            hit_distance = float(0.0)
            barycentric_u = float(0.0)
            barycentric_v = float(0.0)
            hit_sign = float(0.0)
            hit_normal = wp.vec3()
            hit_face = int(0)

            hit = wp.mesh_query_ray(
                mesh_ids[env_id, mesh_id],
                start_mesh,
                direction_mesh,
                closest_distance,
                hit_distance,
                barycentric_u,
                barycentric_v,
                hit_sign,
                hit_normal,
                hit_face,
            )
            if hit and hit_distance < closest_distance:
                closest_distance = hit_distance
                closest_mesh_id = mesh_id

    if closest_mesh_id >= 0:
        ray_distances[env_id, ray_id] = closest_distance
        ray_hits_w[env_id, ray_id] = start_w + closest_distance * direction_w
        if write_mesh_ids == 1:
            ray_mesh_ids[env_id, ray_id] = wp.int16(closest_mesh_id)


@wp.kernel(enable_backward=False)
def _raycast_selected_mesh_kernel(
    mesh_ids: wp.array2d(dtype=wp.uint64),
    ray_starts_w: wp.array2d(dtype=wp.vec3),
    ray_directions_w: wp.array2d(dtype=wp.vec3),
    mesh_positions_w: wp.array2d(dtype=wp.vec3),
    mesh_orientations_wxyz: wp.array2d(dtype=wp.vec4),
    mesh_selection_indices: wp.array(dtype=wp.int64),
    env_ids: wp.array(dtype=wp.int64),
    ray_hits_w: wp.array2d(dtype=wp.vec3),
    ray_distances: wp.array2d(dtype=wp.float32),
    ray_mesh_ids: wp.array2d(dtype=wp.int16),
    num_meshes: int,
    max_dist: float,
    write_mesh_ids: int,
):
    """Ray-cast only the static scene selected for each environment."""
    env_slot, ray_id = wp.tid()
    env_id = env_ids[env_slot]
    mesh_id = int(mesh_selection_indices[env_id])
    if mesh_id < 0 or mesh_id >= num_meshes:
        return

    start_w = ray_starts_w[env_id, ray_id]
    direction_w = ray_directions_w[env_id, ray_id]
    orientation_wxyz = mesh_orientations_wxyz[env_id, mesh_id]
    orientation_xyzw = wp.quat(
        orientation_wxyz[1],
        orientation_wxyz[2],
        orientation_wxyz[3],
        orientation_wxyz[0],
    )
    mesh_pose = wp.transform(mesh_positions_w[env_id, mesh_id], orientation_xyzw)
    mesh_pose_inv = wp.transform_inverse(mesh_pose)
    start_mesh = wp.transform_point(mesh_pose_inv, start_w)
    direction_mesh = wp.transform_vector(mesh_pose_inv, direction_w)

    hit_distance = float(0.0)
    barycentric_u = float(0.0)
    barycentric_v = float(0.0)
    hit_sign = float(0.0)
    hit_normal = wp.vec3()
    hit_face = int(0)

    hit = wp.mesh_query_ray(
        mesh_ids[env_id, mesh_id],
        start_mesh,
        direction_mesh,
        max_dist,
        hit_distance,
        barycentric_u,
        barycentric_v,
        hit_sign,
        hit_normal,
        hit_face,
    )
    if hit:
        ray_distances[env_id, ray_id] = hit_distance
        ray_hits_w[env_id, ray_id] = start_w + hit_distance * direction_w
        if write_mesh_ids == 1:
            ray_mesh_ids[env_id, ray_id] = wp.int16(mesh_id)


class RandomizableMultiMeshRayCasterCamera(RandomizableCameraExtrinsicsMixin, MultiMeshRayCasterCamera):
    """Isaac Lab multi-mesh camera with runtime per-environment extrinsic offsets."""

    def _initialize_rays_impl(self) -> None:
        super()._initialize_rays_impl()
        self._initialize_extrinsic_offset_buffers()


class EfficientMultiMeshRayCasterCamera(RandomizableCameraExtrinsicsMixin, MultiMeshRayCasterCamera):
    """Depth camera optimized for per-environment robot links and scene objects.

    Mesh geometry stays immutable in Warp. Dynamic motion is represented by
    transforming rays into mesh-local frames, so moving a link or object does
    not require rebuilding its BVH.
    """

    cfg: "EfficientMultiMeshRayCasterCameraCfg"

    def __init__(self, cfg: "EfficientMultiMeshRayCasterCameraCfg"):
        unsupported_types = set(cfg.data_types) - {"distance_to_camera", "distance_to_image_plane"}
        if unsupported_types:
            raise ValueError(
                "EfficientMultiMeshRayCasterCamera only supports depth outputs; "
                f"received unsupported data types: {sorted(unsupported_types)}."
            )
        self._bound_mesh_selection_indices: torch.Tensor | None = None
        self._use_mesh_selection = False
        self._tracked_mesh_targets: list[tuple[object, object, int, int]] = []
        super().__init__(cfg)

    def bind_mesh_selection_indices(self, mesh_selection_indices: torch.Tensor) -> None:
        """Bind a live per-environment mesh selector before sensor initialization.

        The tensor is referenced rather than copied so runtime scene reassignment
        becomes visible to Warp without rebuilding meshes or updating the sensor
        configuration. Callers must update the tensor in place.
        """
        if not isinstance(mesh_selection_indices, torch.Tensor):
            raise TypeError(
                f"mesh_selection_indices must be a torch.Tensor, got {type(mesh_selection_indices).__name__}."
            )
        if mesh_selection_indices.ndim != 1:
            raise ValueError(
                f"mesh_selection_indices must have shape (num_envs,), got {tuple(mesh_selection_indices.shape)}."
            )
        if mesh_selection_indices.dtype != torch.int64:
            raise ValueError(f"mesh_selection_indices must use torch.int64, got {mesh_selection_indices.dtype}.")
        if not mesh_selection_indices.is_contiguous():
            raise ValueError("mesh_selection_indices must be contiguous.")
        if self.is_initialized:
            raise RuntimeError("Mesh selection indices must be bound before sensor initialization.")
        self._bound_mesh_selection_indices = mesh_selection_indices

    def _initialize_rays_impl(self) -> None:
        super()._initialize_rays_impl()
        self._initialize_extrinsic_offset_buffers()

        if self._bound_mesh_selection_indices is None:
            self._mesh_selection_indices = torch.zeros(
                self._num_envs,
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self._mesh_selection_indices = self._bound_mesh_selection_indices
            if tuple(self._mesh_selection_indices.shape) != (self._num_envs,):
                raise ValueError(
                    f"Expected mesh_selection_indices shape ({self._num_envs},), "
                    f"got {tuple(self._mesh_selection_indices.shape)}."
                )
            sensor_device = torch.device(self.device)
            if self._mesh_selection_indices.device != sensor_device:
                raise ValueError(
                    f"mesh_selection_indices must be on {sensor_device}, got {self._mesh_selection_indices.device}."
                )
            self._use_mesh_selection = True

        mesh_start = 0
        for view, target_cfg in zip(self._mesh_views, self._raycast_targets_cfg):
            mesh_count = self._num_meshes_per_env[target_cfg.prim_expr]
            if target_cfg.track_mesh_transforms:
                if view is None:
                    raise RuntimeError(f"Tracked raycast target {target_cfg.prim_expr!r} has no transform view.")
                self._tracked_mesh_targets.append((view, target_cfg, mesh_start, mesh_count))
            mesh_start += mesh_count

        self._ray_distances = torch.full(
            (self._num_envs, self.num_rays),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        ray_mesh_id_shape = (self._num_envs, self.num_rays) if self.cfg.update_mesh_ids else (1, 1)
        self._ray_mesh_ids = torch.full(
            ray_mesh_id_shape,
            -1,
            dtype=torch.int16,
            device=self.device,
        )
        self._launch_env_ids = torch.arange(self._num_envs, dtype=torch.int64, device=self.device)
        self._image_plane_scale = self.ray_directions[..., 0].contiguous()

        bound_centers, bound_radii = self._compute_mesh_bounds()
        self._mesh_bound_centers = bound_centers
        self._mesh_bound_radii = bound_radii

        # Persistent Torch-to-Warp views. Their backing tensors are never replaced.
        self._ray_starts_w_wp = wp.from_torch(self._ray_starts_w, dtype=wp.vec3)
        self._ray_directions_w_wp = wp.from_torch(self._ray_directions_w, dtype=wp.vec3)
        self._mesh_positions_w_wp = wp.from_torch(self._mesh_positions_w, dtype=wp.vec3)
        self._mesh_orientations_w_wp = wp.from_torch(self._mesh_orientations_w, dtype=wp.vec4)
        self._mesh_bound_centers_wp = wp.from_torch(self._mesh_bound_centers, dtype=wp.vec3)
        self._mesh_bound_radii_wp = wp.from_torch(self._mesh_bound_radii, dtype=wp.float32)
        self._mesh_selection_indices_wp = wp.from_torch(self._mesh_selection_indices, dtype=wp.int64)
        self._ray_hits_w_wp = wp.from_torch(self.ray_hits_w, dtype=wp.vec3)
        self._ray_distances_wp = wp.from_torch(self._ray_distances, dtype=wp.float32)
        self._ray_mesh_ids_wp = wp.from_torch(self._ray_mesh_ids, dtype=wp.int16)
        self._launch_env_ids_wp = wp.from_torch(self._launch_env_ids, dtype=wp.int64)

    def _update_buffers_impl(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        env_ids, full_update = self._resolve_env_ids(env_ids)
        self._update_ray_infos(env_ids)
        self._frame[env_ids] += 1
        self._update_mesh_transforms()

        if full_update:
            self.ray_hits_w.fill_(float("inf"))
            self._ray_distances.fill_(float("inf"))
            if self.cfg.update_mesh_ids:
                self._ray_mesh_ids.fill_(-1)
        else:
            self.ray_hits_w[env_ids] = float("inf")
            self._ray_distances[env_ids] = float("inf")
            if self.cfg.update_mesh_ids:
                self._ray_mesh_ids[env_ids] = -1

        num_updated_envs = env_ids.numel()
        self._launch_env_ids[:num_updated_envs].copy_(env_ids)

        launch_stream = None
        if self._ray_starts_w.device.type == "cuda":
            launch_stream = wp.stream_from_torch(torch.cuda.current_stream(self._ray_starts_w.device))

        launch_device = wp.device_from_torch(self._ray_starts_w.device)
        if self._use_mesh_selection:
            wp.launch(
                kernel=_raycast_selected_mesh_kernel,
                dim=(num_updated_envs, self.num_rays),
                inputs=[
                    self._mesh_ids_wp,
                    self._ray_starts_w_wp,
                    self._ray_directions_w_wp,
                    self._mesh_positions_w_wp,
                    self._mesh_orientations_w_wp,
                    self._mesh_selection_indices_wp,
                    self._launch_env_ids_wp,
                    self._ray_hits_w_wp,
                    self._ray_distances_wp,
                    self._ray_mesh_ids_wp,
                    self._mesh_ids_wp.shape[1],
                    float(self.cfg.max_distance),
                    int(self.cfg.update_mesh_ids),
                ],
                device=launch_device,
                stream=launch_stream,
            )
        else:
            wp.launch(
                kernel=_raycast_dynamic_meshes_closest_kernel,
                dim=(num_updated_envs, self.num_rays),
                inputs=[
                    self._mesh_ids_wp,
                    self._ray_starts_w_wp,
                    self._ray_directions_w_wp,
                    self._mesh_positions_w_wp,
                    self._mesh_orientations_w_wp,
                    self._mesh_bound_centers_wp,
                    self._mesh_bound_radii_wp,
                    self._launch_env_ids_wp,
                    self._ray_hits_w_wp,
                    self._ray_distances_wp,
                    self._ray_mesh_ids_wp,
                    self._mesh_ids_wp.shape[1],
                    float(self.cfg.max_distance),
                    int(self.cfg.use_mesh_broadphase),
                    int(self.cfg.update_mesh_ids),
                ],
                device=launch_device,
                stream=launch_stream,
            )

        self._write_depth_outputs(env_ids, full_update)

        if self.cfg.update_mesh_ids:
            image_mesh_ids = self._data.image_mesh_ids.view(self._num_envs, self.num_rays)
            if full_update:
                image_mesh_ids.copy_(self._ray_mesh_ids)
            else:
                image_mesh_ids[env_ids] = self._ray_mesh_ids[env_ids]

    def _resolve_env_ids(self, env_ids: Sequence[int] | torch.Tensor | None) -> tuple[torch.Tensor, bool]:
        """Return device indices and whether every environment is updated."""
        if env_ids is None or isinstance(env_ids, slice):
            return self._ALL_INDICES, True
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)
        env_ids = env_ids.flatten().contiguous()
        return env_ids, env_ids.numel() == self._num_envs

    def _update_mesh_transforms(self) -> None:
        """Refresh only targets configured to track their world transforms."""
        for view, target_cfg, mesh_idx, mesh_count in self._tracked_mesh_targets:
            pos_w, ori_w = obtain_world_pose_from_view(view, None)
            pos_w = pos_w.squeeze(0) if pos_w.ndim == 3 else pos_w
            ori_w = ori_w.squeeze(0) if ori_w.ndim == 3 else ori_w

            if target_cfg.prim_expr in MultiMeshRayCaster.mesh_offsets:
                pos_offset, ori_offset = MultiMeshRayCaster.mesh_offsets[target_cfg.prim_expr]
                pos_w -= pos_offset
                ori_w = math_utils.quat_mul(ori_offset.expand(ori_w.shape[0], -1), ori_w)

            count = view.count
            if count != 1:
                count //= self._num_envs
                pos_w = pos_w.view(self._num_envs, count, 3)
                ori_w = ori_w.view(self._num_envs, count, 4)
            if count != mesh_count:
                raise RuntimeError(
                    f"Tracked target {target_cfg.prim_expr!r} exposes {count} meshes per environment; "
                    f"expected {mesh_count}."
                )

            self._mesh_positions_w[:, mesh_idx : mesh_idx + count] = pos_w
            self._mesh_orientations_w[:, mesh_idx : mesh_idx + count] = ori_w

    def _compute_mesh_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one conservative local-space sphere per mesh at startup."""
        if not self.cfg.use_mesh_broadphase:
            # Warp does not access these arrays when broadphase is disabled.
            # Keep valid array2d arguments without allocating one entry per
            # (environment, mesh) pair.
            return (
                torch.zeros((1, 1, 3), dtype=torch.float32, device=self.device),
                torch.zeros((1, 1), dtype=torch.float32, device=self.device),
            )

        mesh_ids = self._mesh_ids_wp.numpy()
        meshes_by_id = {mesh.id: mesh for mesh in MultiMeshRayCaster.meshes.values()}
        bounds_by_id: dict[int, tuple[np.ndarray, float]] = {}

        centers = np.empty((*mesh_ids.shape, 3), dtype=np.float32)
        radii = np.empty(mesh_ids.shape, dtype=np.float32)
        for warp_mesh_id_raw in np.unique(mesh_ids):
            warp_mesh_id = int(warp_mesh_id_raw)
            points = np.asarray(meshes_by_id[warp_mesh_id].points.numpy(), dtype=np.float32)
            lower = points.min(axis=0)
            upper = points.max(axis=0)
            center = 0.5 * (lower + upper)
            radius = float(np.linalg.norm(points - center, axis=-1).max())
            bounds_by_id[warp_mesh_id] = center, radius

        for warp_mesh_id, (center, radius) in bounds_by_id.items():
            mesh_mask = mesh_ids == warp_mesh_id
            centers[mesh_mask] = center
            # Pad slightly so floating-point tangencies cannot reject a real hit.
            radii[mesh_mask] = radius * 1.001 + 1.0e-4

        centers_tensor = torch.from_numpy(centers).to(device=self.device)
        radii_tensor = torch.from_numpy(radii).to(device=self.device)
        return centers_tensor.contiguous(), radii_tensor.contiguous()

    def _write_depth_outputs(self, env_ids: torch.Tensor, full_update: bool) -> None:
        """Convert ray distance to configured camera depth outputs in-place."""
        if "distance_to_image_plane" in self.cfg.data_types:
            output = self._data.output["distance_to_image_plane"].view(self._num_envs, self.num_rays)
            if full_update:
                torch.mul(self._ray_distances, self._image_plane_scale, out=output)
                self._apply_depth_clipping(output)
            else:
                partial_depth = self._ray_distances[env_ids] * self._image_plane_scale[env_ids]
                self._apply_depth_clipping(partial_depth)
                output[env_ids] = partial_depth

        if "distance_to_camera" in self.cfg.data_types:
            output = self._data.output["distance_to_camera"].view(self._num_envs, self.num_rays)
            if full_update:
                output.copy_(self._ray_distances)
                self._apply_depth_clipping(output)
            else:
                partial_depth = self._ray_distances[env_ids].clone()
                self._apply_depth_clipping(partial_depth)
                output[env_ids] = partial_depth

    def _apply_depth_clipping(self, depth: torch.Tensor) -> None:
        if self.cfg.depth_clipping_behavior == "max":
            depth.clamp_(max=self.cfg.max_distance)
            depth.nan_to_num_(nan=self.cfg.max_distance, posinf=self.cfg.max_distance, neginf=0.0)
        elif self.cfg.depth_clipping_behavior == "zero":
            invalid = ~torch.isfinite(depth) | (depth > self.cfg.max_distance)
            depth.masked_fill_(invalid, 0.0)


@configclass
class EfficientMultiMeshRayCasterCameraCfg(MultiMeshRayCasterCameraCfg):
    """Configuration for :class:`EfficientMultiMeshRayCasterCamera`."""

    class_type: type = EfficientMultiMeshRayCasterCamera
    use_mesh_broadphase: bool = True
    """Whether to reject rays against a mesh's bounding sphere before querying its BVH."""
