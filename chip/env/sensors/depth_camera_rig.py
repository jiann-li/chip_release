"""Depth-camera assembly for static and transformed scene meshes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import field
from typing import TYPE_CHECKING, Literal

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors.camera import CameraData
from isaaclab.sensors.ray_caster import (
    MultiMeshRayCasterCameraCfg,
    RayCasterCameraCfg,
    patterns,
)
from isaaclab.utils import configclass

from chip.env.sensors.efficient_multi_mesh_ray_caster_camera import (
    EfficientMultiMeshRayCasterCamera,
    EfficientMultiMeshRayCasterCameraCfg,
    PersistentRayCasterCamera,
    RandomizableMultiMeshRayCasterCamera,
)

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from isaaclab.terrains import TerrainImporter

    from chip.env.tasks.mdp.scene import SceneManager


RaycastTarget = MultiMeshRayCasterCameraCfg.RaycastTargetCfg | str


def _default_extrinsic_position_ranges_m() -> dict[str, tuple[float, float]]:
    return {axis: (-0.005, 0.005) for axis in ("x", "y", "z")}


def _default_extrinsic_rotation_ranges_rad() -> dict[str, tuple[float, float]]:
    half_degree = 0.008726646259971648
    return {axis: (-half_degree, half_degree) for axis in ("roll", "pitch", "yaw")}


@configclass
class DepthCameraExtrinsicDrCfg:
    """Per-episode camera-mount perturbations sampled by the reset event."""

    enabled: bool = False
    """Whether reset events randomize the camera extrinsics."""

    position_ranges_m: dict[str, tuple[float, float]] = field(default_factory=_default_extrinsic_position_ranges_m)
    """Local camera-frame translation ranges in meters for ``x``, ``y``, and ``z``."""

    rotation_ranges_rad: dict[str, tuple[float, float]] = field(default_factory=_default_extrinsic_rotation_ranges_rad)
    """Local camera-frame Euler ranges in radians for ``roll``, ``pitch``, and ``yaw``."""

    def validate(self) -> None:
        """Validate all configured axis ranges."""
        range_groups = (
            ("position_ranges_m", self.position_ranges_m, ("x", "y", "z")),
            ("rotation_ranges_rad", self.rotation_ranges_rad, ("roll", "pitch", "yaw")),
        )
        for name, ranges, axes in range_groups:
            if set(ranges) != set(axes):
                raise ValueError(f"{name} must contain exactly {axes}, got {tuple(ranges)}.")
            for axis in axes:
                bounds = ranges[axis]
                if len(bounds) != 2 or bounds[0] > bounds[1]:
                    raise ValueError(f"Invalid {name}[{axis!r}] range: {bounds}.")


def _default_camera_pattern() -> patterns.PinholeCameraPatternCfg:
    """Create the default 64x48 pinhole pattern approximating a D435."""
    return patterns.PinholeCameraPatternCfg(
        focal_length=24.0,
        horizontal_aperture=45.55029920231422,
        vertical_aperture=26.60683446973291,
        width=64,
        height=48,
    )


def _default_static_camera_cfg() -> RayCasterCameraCfg:
    """Create the default immutable-scene camera configuration."""
    return RayCasterCameraCfg(
        prim_path="/World/envs/env_.*/Robot/base",
        update_period=1 / 10,
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        mesh_prim_paths=[],
        pattern_cfg=_default_camera_pattern(),
        data_types=["distance_to_image_plane"],
        max_distance=8.0,
        depth_clipping_behavior="max",
        debug_vis=False,
    )


def _default_dynamic_camera_cfg() -> EfficientMultiMeshRayCasterCameraCfg:
    """Create the default transformed-mesh camera configuration."""
    return EfficientMultiMeshRayCasterCameraCfg(
        prim_path="/World/envs/env_.*/Robot/base",
        update_period=1 / 10,
        offset=EfficientMultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        mesh_prim_paths=[],
        pattern_cfg=_default_camera_pattern(),
        data_types=["distance_to_image_plane"],
        max_distance=8.0,
        depth_clipping_behavior="max",
        reference_meshes=True,
        update_mesh_ids=False,
        use_mesh_broadphase=True,
        debug_vis=False,
    )


def _default_legacy_camera_cfg() -> MultiMeshRayCasterCameraCfg:
    """Create the default Isaac Lab multi-mesh camera configuration."""
    return MultiMeshRayCasterCameraCfg(
        prim_path="/World/envs/env_.*/Robot/base",
        update_period=1 / 10,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        mesh_prim_paths=[],
        pattern_cfg=_default_camera_pattern(),
        data_types=["distance_to_image_plane"],
        max_distance=8.0,
        depth_clipping_behavior="max",
        reference_meshes=True,
        update_mesh_ids=False,
        debug_vis=False,
    )


@configclass
class DepthCameraRigCfg:
    """Configuration for a static/dynamic ray-cast depth-camera rig."""

    static_camera: RayCasterCameraCfg = field(default_factory=_default_static_camera_cfg)
    """Camera used for the immutable terrain or scene mesh."""

    dynamic_camera: EfficientMultiMeshRayCasterCameraCfg = field(default_factory=_default_dynamic_camera_cfg)
    """Camera used for transformed robot and object meshes."""

    legacy_camera: MultiMeshRayCasterCameraCfg = field(default_factory=_default_legacy_camera_cfg)
    """Isaac Lab multi-mesh camera retained for performance comparisons."""

    extrinsic_dr: DepthCameraExtrinsicDrCfg = field(default_factory=DepthCameraExtrinsicDrCfg)
    """Reset-time camera extrinsic domain randomization."""

    backend: Literal["hybrid", "legacy_multimesh"] = "hybrid"
    """Ray-casting implementation to instantiate."""

    primary_sensor_name: str = "depth_camera"
    """Scene sensor name consumed by the depth observation."""

    dynamic_sensor_name: str = "depth_camera_dynamic"
    """Diagnostic name for the hybrid rig's internal transformed-mesh camera."""

    visible_robot_body_names: list[str] = field(default_factory=list)
    """Robot body-name patterns whose visual meshes may occlude the camera."""

    include_scene_usd: bool = True
    """Whether to include an enabled occupancy scene USD as a ray-cast target."""

    include_scene_objects: bool = True
    """Whether to include movable and static objects managed by ``SceneManager``."""

    def replace_camera_fields(self, **camera_fields: object) -> DepthCameraRigCfg:
        """Return a copy with common camera fields replaced for every backend."""
        return self.replace(
            static_camera=self.static_camera.replace(**camera_fields),
            dynamic_camera=self.dynamic_camera.replace(**camera_fields),
            legacy_camera=self.legacy_camera.replace(**camera_fields),
        )

    def get_primary_camera_cfg(
        self,
    ) -> RayCasterCameraCfg | EfficientMultiMeshRayCasterCameraCfg | MultiMeshRayCasterCameraCfg:
        """Return the camera configuration defining the rig's public image contract."""
        if self.backend == "legacy_multimesh":
            return self.legacy_camera
        return self.static_camera

    @property
    def data_types(self) -> list[str]:
        """Return the public output channels exposed through :attr:`DepthCameraRig.data`."""
        return self.get_primary_camera_cfg().data_types


DEFAULT_DEPTH_CAMERA_RIG_CFG = DepthCameraRigCfg()
"""Reusable 10 Hz, 64x48, 8 m hybrid depth-camera configuration."""


class DepthCameraRig:
    """Logical scene sensor backed by static and transformed-mesh ray casters.

    The rig is registered once in ``InteractiveScene.sensors`` and exposes the same
    ``data.output``/``frame``/``image_shape`` surface as an Isaac Lab camera. Hybrid
    backend details remain private: static and dynamic ray-caster outputs are fused
    here before observations or recorders consume them.
    """

    def __init__(self, cfg: DepthCameraRigCfg):
        self.cfg = cfg
        self.cfg.extrinsic_dr.validate()
        self.primary_sensor: (
            PersistentRayCasterCamera | EfficientMultiMeshRayCasterCamera | RandomizableMultiMeshRayCasterCamera | None
        )
        self.dynamic_sensor: EfficientMultiMeshRayCasterCamera | None
        self.primary_sensor = None
        self.dynamic_sensor = None
        self._data = CameraData(output={})
        self._fused_ray_hits_w: torch.Tensor | None = None
        self._is_setup = False

    @property
    def data(self) -> CameraData:
        """Return current camera data, fusing hybrid backend outputs in meters."""
        primary_sensor = self._require_primary_sensor()
        primary_data = primary_sensor.data
        if self.dynamic_sensor is None:
            return primary_data

        dynamic_data = self.dynamic_sensor.data
        self._data.pos_w = primary_data.pos_w
        self._data.quat_w_world = primary_data.quat_w_world
        self._data.image_shape = primary_data.image_shape
        self._data.intrinsic_matrices = primary_data.intrinsic_matrices
        self._data.info = primary_data.info

        for data_type in self.cfg.data_types:
            if data_type not in primary_data.output or data_type not in dynamic_data.output:
                raise KeyError(f"Hybrid depth camera requires output {data_type!r} from both backend sensors.")
            primary_output = primary_data.output[data_type]
            dynamic_output = dynamic_data.output[data_type]
            if primary_output.shape != dynamic_output.shape:
                raise RuntimeError(
                    f"Hybrid depth output shape mismatch for {data_type!r}: "
                    f"{tuple(primary_output.shape)} vs {tuple(dynamic_output.shape)}."
                )

            fused_output = self._data.output.get(data_type)
            if (
                fused_output is None
                or fused_output.shape != primary_output.shape
                or fused_output.dtype != primary_output.dtype
                or fused_output.device != primary_output.device
            ):
                fused_output = torch.empty_like(primary_output)
                self._data.output[data_type] = fused_output
            torch.minimum(primary_output, dynamic_output, out=fused_output)

        return self._data

    @property
    def data_types(self) -> tuple[str, ...]:
        """Return names of image channels available from :attr:`data`."""
        return tuple(self.cfg.data_types)

    @property
    def image_shape(self) -> tuple[int, int]:
        """Return the public camera image shape as ``(height, width)``."""
        camera_cfg = self.cfg.get_primary_camera_cfg()
        return camera_cfg.pattern_cfg.height, camera_cfg.pattern_cfg.width

    @property
    def max_distance(self) -> float:
        """Return the maximum reported ray distance in meters."""
        return float(self.cfg.get_primary_camera_cfg().max_distance)

    @property
    def frame(self) -> torch.Tensor:
        """Return the latest frame shared by every active backend component."""
        primary_sensor = self._require_primary_sensor()
        _ = self.data
        if self.dynamic_sensor is None:
            return primary_sensor.frame
        return torch.minimum(primary_sensor.frame, self.dynamic_sensor.frame)

    @property
    def ray_hits_w(self) -> torch.Tensor:
        """Return nearest-hit world points from the logical fused camera."""
        primary_sensor = self._require_primary_sensor()
        _ = self.data
        if self.dynamic_sensor is None:
            return primary_sensor.ray_hits_w

        data_type = (
            "distance_to_image_plane" if "distance_to_image_plane" in self.cfg.data_types else self.cfg.data_types[0]
        )
        primary_depth = primary_sensor.data.output[data_type].view(primary_sensor.frame.shape[0], -1)
        dynamic_depth = self.dynamic_sensor.data.output[data_type].view(primary_sensor.frame.shape[0], -1)
        use_dynamic = (dynamic_depth < primary_depth).unsqueeze(-1)

        primary_hits = primary_sensor.ray_hits_w
        dynamic_hits = self.dynamic_sensor.ray_hits_w
        if self._fused_ray_hits_w is None or self._fused_ray_hits_w.shape != primary_hits.shape:
            self._fused_ray_hits_w = torch.empty_like(primary_hits)
        torch.where(use_dynamic, dynamic_hits, primary_hits, out=self._fused_ray_hits_w)
        return self._fused_ray_hits_w

    @property
    def is_initialized(self) -> bool:
        """Return whether every active backend sensor has initialized."""
        sensors = self.component_sensors
        return bool(sensors and all(sensor.is_initialized for sensor in sensors))

    @property
    def has_debug_vis_implementation(self) -> bool:
        """Return whether any internal backend supports debug visualization."""
        return any(sensor.has_debug_vis_implementation for sensor in self.component_sensors)

    @property
    def component_sensors(
        self,
    ) -> tuple[
        PersistentRayCasterCamera | EfficientMultiMeshRayCasterCamera | RandomizableMultiMeshRayCasterCamera,
        ...,
    ]:
        """Return internal backend sensors for diagnostics only."""
        primary_sensor = self._require_primary_sensor()
        if self.dynamic_sensor is None:
            return (primary_sensor,)
        return primary_sensor, self.dynamic_sensor

    @property
    def component_sensor_names(self) -> tuple[str, ...]:
        """Return stable diagnostic names for internal backend sensors."""
        if self.dynamic_sensor is None:
            return (self.cfg.primary_sensor_name,)
        return self.cfg.primary_sensor_name, self.cfg.dynamic_sensor_name

    def update(self, dt: float, force_recompute: bool = False) -> None:
        """Advance timestamps for every internal backend sensor."""
        for sensor in self.component_sensors:
            sensor.update(dt, force_recompute=force_recompute)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Reset every internal backend sensor."""
        for sensor in self.component_sensors:
            sensor.reset(env_ids)

    def set_debug_vis(self, debug_vis: bool) -> bool:
        """Forward debug-visualization state to every backend sensor."""
        results = [sensor.set_debug_vis(debug_vis) for sensor in self.component_sensors]
        return any(results)

    def set_extrinsic_offsets(
        self,
        env_ids: torch.Tensor,
        position_offsets: torch.Tensor,
        orientation_offsets: torch.Tensor,
    ) -> None:
        """Apply one shared per-environment extrinsic delta to every active ray caster."""
        if self.primary_sensor is None:
            raise RuntimeError("Depth camera sensors are unavailable before DepthCameraRig.setup().")

        sensors = [self.primary_sensor]
        if self.dynamic_sensor is not None:
            sensors.append(self.dynamic_sensor)
        for sensor in sensors:
            sensor.set_extrinsic_offsets(position_offsets, orientation_offsets, env_ids)

    def setup(
        self,
        *,
        scene: InteractiveScene,
        terrain: TerrainImporter | None,
        robot_prim_path: str,
        scene_manager: SceneManager,
    ) -> None:
        """Create and register configured sensors from the assembled scene."""
        if self._is_setup:
            raise RuntimeError("DepthCameraRig.setup() may only be called once.")
        self._is_setup = True
        if not self.cfg.primary_sensor_name:
            raise ValueError("DepthCameraRig primary_sensor_name must not be empty.")
        if self.cfg.primary_sensor_name == self.cfg.dynamic_sensor_name:
            raise ValueError("DepthCameraRig primary and dynamic sensor names must differ.")
        if self.cfg.primary_sensor_name in scene.sensors:
            raise KeyError(f"Scene sensor {self.cfg.primary_sensor_name!r} is already registered.")

        static_mesh_paths = self._get_static_mesh_paths(terrain)
        dynamic_mesh_targets = self._get_dynamic_mesh_targets(robot_prim_path, scene_manager)
        static_mesh_selection_indices = None
        if len(static_mesh_paths) > 1:
            static_mesh_selection_indices = scene_manager.env_collision_mesh_indices
            if static_mesh_selection_indices is None:
                # Backward compatibility for TerrainImporters that still expose one
                # independently imported mesh per scene.
                if scene_manager.env_scene_indices is not None and len(static_mesh_paths) == scene_manager.num_scenes:
                    static_mesh_selection_indices = scene_manager.env_scene_indices
                else:
                    raise RuntimeError(
                        f"Found {len(static_mesh_paths)} static collision meshes for "
                        f"{scene_manager.num_scenes} scenes, but SceneManager has no "
                        "per-environment collision-mesh mapping."
                    )
            if tuple(static_mesh_selection_indices.shape) != (scene_manager.num_envs,):
                raise RuntimeError(
                    "Expected one static collision-mesh index per environment, got "
                    f"{tuple(static_mesh_selection_indices.shape)}."
                )
            min_mesh_idx = int(static_mesh_selection_indices.min().item())
            max_mesh_idx = int(static_mesh_selection_indices.max().item())
            if min_mesh_idx < 0 or max_mesh_idx >= len(static_mesh_paths):
                raise RuntimeError(
                    f"Static collision-mesh indices span [{min_mesh_idx}, {max_mesh_idx}], "
                    f"but only {len(static_mesh_paths)} meshes were found."
                )

        if self.cfg.backend == "hybrid":
            self._setup_hybrid(
                static_mesh_paths,
                dynamic_mesh_targets,
                static_mesh_selection_indices,
            )
        elif self.cfg.backend == "legacy_multimesh":
            self._setup_legacy(static_mesh_paths, dynamic_mesh_targets)
        else:
            raise ValueError(
                f"Unsupported depth camera backend={self.cfg.backend!r}; expected 'hybrid' or 'legacy_multimesh'."
            )
        scene.sensors[self.cfg.primary_sensor_name] = self

    def _setup_hybrid(
        self,
        static_mesh_paths: list[str],
        dynamic_mesh_targets: list[RaycastTarget],
        static_mesh_selection_indices: torch.Tensor | None,
    ) -> None:
        """Build independent static and transformed-mesh camera components."""
        if static_mesh_paths:
            if len(static_mesh_paths) == 1:
                camera_cfg = self.cfg.static_camera.replace(mesh_prim_paths=static_mesh_paths)
                self.primary_sensor = PersistentRayCasterCamera(camera_cfg)
            else:
                camera_cfg = self._make_static_multimesh_camera_cfg(static_mesh_paths)
                self.primary_sensor = EfficientMultiMeshRayCasterCamera(camera_cfg)
                if static_mesh_selection_indices is None:
                    raise RuntimeError("Static multi-scene camera requires per-environment mesh selection indices.")
                self.primary_sensor.bind_mesh_selection_indices(static_mesh_selection_indices)

            if dynamic_mesh_targets:
                dynamic_cfg = self.cfg.dynamic_camera.replace(mesh_prim_paths=dynamic_mesh_targets)
                self.dynamic_sensor = EfficientMultiMeshRayCasterCamera(dynamic_cfg)
            return

        if dynamic_mesh_targets:
            # Preserve the primary sensor contract in scenes without a static mesh.
            dynamic_cfg = self.cfg.dynamic_camera.replace(mesh_prim_paths=dynamic_mesh_targets)
            self.primary_sensor = EfficientMultiMeshRayCasterCamera(dynamic_cfg)
            return

        raise RuntimeError("Depth camera requires at least one terrain, robot, scene, or object mesh.")

    def _setup_legacy(
        self,
        static_mesh_paths: list[str],
        dynamic_mesh_targets: list[RaycastTarget],
    ) -> None:
        """Build Isaac Lab's legacy multi-mesh camera component."""
        mesh_targets = [*static_mesh_paths, *dynamic_mesh_targets]
        if not mesh_targets:
            raise RuntimeError("Depth camera requires at least one terrain, robot, scene, or object mesh.")

        camera_cfg = self.cfg.legacy_camera.replace(mesh_prim_paths=mesh_targets)
        self.primary_sensor = RandomizableMultiMeshRayCasterCamera(camera_cfg)

    def _require_primary_sensor(
        self,
    ) -> PersistentRayCasterCamera | EfficientMultiMeshRayCasterCamera | RandomizableMultiMeshRayCasterCamera:
        """Return the primary backend sensor or fail before setup."""
        if self.primary_sensor is None:
            raise RuntimeError("Depth camera sensor is unavailable before DepthCameraRig.setup().")
        return self.primary_sensor

    @staticmethod
    def _get_static_mesh_paths(terrain: TerrainImporter | None) -> list[str]:
        """Return scene mesh prims without the sibling fallback ground plane.

        ``TerrainImporter`` may place an automatically created ground plane and
        subsequently imported scene meshes below the same configured path.
        Isaac Lab 2.3.2's ``RayCaster`` prioritizes a Plane found below a parent
        target, silently ignoring tables, walls, and other scene geometry.
        """
        if terrain is None:
            return []
        if terrain.terrain_prim_paths:
            scene_mesh_prefix = f"{terrain.cfg.prim_path.rstrip('/')}/scene_terrain"
            scene_mesh_paths = [
                path
                for path in terrain.terrain_prim_paths
                if path == scene_mesh_prefix or path.startswith(f"{scene_mesh_prefix}_")
            ]
            if scene_mesh_paths:
                return sorted(scene_mesh_paths)
            return terrain.terrain_prim_paths[-1:]
        return [terrain.cfg.prim_path]

    def _make_static_multimesh_camera_cfg(
        self,
        static_mesh_paths: list[str],
    ) -> EfficientMultiMeshRayCasterCameraCfg:
        """Copy the public static-camera contract onto the broadphase multi-mesh backend."""
        static_cfg = self.cfg.static_camera
        return self.cfg.dynamic_camera.replace(
            prim_path=static_cfg.prim_path,
            update_period=static_cfg.update_period,
            history_length=static_cfg.history_length,
            debug_vis=static_cfg.debug_vis,
            offset=static_cfg.offset,
            data_types=static_cfg.data_types,
            depth_clipping_behavior=static_cfg.depth_clipping_behavior,
            pattern_cfg=static_cfg.pattern_cfg,
            max_distance=static_cfg.max_distance,
            drift_range=static_cfg.drift_range,
            ray_cast_drift_range=static_cfg.ray_cast_drift_range,
            visualizer_cfg=static_cfg.visualizer_cfg,
            mesh_prim_paths=static_mesh_paths,
            reference_meshes=True,
            update_mesh_ids=False,
            # Every environment selects exactly one scene mesh. A second
            # per-mesh bounding-sphere test would add work without rejecting
            # the scene containing the camera.
            use_mesh_broadphase=False,
        )

    def _get_dynamic_mesh_targets(
        self,
        robot_prim_path: str,
        scene_manager: SceneManager,
    ) -> list[RaycastTarget]:
        """Build per-environment robot and object targets, excluding other robots."""
        mesh_targets: list[RaycastTarget] = []

        robot_prim_path = robot_prim_path.rstrip("/")
        for body_name_pattern in self.cfg.visible_robot_body_names:
            if "/" in body_name_pattern:
                raise ValueError(
                    "DepthCameraRig visible_robot_body_names entries must be body-name patterns, "
                    f"not prim paths: {body_name_pattern!r}."
                )
            mesh_targets.append(
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr=f"{robot_prim_path}/{body_name_pattern}/visuals",
                    is_shared=True,
                    track_mesh_transforms=True,
                )
            )

        occupancy_cfg = scene_manager.cfg.occupancy
        if self.cfg.include_scene_usd and occupancy_cfg is not None and occupancy_cfg.enable_scene_usd:
            mesh_targets.append(occupancy_cfg.scene_usd_prim_path)

        if self.cfg.include_scene_objects:
            object_cfgs = [
                *scene_manager.cfg.movable_objects.values(),
                *scene_manager.cfg.static_objects.values(),
            ]
            for object_cfg in object_cfgs:
                mesh_targets.append(
                    MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                        prim_expr=self._get_object_prim_expr(object_cfg),
                        is_shared=not isinstance(object_cfg.spawn, sim_utils.MultiAssetSpawnerCfg),
                        track_mesh_transforms=True,
                    )
                )

        return mesh_targets

    @staticmethod
    def _get_object_prim_expr(object_cfg: RigidObjectCfg) -> str:
        """Return a target rooted at the object's trackable rigid body.

        Converted USD assets retain the rigid root link below the configured
        asset Xform. Targeting the outer Xform falls back to a slow
        ``XFormPrimView`` whose headless pose updates are unreliable, so the
        rigid-body path is resolved from the USD itself.
        """
        prim_expr = object_cfg.prim_path.rstrip("/")
        if not isinstance(object_cfg.spawn, sim_utils.UsdFileCfg):
            return prim_expr

        from pxr import Usd, UsdPhysics

        usd_path = object_cfg.spawn.usd_path
        asset_stage = Usd.Stage.Open(usd_path)
        if asset_stage is None or not asset_stage.GetDefaultPrim().IsValid():
            raise RuntimeError(f"Unable to open USD default prim for depth target {usd_path!r}.")

        default_prim = asset_stage.GetDefaultPrim()
        rigid_root_paths = []
        for prim in Usd.PrimRange(default_prim):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            parent = prim.GetParent()
            if parent and parent.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            rigid_root_paths.append(prim.GetPath().MakeRelativePath(default_prim.GetPath()))

        if len(rigid_root_paths) != 1:
            found_paths = [str(path) for path in rigid_root_paths]
            raise RuntimeError(f"Expected one rigid root for depth target {usd_path!r}, found {found_paths}.")
        return f"{prim_expr}/{rigid_root_paths[0]}"
