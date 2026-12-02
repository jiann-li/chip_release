import glob
import json
import os
from dataclasses import field
from typing import Dict, List, Optional, Tuple

import cv2
import isaaclab.sim as sim_utils
import numpy as np
import torch
import trimesh
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply
from pxr import Usd, UsdPhysics
from tqdm import tqdm

from chip.utils.scene_sharding import (
    VALID_SCENE_SHARD_COST_MODES,
    estimate_scene_cost,
    partition_scene_costs,
)

# Define cache directory relative to this file
# chip/env/tasks/mdp/scene.py -> chip/data/assets/.cached
CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data/assets/.cached"))


@configclass
class SceneOccupancyCfg:
    """Configuration for scene occupancy/heightmap data.

    Scene occupancy grids are loaded from .npy or .npz files containing 3D voxel data.
    The voxels are converted to 2D heightmaps for navigation and collision queries.

    Supported formats:
        - **.npy** (TRUMANS): Y-up raw data (X, Y_up, Z).
          Permuted to Isaac convention at load time.
        - **.npz** (GRScenes): Already in Isaac Z-up convention (X, Y, Z_up).
          Contains metadata: grid, bounds, voxel_size, coordinate_system, source_usd.

    Grid sizing:
        When ``scene_x/y/z_voxels`` are ``None`` (default), the grid dimensions are
        auto-detected by batch-loading all files first, finding the maximum extent
        in each axis, and padding smaller grids to match.  Explicit values override
        auto-detection.

    Coordinate system (output):
        - Isaac Z-up: (X, Y, Z_up)
        - Scene origin is always at the **centre** of the occupancy grid.
    """

    scene_data_files: list[str] = field(default_factory=list)
    """List of scene .npy/.npz files, directories, or JSON manifests containing scene paths."""

    voxel_size: float = 0.02
    """Size of voxels in meters (before scaling)."""

    height_scale: float = 0.8
    # Alternative: use 1.0 for no scaling. Kept for reference.
    """Global scale factor applied to scene geometry (affects voxel size and bounds)."""

    # Passable heightmap settings
    use_passable_heightmap: bool = True
    """Whether to compute passable heightmaps instead of max-height heightmaps.

    When enabled, the heightmap for each (X, Y) column records the **floor surface**
    height that a robot can walk on, rather than the highest occupied voxel.
    Overhead structures (door beams, shelves, bridges) with sufficient vertical
    clearance (>= ``passable_height``) are treated as passable — their floor
    height is used instead of the ceiling height.

    The original max-height heightmaps are still stored in ``global_max_heightmaps``
    for terrain mesh generation.
    """

    passable_height: float = 1.5
    """Minimum vertical clearance (in meters) to consider a column as passable.

    For each voxel column, if there is a continuous gap of empty voxels above
    the floor surface that is >= this value, the column is considered walkable
    and the floor height is used.  Otherwise the max-height (wall) is used.

    Should roughly match the robot height.  Only used when
    ``use_passable_heightmap`` is True.
    """

    # Scene grid dimensions (number of voxels).  None = auto-detect from loaded files.
    scene_x_voxels: Optional[int] = None
    """Number of voxels in X dimension.  None → auto-detect (max across all loaded scenes)."""

    scene_y_voxels: Optional[int] = None
    """Number of voxels in Y dimension.  None → auto-detect (max across all loaded scenes)."""

    scene_z_voxels: Optional[int] = None
    """Number of voxels in Z dimension.  None → auto-detect (max across all loaded scenes)."""

    # Visualization settings
    enable_visualization: bool = False
    """Whether to enable scene heightmap visualization."""

    vis_resolution: float = 0.1
    """Resolution for heightmap visualization in meters."""

    # Terrain mesh generation
    enable_terrain_mesh: bool = False
    """Whether to generate terrain mesh geometry from heightmaps.

    When enabled, the SceneManager will create actual collidable terrain
    geometry from the loaded heightmaps. This allows the robot to physically
    interact with (walk on, collide with) the scene obstacles.
    """

    terrain_mesh_mode: str = "heightmap"
    """Mode for generating terrain mesh. Options:
    - 'heightmap': Generate mesh from 2D heightmap (fast, low poly, only top surface)
    - 'marching_cubes': Generate mesh from 3D voxels using marching cubes (smooth, handles overhangs)
    """

    terrain_collision_mesh_max_faces: Optional[int] = 8_000_000
    """Maximum faces per exact PhysX terrain collision mesh.

    Spatially adjacent scene meshes are concatenated into chunks without
    decimation or vertex modification. This keeps the number of PhysX
    colliders low while avoiding cooking failures for oversized meshes.
    Set to ``None`` to combine every scene into one collision mesh.
    """

    max_scenes: Optional[int] = None
    """Maximum number of scenes to load. If None, load all scenes.
    Use this to limit memory usage when you have many scene files.
    """

    scene_sharding: str = "none"
    """Distributed scene-sharding mode. Options:
    - 'none': Every rank loads every scene (backward-compatible default).
    - 'surface': Cost-balance scenes across ranks using estimated voxel surface complexity.
    - 'file_size': Cost-balance scenes using file size without scanning occupancy grids.

    Sharding uses the global ``RANK`` and ``WORLD_SIZE`` set by ``torchrun``.
    ``max_scenes`` is applied to the global scene list before it is sharded.
    """

    keep_voxels_in_memory: bool = False
    """Whether to keep 3D voxel data in memory after loading.
    - False (default): Discard voxels after terrain mesh generation to save memory.
      Only heightmaps are kept for collision checking.
    - True: Keep voxels for runtime voxel-based queries (uses more memory).
    """

    store_clearance_as_fp16: bool = True
    """Whether to store per-scene clearance maps in float16 instead of float32.

    Clearance maps are only used for threshold comparisons during floor sampling,
    so float16 is typically sufficient and roughly halves their memory footprint.
    """

    cache_valid_floor_indices: bool = True
    """Whether to cache valid floor-cell indices for each (scene, clearance radius).

        This avoids re-running ``torch.nonzero`` on the full clearance grid every time
        ``sample_floor_positions`` is called with the same clearance threshold.
        """

    terrain_prim_path: str = "/World/scene_terrain"
    """USD prim path for the generated scene terrain."""

    terrain_physics_material: sim_utils.RigidBodyMaterialCfg = field(
        default_factory=lambda: sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
    )
    """Physics material for scene terrain."""

    terrain_collision_group: int = -1
    """Collision group for scene terrain. -1 means collide with everything."""

    terrain_visual_material: sim_utils.VisualMaterialCfg = field(
        default_factory=lambda: sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.8, 0.85, 0.9),  # Bright grayish-blue
            metallic=0.0,
            roughness=0.8,
        )
    )
    """Visual material for terrain mesh. Default is a bright matte surface."""

    # USD scene loading (loads original preprocessed USD as collidable geometry)
    enable_scene_usd: bool = False
    """Whether to load the original preprocessed USD scene files into the simulation.

    When enabled, the SceneManager will spawn the preprocessed USD geometry
    (with centering and collision APIs already baked in) as static collidable
    prims.  This is independent of ``enable_terrain_mesh`` — the default flat
    ground plane from the environment config remains; USD scenes sit on top.

    USD paths are resolved from:
      1. Explicit ``scene_usd_files`` list (if provided).
      2. ``source_usd`` metadata embedded in ``.npz`` voxel files.

    Requires GRScenes-style ``.npz`` files or explicit ``scene_usd_files``.
    TRUMANS ``.npy`` files have no associated USD.
    """

    scene_usd_files: list[str] = field(default_factory=list)
    """Explicit list of preprocessed USD file paths for scene loading.

    If empty, USD paths are extracted from ``source_usd`` metadata in ``.npz``
    files during loading.
    """

    scene_usd_prim_path: str = "/World/scenes"
    """USD prim path under which scene geometry is spawned.

    Each scene gets a child prim:
    ``/World/scenes/scene_0``, ``/World/scenes/scene_1``, etc.
    """


@configclass
class SceneManagerCfg:
    """Configuration for the scene manager."""

    movable_objects: Dict[str, RigidObjectCfg] = field(default_factory=dict)
    """Dictionary of movable (dynamic) rigid objects."""

    static_objects: Dict[str, RigidObjectCfg] = field(default_factory=dict)
    """Dictionary of static (kinematic) rigid objects."""

    occupancy: Optional[SceneOccupancyCfg] = None
    """Optional scene occupancy configuration. If None, no occupancy data is loaded."""

    mesh_sample_points_per_object: int = 64
    """Number of points to sample per movable object mesh."""

    bps_num_points: int = 1024
    """Number of points in the Basis Point Set (BPS)."""

    enable_bps: bool = True
    """Whether to compute BPS features."""

    enable_ig: bool = True
    """Whether to compute IG features."""

    ig_body_indices: Optional[List[int]] = None
    """List of body indices to compute IG features for. If None, all bodies are used."""

    enable_object_visualization: bool = False
    """Whether to visualize sampled object points."""

    sampling_seed: int = 42
    """Random seed for deterministic mesh and BPS point sampling."""

    # Object contact sensor settings
    enable_object_contact_sensor: bool = False
    """Whether to create contact sensors for movable objects.

    When enabled, a ContactSensor is created per movable object with
    ``filter_prim_paths_expr`` set to the configured terrain collider and robot
    link paths. The sensor reports pair-wise forces in ``force_matrix_w``.
    """

    object_contact_sensor_history_length: int = 3
    """Number of past physics steps to store in the contact force history buffer."""

    object_contact_sensor_force_threshold: float = 1.0
    """Force norm threshold (N) for binary in-contact detection."""

    object_contact_filter_terrain: bool = True
    """Whether to filter contact forces against terrain prims (ground plane and scene terrain)."""

    object_contact_filter_robot: bool = False
    """Whether to filter contact forces against robot prims."""


class SceneManager:
    """
    Manages the lifecycle and state of non-robot entities in the environment.
    Handles spawning, resetting, and state retrieval for movable and static objects.
    Also manages scene occupancy data (heightmaps) for navigation tasks.
    """

    def __init__(self, cfg: SceneManagerCfg, env: DirectRLEnv):
        self.cfg = cfg
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs

        # Rigid object management
        self.movable_objects: Dict[str, RigidObject] = {}
        self.static_objects: Dict[str, RigidObject] = {}
        self._all_objects: Dict[str, RigidObject] = {}
        self.object_masks: Dict[str, torch.Tensor] = {}

        # Mesh sampling data
        self._mesh_local_points: Dict[str, torch.Tensor] = {}
        self.object_point_visualizer: Optional[VisualizationMarkers] = None
        self.bps_visualizer: Optional[VisualizationMarkers] = None
        self._bps_points: Optional[torch.Tensor] = None

        # Occupancy/heightmap management
        self.global_heightmaps: Optional[torch.Tensor] = None
        self.global_max_heightmaps: Optional[torch.Tensor] = None  # Original max-height heightmaps (for terrain mesh)
        self.global_voxels: Optional[torch.Tensor] = None
        self.num_scenes: int = 0
        self.env_scene_indices: Optional[torch.Tensor] = None
        # Exact collision chunks may each contain multiple scenes. These live tensors
        # keep scene and environment assignments mapped to TerrainImporter mesh order.
        self.scene_collision_mesh_indices: Optional[torch.Tensor] = None
        self.env_collision_mesh_indices: Optional[torch.Tensor] = None
        self.heightmap_visualizer: Optional[VisualizationMarkers] = None

        # Scene metadata for sampling - clearance maps per scene (distance transform)
        self.scene_clearance: List[torch.Tensor] = []  # List of (X, Y) tensors with clearance in meters
        self._valid_floor_indices_cache: Dict[Tuple[int, int], torch.Tensor] = {}

        # Per-scene bounds (Isaac metres).  Shape (num_scenes,) each.
        # When all scenes share the same config-based bounds (TRUMANS) these are
        # uniform tensors; for GRScenes they can differ per scene.
        self._scene_x_min: Optional[torch.Tensor] = None  # (num_scenes,)
        self._scene_y_min: Optional[torch.Tensor] = None  # (num_scenes,)

        # Derived occupancy parameters (computed if occupancy is enabled)
        self._occ_scaled_voxel_size: float = 0.0
        self._occ_scene_x_min: float = 0.0
        self._occ_scene_y_min: float = 0.0
        self._occ_scene_x_size: int = 0
        self._occ_scene_y_size: int = 0
        self._occ_scene_z_size: int = 0

        # Visualization grid (pre-computed if visualization enabled)
        self._vis_points_x: Optional[torch.Tensor] = None
        self._vis_points_y: Optional[torch.Tensor] = None
        self._vis_indices_i: Optional[torch.Tensor] = None
        self._vis_indices_j: Optional[torch.Tensor] = None

        # Terrain management
        self.terrain_importer: Optional[TerrainImporter] = None
        self.scene_terrain_meshes: List[trimesh.Trimesh] = []
        self._terrain_is_static: bool = False  # Set to True when terrain mesh is created
        self._scene_origins: Optional[torch.Tensor] = None  # (num_scenes, 3) world origins per scene
        self._env_terrain_rows: Optional[torch.Tensor] = None
        self._env_terrain_cols: Optional[torch.Tensor] = None

        # USD scene management (original preprocessed USD geometry)
        self._scene_usd_paths: List[Optional[str]] = []  # Per-scene USD file paths (None if unavailable)
        self._scene_meters_per_unit: List[float] = []  # Per-scene meters_per_unit (from npz metadata)
        self._scene_centering_translations: List[np.ndarray] = []  # Per-scene centering offset in metres (from npz)
        self._scene_extents: List[np.ndarray] = []  # Per-scene physical extent (x,y,z) in metres (from npz)
        self._scene_source_files: List[str] = []  # Files assigned to this distributed rank

        # Object contact sensor management
        self.object_contact_sensors: Dict[str, ContactSensor] = {}
        self._object_contact_terrain_filter_count = 0

        # Initialize occupancy if configured
        if self.cfg.occupancy is not None:
            self._setup_occupancy()

        # Ensure cache directory exists
        if not os.path.exists(CACHE_DIR):
            os.makedirs(CACHE_DIR, exist_ok=True)

    def setup_scene(self, fallback_terrain_cfg=None, env_spacing: Optional[float] = None) -> Optional[TerrainImporter]:
        """
        Unified scene setup: rigid objects, terrain, and USD scenes.

        Instantiates RigidObjects, sets up terrain (from heightmaps or fallback
        config), and spawns USD scene geometry if enabled.

        Args:
            fallback_terrain_cfg: Default terrain config used when
                ``enable_terrain_mesh`` is disabled.  If None, no terrain is created.
            env_spacing: Override environment spacing.  If None, uses
                ``scene.cfg.env_spacing``.

        Returns:
            The ``TerrainImporter`` instance, or None if no terrain config provided.
        """
        # Setup Movable Objects
        for obj_name, obj_cfg in self.cfg.movable_objects.items():
            # Ensure these are dynamic if not explicitly set (though usually handled by cfg)
            self.env.scene.rigid_objects[obj_name] = RigidObject(obj_cfg)
            self.movable_objects[obj_name] = self.env.scene.rigid_objects[obj_name]
            self._all_objects[obj_name] = self.movable_objects[obj_name]

        # Setup Static Objects
        for obj_name, obj_cfg in self.cfg.static_objects.items():
            # Static objects are also RigidObjects but typically kinematic
            self.env.scene.rigid_objects[obj_name] = RigidObject(obj_cfg)
            self.static_objects[obj_name] = self.env.scene.rigid_objects[obj_name]
            self._all_objects[obj_name] = self.static_objects[obj_name]

        # Initialize masks
        for obj_name in self._all_objects.keys():
            self.object_masks[obj_name] = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        # Pre-sample object meshes
        if self.cfg.mesh_sample_points_per_object > 0:
            self._presample_object_meshes()

        # Generate BPS points
        if self.cfg.enable_bps:
            self._bps_points = self.generate_bps_points(
                self.cfg.bps_num_points, 1.0, self.device, seed=self.cfg.sampling_seed
            )

        # ---- Terrain & USD scene setup ------------------------------------
        if env_spacing is None:
            env_spacing = self.env.scene.cfg.env_spacing

        occ_cfg = self.cfg.occupancy
        terrain: Optional[TerrainImporter] = None

        # Step 1: Create terrain geometry
        if occ_cfg is not None and occ_cfg.enable_terrain_mesh and len(self.scene_terrain_meshes) > 0:
            terrain = self._create_terrain_mesh(env_spacing)

        if terrain is None and fallback_terrain_cfg is not None:
            fallback_terrain_cfg.num_envs = self.num_envs
            fallback_terrain_cfg.env_spacing = env_spacing
            terrain = fallback_terrain_cfg.class_type(fallback_terrain_cfg)

        # Step 2: Spawn USD scene geometry (if enabled)
        if occ_cfg is not None and occ_cfg.enable_scene_usd:
            self.setup_scene_usd(env_spacing)
            if terrain is not None:
                self._apply_scene_origins_to_terrain(terrain)

        self.terrain_importer = terrain
        if self.cfg.enable_object_contact_sensor and self.movable_objects:
            self._setup_object_contact_sensors()
        return terrain

    @property
    def bps_points(self) -> torch.Tensor:
        """Get the generated Basis Point Set (BPS) points."""
        if self._bps_points is None:
            raise RuntimeError("BPS points have not been generated. Call setup_scene() first.")
        return self._bps_points

    def _presample_object_meshes(self):
        """Extracts and caches local mesh points for all movable objects using IsaacLab mesh utils."""
        num_samples = self.cfg.mesh_sample_points_per_object
        seed = self.cfg.sampling_seed

        # Try to import required libraries
        try:
            import omni.usd
            import trimesh
            from isaaclab.utils.mesh import create_trimesh_from_geom_mesh, create_trimesh_from_geom_shape
            from pxr import Usd, UsdGeom
        except ImportError as e:
            # If imports fail, check if we have cached data for all objects
            all_cached = True
            for obj_name in self.movable_objects.keys():
                cache_filename = f"mesh_{obj_name}_{num_samples}_{seed}.pt"
                cache_path = os.path.join(CACHE_DIR, cache_filename)
                if not os.path.exists(cache_path):
                    all_cached = False
                    break

            if all_cached:
                print(f"[SceneManager] Libraries missing ({e}) but cached meshes found. Loading from cache.")
                for obj_name in self.movable_objects.keys():
                    cache_filename = f"mesh_{obj_name}_{num_samples}_{seed}.pt"
                    cache_path = os.path.join(CACHE_DIR, cache_filename)
                    self._mesh_local_points[obj_name] = torch.load(cache_path, map_location=self.device)
                return
            else:
                print(
                    f"[SceneManager] Warning: Required libraries not found ({e}) and cache incomplete. "
                    "Skipping mesh sampling."
                )
                return

        stage = omni.usd.get_context().get_stage()
        # If stage is None (e.g. running without GUI/Kit fully loaded?), try loading from cache
        if not stage:
            for obj_name in self.movable_objects.keys():
                cache_filename = f"mesh_{obj_name}_{num_samples}_{seed}.pt"
                cache_path = os.path.join(CACHE_DIR, cache_filename)
                if os.path.exists(cache_path):
                    print(f"[SceneManager] Stage not ready, loading {obj_name} mesh from cache.")
                    self._mesh_local_points[obj_name] = torch.load(cache_path, map_location=self.device)
                else:
                    print(f"[SceneManager] Warning: Stage not ready and no cache for {obj_name}.")
            return

        for obj_name, obj in self.movable_objects.items():
            # Check cache first
            cache_filename = f"mesh_{obj_name}_{num_samples}_{seed}.pt"
            cache_path = os.path.join(CACHE_DIR, cache_filename)

            if os.path.exists(cache_path):
                try:
                    self._mesh_local_points[obj_name] = torch.load(cache_path, map_location=self.device)
                    print(f"[SceneManager] Loaded cached mesh points for {obj_name}")
                    continue
                except Exception as e:
                    print(f"[SceneManager] Error loading cache for {obj_name}: {e}. Re-sampling.")

            # Use the first environment's prim as the source geometry
            prim_path = obj.cfg.prim_path.replace("env_.*", "env_0")
            root_prim = stage.GetPrimAtPath(prim_path)

            if not root_prim.IsValid():
                print(f"[SceneManager] Warning: Prim not found at {prim_path}")
                continue

            all_meshes = []

            # Traverse all children to find Mesh or primitive prims
            # For URDF objects, meshes are typically under /baseLink/visuals/
            for prim in Usd.PrimRange(root_prim):
                prim_path_str = str(prim.GetPath())

                # Skip collision geometry - only use visual meshes
                if "/collisions" in prim_path_str:
                    continue

                if "/visuals" in prim_path_str:
                    prim = stage.GetPrimAtPath(prim_path_str + f"/{obj_name}/World/mesh")
                    if not prim.IsValid():
                        continue
                try:
                    # Try to create trimesh from geometry mesh
                    if prim.IsA(UsdGeom.Mesh):
                        mesh = create_trimesh_from_geom_mesh(prim)
                        if mesh is not None:
                            # Get transform relative to root
                            xform_mesh = UsdGeom.Xformable(prim)
                            mat_mesh = xform_mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            xform_root = UsdGeom.Xformable(root_prim)
                            mat_root = xform_root.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            mat_rel = mat_mesh * mat_root.GetInverse()
                            mat_rel_np = np.array(mat_rel)

                            # Apply transform to mesh vertices
                            mesh.apply_transform(mat_rel_np)
                            all_meshes.append(mesh)
                            # print(f"[SceneManager] Found mesh at {prim_path_str} with {len(mesh.vertices)} vertices")

                    # Try primitive shapes (Cube, Sphere, Cylinder, etc.)
                    elif prim.GetTypeName() in ["Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Plane"]:
                        mesh = create_trimesh_from_geom_shape(prim)
                        if mesh is not None:
                            # Get transform relative to root
                            xform_mesh = UsdGeom.Xformable(prim)
                            mat_mesh = xform_mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            xform_root = UsdGeom.Xformable(root_prim)
                            mat_root = xform_root.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            mat_rel = mat_mesh * mat_root.GetInverse()
                            mat_rel_np = np.array(mat_rel)

                            mesh.apply_transform(mat_rel_np)
                            all_meshes.append(mesh)
                            # print(f"[SceneManager] Found primitive {prim.GetTypeName()} at {prim_path_str}")

                except Exception as e:
                    print(f"[SceneManager] Warning: Failed to process prim {prim.GetPath()}: {e}")
                    continue

            if all_meshes:
                # Combine all meshes and sample surface points
                combined_mesh = trimesh.util.concatenate(all_meshes)

                # Use fixed seed for deterministic sampling
                np.random.seed(self.cfg.sampling_seed + hash(obj_name) % 10000)
                sampled_points, _ = trimesh.sample.sample_surface(combined_mesh, num_samples)

                # Store as tensor on device
                tensor_points = torch.tensor(sampled_points, device=self.device, dtype=torch.float32)
                self._mesh_local_points[obj_name] = tensor_points

                # Save to cache
                try:
                    torch.save(tensor_points, cache_path)
                    print(f"[SceneManager] Sampled and cached {num_samples} points for {obj_name}")
                except Exception as e:
                    print(f"[SceneManager] Warning: Failed to save cache for {obj_name}: {e}")

            else:
                print(f"[SceneManager] Warning: No mesh geometry found for {obj_name}")
                # Debug: print the prim hierarchy
                # print(f"[SceneManager] Prim hierarchy under {prim_path}:")
                # for prim in Usd.PrimRange(root_prim):
                #     print(f"  - {prim.GetPath()} (type: {prim.GetTypeName()})")
                # Fallback: single point at origin
                self._mesh_local_points[obj_name] = torch.zeros((num_samples, 3), device=self.device)

    def sample_object_mesh_points(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get world-frame sampled points for a specific object.

        Returns:
            points_w: (num_envs, num_points, 3)
            mask: (num_envs,) visibility mask
        """
        if name not in self._mesh_local_points:
            raise ValueError(f"No mesh points cached for {name}")

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        # Get object state
        pos_w, quat_w, mask = self.get_object_pose(name, env_ids)

        # Get local points
        local_points = self._mesh_local_points[name]  # (P, 3)
        num_points = local_points.shape[0]
        num_envs = len(env_ids)

        # Transform to world frame
        # Expand dimensions for broadcasting: (N, 1, 4) and (N, P, 3)
        quat_expanded = quat_w.unsqueeze(1).expand(-1, num_points, -1)
        local_expanded = local_points.unsqueeze(0).expand(num_envs, -1, -1)

        # Rotate and translate
        points_rotated = quat_apply(quat_expanded, local_expanded)
        points_w = points_rotated + pos_w.unsqueeze(1)

        return points_w, mask

    @staticmethod
    def generate_bps_points(
        num_points: int, radius: float, device: torch.device, seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate random Basis Point Set (BPS) points uniformly within a sphere.

        Args:
            num_points: Number of points to generate.
            radius: Radius of the sphere.
            device: Device to create tensor on.
            seed: Optional random seed for deterministic generation.

        Returns:
            points: (num_points, 3) tensor of points in local frame.
        """
        # Check cache
        cache_seed = seed if seed is not None else 0
        cache_filename = f"bps_{num_points}_{radius:.2f}_{cache_seed}.pt"
        cache_path = os.path.join(CACHE_DIR, cache_filename)

        if os.path.exists(cache_path):
            try:
                points = torch.load(cache_path, map_location=device)
                print(f"[SceneManager] Loaded cached BPS points from {cache_filename}")
                return points
            except Exception as e:
                print(f"[SceneManager] Error loading BPS cache: {e}. Re-generating.")

        # Set seed for deterministic generation if provided
        if seed is not None:
            torch.manual_seed(seed)

        # Sample random directions (normal distribution)
        direction = torch.randn(num_points, 3, device=device)
        direction = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-6)

        # Sample random magnitudes (cube root for uniform volume sampling)
        u = torch.rand(num_points, 1, device=device)
        magnitude = radius * (u ** (1 / 3))

        points = direction * magnitude

        # Save to cache
        try:
            torch.save(points, cache_path)
            # print(f"[SceneManager] Generated and cached BPS points to {cache_filename}")
        except Exception as e:
            print(f"[SceneManager] Warning: Failed to save BPS cache: {e}")

        return points

    def compute_ig(
        self,
        body_pos_w: torch.Tensor,
        root_rot_w: torch.Tensor,
        object_name: str,
        env_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute Interaction Geometry (IG) features.

        Args:
            body_pos_w: (N, num_bodies, 3) World frame body positions.
            root_rot_w: (N, 4) World frame root orientation (w, x, y, z).
            object_name: Name of the object to interact with.
            env_ids: Environment indices.

        Returns:
            ig_features: (N, num_bodies * 3) Flattened IG features.
        """
        if env_ids is None:
            env_ids = torch.arange(body_pos_w.shape[0], device=self.device)

        # Filter body positions if indices are specified
        if self.cfg.ig_body_indices is not None:
            body_pos_w = body_pos_w[:, self.cfg.ig_body_indices]

        # 1. Get object points in world frame
        # obj_points_w: (N, P, 3)
        obj_points_w, _ = self.sample_object_mesh_points(object_name, env_ids)

        # 2. Compute vectors to nearest object point
        # body_pos_w: (N, B, 3)
        # obj_points_w: (N, P, 3)

        # Use torch.cdist to find nearest neighbors without creating (N, B, P, 3) tensor
        # This saves memory during broadcasting
        dists = torch.cdist(body_pos_w, obj_points_w)  # (N, B, P)

        # Find nearest point index for each body part
        min_indices = torch.argmin(dists, dim=2)  # (N, B)

        # Gather nearest object points
        batch_indices = torch.arange(len(env_ids), device=self.device).unsqueeze(1).expand_as(min_indices)
        nearest_points_w = obj_points_w[batch_indices, min_indices]  # (N, B, 3)

        # Vector from body to object
        raw_vec_w = nearest_points_w - body_pos_w  # (N, B, 3)

        # 3. Rotate to Heading Frame
        # Calculate heading quaternion (yaw only) from root_rot_w
        roll, pitch, yaw = euler_xyz_from_quat(root_rot_w)
        half_yaw = yaw * 0.5
        cy = torch.cos(half_yaw)
        sy = torch.sin(half_yaw)
        zeros = torch.zeros_like(cy)

        # Inverse of heading quaternion (conjugate for unit quat: w, -x, -y, -z)
        # Heading quat is (cy, 0, 0, sy), so inverse is (cy, 0, 0, -sy)
        heading_quat_inv = torch.stack([cy, zeros, zeros, -sy], dim=-1)

        # Rotate vectors
        # quat_apply expects (N, 4) and (N, 3). We have (N, B, 3).
        # Expand quat to (N, B, 4)
        heading_inv_expanded = heading_quat_inv.unsqueeze(1).expand(-1, raw_vec_w.shape[1], -1)
        vec_heading = quat_apply(heading_inv_expanded, raw_vec_w)

        # 4. Apply IG Transformation
        # IG = (d / (|d| + eps)) * exp(-5 * |d|)
        dist = torch.norm(vec_heading, dim=-1, keepdim=True)
        ig = (vec_heading / (dist + 1e-6)) * torch.exp(-5.0 * dist)

        return ig.reshape(len(env_ids), -1)

    def compute_bps(
        self,
        root_pos_w: torch.Tensor,
        root_rot_w: torch.Tensor,
        object_name: str,
        bps_points_local: torch.Tensor,
        env_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute Basis Point Set (BPS) features (distances to nearest object points).

        Args:
            root_pos_w: (N, 3) World frame root position.
            root_rot_w: (N, 4) World frame root orientation.
            object_name: Name of the object.
            bps_points_local: (M, 3) Local frame basis points.
            env_ids: Environment indices.

        Returns:
            bps_distances: (N, M) Distances to nearest object point.
        """
        if env_ids is None:
            env_ids = torch.arange(root_pos_w.shape[0], device=self.device)

        num_envs = len(env_ids)
        num_bps = bps_points_local.shape[0]

        # 1. Transform BPS points to World Frame
        # bps_points_local: (M, 3) -> (N, M, 3)
        bps_local_expanded = bps_points_local.unsqueeze(0).expand(num_envs, -1, -1)
        root_rot_expanded = root_rot_w.unsqueeze(1).expand(-1, num_bps, -1)

        # Rotate
        bps_w = quat_apply(root_rot_expanded, bps_local_expanded)
        # Translate
        bps_w += root_pos_w.unsqueeze(1)

        # 2. Get object points
        obj_points_w, _ = self.sample_object_mesh_points(object_name, env_ids)  # (N, P, 3)

        # 3. Compute distances
        # bps_w: (N, M, 3)
        # obj_points_w: (N, P, 3)

        # Use torch.cdist for memory efficient distance computation (N, M, P)
        # This avoids materializing the (N, M, P, 3) difference tensor which saves ~3x memory
        dists = torch.cdist(bps_w.to(dtype=torch.float16), obj_points_w.to(dtype=torch.float16))

        # Min distance to any object point
        min_dists = torch.clip(torch.min(dists, dim=2).values, max=10.0).to(dtype=torch.float32)  # (N, M)

        return min_dists

    # ========== Occupancy/Heightmap Methods ==========

    def _setup_occupancy(self) -> None:
        """Initialize occupancy data from configuration."""
        occ_cfg = self.cfg.occupancy

        # Voxel size is always from config
        self._occ_scaled_voxel_size = occ_cfg.voxel_size

        # Load scenes — this sets _occ_scene_x/y/z_size via auto-detection or config
        self.global_heightmaps, self.global_max_heightmaps, self.global_voxels = self._load_scenes()

        # Scene origin is always the centre of the (padded) grid
        self._occ_scene_x_min = -(self._occ_scene_x_size / 2.0) * occ_cfg.voxel_size
        self._occ_scene_y_min = -(self._occ_scene_y_size / 2.0) * occ_cfg.voxel_size
        self.num_scenes = self.global_heightmaps.shape[0] if self.global_heightmaps.numel() > 0 else 0

        if self.num_scenes == 0:
            print(f"[SceneManager] Warning: No scene files found in {occ_cfg.scene_data_files}. Using dummy heightmap.")
        else:
            print(f"[SceneManager] Loaded {self.num_scenes} scenes.")
            self._compute_scene_metadata()

            # Generate terrain meshes if enabled
            if occ_cfg.enable_terrain_mesh:
                self._generate_terrain_meshes()

                # Discard voxels after mesh generation to save memory
                if not occ_cfg.keep_voxels_in_memory and self.global_voxels.numel() > 0:
                    voxel_mem_mb = self.global_voxels.numel() / (1024 * 1024)
                    self.global_voxels = torch.empty(0, device=self.device)
                    print(f"[SceneManager] Discarded voxel data to save memory (~{voxel_mem_mb:.1f} MB)")

        # Assign random scene to each environment
        self.env_scene_indices = torch.randint(0, self.num_scenes, (self.num_envs,), device=self.device)

        # Setup visualization grid if enabled
        if occ_cfg.enable_visualization:
            self._setup_visualization_grid()

    def _load_scenes(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load scene files and compute global heightmaps.

        Supports both TRUMANS `.npy` (Y-up) and GRScenes `.npz` (Isaac Z-up) files.
        Files are auto-detected by extension. JSON manifests must contain a list of
        `.npy`/`.npz` paths.

        Loading is done in two phases:
          1. **Batch load** — all files are loaded into a list of raw Isaac-convention
             numpy arrays (variable shapes).
          2. **Auto-detect & pad** — the target grid dimensions are determined
             (max across all loaded grids per axis, or from config if explicitly set),
             then every grid is centre-padded/cropped to that uniform shape and
             heightmaps are computed.

        Side-effect: sets ``self._occ_scene_x/y/z_size``.

        Returns:
            Tuple of:
            - Heightmaps tensor (num_scenes, target_x, target_y) — passable or max depending on config
            - Max heightmaps tensor (num_scenes, target_x, target_y) — always max-height
            - Voxels tensor (num_scenes, target_x, target_y, target_z) or empty
        """
        occ_cfg = self.cfg.occupancy
        scene_files = []

        for path in occ_cfg.scene_data_files:
            if os.path.isdir(path):
                # Discover both .npy and .npz
                scene_files.extend(sorted(glob.glob(os.path.join(path, "**/*.npy"), recursive=True)))
                scene_files.extend(sorted(glob.glob(os.path.join(path, "**/*.npz"), recursive=True)))
            elif os.path.isfile(path) and (path.endswith(".npy") or path.endswith(".npz")):
                scene_files.append(path)
            elif os.path.isfile(path) and path.endswith(".json"):
                with open(path, encoding="utf-8") as manifest_file:
                    manifest_paths = json.load(manifest_file)
                if not isinstance(manifest_paths, list) or not all(isinstance(item, str) for item in manifest_paths):
                    raise ValueError(f"Scene manifest must contain a JSON list of paths: {path}")
                invalid_paths = [
                    item
                    for item in manifest_paths
                    if not (os.path.isfile(item) and (item.endswith(".npy") or item.endswith(".npz")))
                ]
                if invalid_paths:
                    preview = ", ".join(invalid_paths[:3])
                    suffix = " ..." if len(invalid_paths) > 3 else ""
                    raise FileNotFoundError(
                        f"Scene manifest contains {len(invalid_paths)} missing or unsupported paths: {preview}{suffix}"
                    )
                scene_files.extend(manifest_paths)

        if not scene_files:
            _empty = torch.empty(0, device=self.device)
            return _empty, _empty, _empty

        # Limit number of scenes if configured
        if occ_cfg.max_scenes is not None and len(scene_files) > occ_cfg.max_scenes:
            print(f"[SceneManager] Limiting to {occ_cfg.max_scenes} scenes (found {len(scene_files)})")
            scene_files = scene_files[: occ_cfg.max_scenes]

        scene_files = self._shard_scene_files(scene_files)
        self._scene_source_files = scene_files

        # ---- Phase 1: batch-load raw Isaac voxels (variable shapes) --------
        raw_grids: list[np.ndarray] = []  # each (Xi, Yi, Zi) Isaac convention
        usd_paths: list[Optional[str]] = []  # parallel list of source USD paths
        mpu_list: list[float] = []  # parallel list of meters_per_unit
        ct_list: list[np.ndarray] = []  # parallel list of centering_translation (3,)
        extent_list: list[np.ndarray] = []  # parallel list of scene_extent (3,)

        for file_path in tqdm(scene_files, desc="[SceneManager] Loading scenes (raw)", unit="scene"):
            try:
                grid, meta = self._load_single_scene(file_path)
                if grid is None:
                    continue
                raw_grids.append(grid)
                usd_paths.append(meta["source_usd"])
                mpu_list.append(meta["meters_per_unit"])
                ct_list.append(meta["centering_translation"])
                extent_list.append(meta["scene_extent"])
            except Exception as e:
                print(f"[SceneManager] Error loading {file_path}: {e}")

        if not raw_grids:
            _empty = torch.empty(0, device=self.device)
            return _empty, _empty, _empty

        # ---- Phase 2: determine target grid dimensions ---------------------
        max_x = max(g.shape[0] for g in raw_grids)
        max_y = max(g.shape[1] for g in raw_grids)
        max_z = max(g.shape[2] for g in raw_grids)

        target_x = occ_cfg.scene_x_voxels if occ_cfg.scene_x_voxels is not None else max_x
        target_y = occ_cfg.scene_y_voxels if occ_cfg.scene_y_voxels is not None else max_y
        target_z = occ_cfg.scene_z_voxels if occ_cfg.scene_z_voxels is not None else max_z

        # Persist resolved grid sizes on the manager
        self._occ_scene_x_size = target_x
        self._occ_scene_y_size = target_y
        self._occ_scene_z_size = target_z

        print(
            f"[SceneManager] Target grid: ({target_x}, {target_y}, {target_z})  "
            f"(detected max: ({max_x}, {max_y}, {max_z}), "
            f"config override: x={occ_cfg.scene_x_voxels}, y={occ_cfg.scene_y_voxels}, z={occ_cfg.scene_z_voxels})"
        )

        # ---- Phase 3: centre-pad every grid & compute heightmaps -----------
        heightmaps = []
        max_heightmaps = []
        voxels_list = []
        keep_voxels = occ_cfg.keep_voxels_in_memory or occ_cfg.terrain_mesh_mode == "marching_cubes"

        # Scene origin = grid centre → uniform x_min / y_min for all scenes
        centred_x_min = -(target_x / 2.0) * occ_cfg.voxel_size
        centred_y_min = -(target_y / 2.0) * occ_cfg.voxel_size
        scene_x_mins = []
        scene_y_mins = []

        for idx, grid in enumerate(tqdm(raw_grids, desc="[SceneManager] Padding & heightmaps", unit="scene")):
            src_x, src_y, src_z = grid.shape

            # Centre-pad / crop to (target_x, target_y, target_z)
            padded = np.zeros((target_x, target_y, target_z), dtype=bool)

            off_x = (target_x - src_x) // 2
            off_y = (target_y - src_y) // 2
            off_z = (target_z - src_z) // 2

            sx_s, sy_s, sz_s = max(0, -off_x), max(0, -off_y), max(0, -off_z)
            sx_e = min(src_x, target_x - off_x)
            sy_e = min(src_y, target_y - off_y)
            sz_e = min(src_z, target_z - off_z)

            dx_s, dy_s, dz_s = max(0, off_x), max(0, off_y), max(0, off_z)
            dx_e = dx_s + (sx_e - sx_s)
            dy_e = dy_s + (sy_e - sy_s)
            dz_e = dz_s + (sz_e - sz_s)

            padded[dx_s:dx_e, dy_s:dy_e, dz_s:dz_e] = grid[sx_s:sx_e, sy_s:sy_e, sz_s:sz_e]

            voxels_isaac = torch.tensor(padded, device=self.device, dtype=torch.bool)
            hm, max_hm = self._compute_heightmaps_from_isaac_voxels(voxels_isaac)
            heightmaps.append(hm)
            max_heightmaps.append(max_hm)

            scene_x_mins.append(centred_x_min)
            scene_y_mins.append(centred_y_min)

            if keep_voxels:
                voxels_list.append(voxels_isaac)
            else:
                voxels_list.append(None)

        # Store per-scene bounds (uniform, all centred)
        self._scene_x_min = torch.tensor(scene_x_mins, device=self.device, dtype=torch.float32)
        self._scene_y_min = torch.tensor(scene_y_mins, device=self.device, dtype=torch.float32)

        # Store per-scene USD paths, unit scales, centering info, and extents (from npz metadata)
        self._scene_usd_paths = usd_paths
        self._scene_meters_per_unit = mpu_list
        self._scene_centering_translations = ct_list
        self._scene_extents = extent_list

        # Stack heightmaps
        stacked_heightmaps = torch.stack(heightmaps)
        stacked_max_heightmaps = torch.stack(max_heightmaps)

        # Stack voxels only if we have them (not None placeholders)
        if voxels_list and voxels_list[0] is not None:
            stacked_voxels = torch.stack(voxels_list)
        else:
            stacked_voxels = torch.empty(0, device=self.device)

        return stacked_heightmaps, stacked_max_heightmaps, stacked_voxels

    def _shard_scene_files(self, scene_files: list[str]) -> list[str]:
        """Cost-balance scene files across distributed ranks when configured."""
        mode = self.cfg.occupancy.scene_sharding
        if mode == "none":
            return scene_files
        if mode not in VALID_SCENE_SHARD_COST_MODES:
            valid_modes = ", ".join(["none", *sorted(VALID_SCENE_SHARD_COST_MODES)])
            raise ValueError(f"Unknown scene_sharding mode '{mode}'. Expected one of: {valid_modes}.")

        try:
            rank = int(os.environ.get("RANK", "0"))
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError as error:
            raise ValueError("RANK and WORLD_SIZE must be integers when scene sharding is enabled.") from error

        if world_size <= 0:
            raise ValueError(f"WORLD_SIZE must be positive, got {world_size}.")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"RANK must be in [0, WORLD_SIZE), got rank={rank}, world_size={world_size}.")
        if world_size == 1:
            print(f"[SceneManager] scene_sharding='{mode}' has no effect with WORLD_SIZE=1.")
            return scene_files
        if len(scene_files) < world_size:
            raise ValueError(
                f"Cannot shard {len(scene_files)} scenes across {world_size} ranks without empty ranks. "
                "Add more scenes, reduce WORLD_SIZE, or set scene_sharding=none."
            )

        estimated_costs: list[Optional[int]] = []
        cost_errors: list[tuple[str, Exception]] = []
        scene_iterator = tqdm(
            scene_files,
            desc=f"[SceneManager] Estimating scene costs ({mode})",
            unit="scene",
            disable=rank != 0,
        )
        for file_path in scene_iterator:
            try:
                estimated_costs.append(estimate_scene_cost(file_path, mode))
            except Exception as error:
                estimated_costs.append(None)
                cost_errors.append((file_path, error))

        if cost_errors:
            valid_costs = [cost for cost in estimated_costs if cost is not None]
            fallback_cost = int(np.median(valid_costs)) if valid_costs else 1
            estimated_costs = [cost if cost is not None else fallback_cost for cost in estimated_costs]
            if rank == 0:
                for file_path, error in cost_errors[:3]:
                    print(f"[SceneManager] Warning: Could not estimate cost for {file_path}: {error}")
                print(f"[SceneManager] Warning: Used fallback cost {fallback_cost:,} for {len(cost_errors)} scene(s).")

        costs = [int(cost) for cost in estimated_costs]
        shards, shard_costs = partition_scene_costs(costs, world_size)
        local_scene_files = [scene_files[index] for index in shards[rank]]

        min_cost = min(shard_costs)
        max_cost = max(shard_costs)
        mean_cost = sum(shard_costs) / len(shard_costs)
        imbalance = ((max_cost / mean_cost) - 1.0) * 100.0 if mean_cost > 0 else 0.0
        if rank == 0:
            print(
                f"[SceneManager] Cost-sharded {len(scene_files)} scenes across {world_size} ranks "
                f"(mode={mode}, min/mean/max cost={min_cost:,}/{mean_cost:,.0f}/{max_cost:,}, "
                f"max imbalance={imbalance:.1f}%)."
            )
        print(
            f"[SceneManager] rank={rank}/{world_size}: assigned {len(local_scene_files)} scenes "
            f"with estimated cost {shard_costs[rank]:,}."
        )
        return local_scene_files

    # -- Scene file loader --------------------------------------------------

    def _load_single_scene(self, file_path: str) -> Tuple[Optional[np.ndarray], dict]:
        """Load a single voxel occupancy file and return it in Isaac (X, Y, Z_up) convention.

        The format is auto-detected from the loaded data:

        - **NpzFile with** ``coordinate_system == 'isaac_z_up'`` (GRScenes) —
          reads the ``grid`` key, already in Isaac ``(X, Y, Z_up)`` convention.
          Also extracts ``source_usd``, ``centering_translation``, ``scene_extent``,
          and ``meters_per_unit`` metadata if present.
        - **Raw ndarray** (TRUMANS ``.npy``) — Y-up data ``(Raw_X, Y_up, Raw_Z)``,
          permuted to Isaac via ``transpose(2, 0, 1)``.

        No padding or heightmap computation is done here — that is handled
        in ``_load_scenes``.

        Returns:
            Tuple of:
            - Isaac-convention boolean numpy array ``(X, Y, Z_up)``, or ``None`` on failure.
            - Metadata dict with keys:
              ``source_usd`` (Optional[str]), ``meters_per_unit`` (float),
              ``centering_translation`` (np.ndarray (3,) — raw-axis centering offset
              that was baked into the USD; records the original scene centroid/floor),
              ``scene_extent`` (np.ndarray (3,)).
        """
        occ_cfg = self.cfg.occupancy
        data = np.load(file_path, allow_pickle=True)

        default_meta: dict = {
            "source_usd": None,
            "meters_per_unit": 1.0,
            "centering_translation": np.zeros(3, dtype=np.float64),
            "scene_extent": np.zeros(3, dtype=np.float64),
        }

        if isinstance(data, np.ndarray):
            # ---- Raw .npy (TRUMANS, Y-up) ----------------------------------
            voxels_np = data.astype(bool)
            if voxels_np.ndim != 3:
                print(f"[SceneManager] Skipping {file_path}: expected 3D array, got {voxels_np.ndim}D")
                return None, default_meta
            # Y-up (Raw_X, Y_up, Raw_Z) → Isaac (Raw_Z, Raw_X, Y_up) = (Isaac_X, Isaac_Y, Isaac_Z_up)
            isaac_grid = np.transpose(voxels_np, (2, 0, 1))
            # Derive extent from grid shape for .npy (no bounds metadata)
            default_meta["scene_extent"] = np.array(
                [s * occ_cfg.voxel_size for s in isaac_grid.shape], dtype=np.float64
            )
            return isaac_grid, default_meta

        # ---- .npz archive — check metadata to determine convention ---------
        coord_sys = str(data["coordinate_system"]) if "coordinate_system" in data else None

        if coord_sys == "isaac_z_up":
            # GRScenes format: grid is already Isaac (X, Y, Z_up)
            if "grid" not in data:
                print(f"[SceneManager] Skipping {file_path}: missing 'grid' key")
                return None, default_meta

            grid = data["grid"].astype(bool)

            # Extract metadata
            meta: dict = dict(default_meta)  # copy defaults

            if "source_usd" in data:
                meta["source_usd"] = str(data["source_usd"])

            if "meters_per_unit" in data:
                meta["meters_per_unit"] = float(data["meters_per_unit"])

            # centering_translation: the raw-axis offset that was subtracted
            # from vertices during voxelization and baked into the USD.
            # This is the scene's original centroid/floor in metres.
            if "centering_translation" in data:
                meta["centering_translation"] = np.array(data["centering_translation"], dtype=np.float64)

            if "scene_extent" in data:
                meta["scene_extent"] = np.array(data["scene_extent"], dtype=np.float64)
            elif "bounds" in data:
                # Fallback: derive extent from bounds for older npz files
                bounds = np.array(data["bounds"], dtype=np.float64)  # (3, 2)
                meta["scene_extent"] = bounds[:, 1] - bounds[:, 0]
            else:
                # Last resort: derive from grid shape
                meta["scene_extent"] = np.array([s * occ_cfg.voxel_size for s in grid.shape], dtype=np.float64)

            # Warn if voxel sizes differ
            file_voxel_size = float(data["voxel_size"]) if "voxel_size" in data else occ_cfg.voxel_size
            if abs(file_voxel_size - occ_cfg.voxel_size) > 1e-6:
                print(
                    f"[SceneManager] Warning: {file_path} voxel_size={file_voxel_size:.4f} "
                    f"differs from config {occ_cfg.voxel_size:.4f}. Using file as-is (no resampling)."
                )

            return grid, meta
        else:
            print(
                f"[SceneManager] Skipping {file_path}: unknown coordinate_system "
                f"'{coord_sys}' (expected 'isaac_z_up' or raw .npy)"
            )
            return None, default_meta

    def _compute_heightmaps_from_isaac_voxels(self, voxels_isaac: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D heightmaps from voxels in Isaac (X, Y, Z_up) convention.

        Returns two heightmaps:
        - **heightmap**: passable surface height (if ``use_passable_heightmap``)
          or max height.  Used for observations and navigation.
        - **max_heightmap**: highest occupied voxel.  Used for terrain mesh.

        Passable heightmap algorithm per column:
          1. Find floor (lowest occupied) and ceiling (next occupied above floor).
          2. If gap >= ``passable_height`` → use floor height (walkable).
          3. Otherwise → use max height (wall / low obstacle).

        Args:
            voxels_isaac: 3D boolean tensor (X, Y, Z_up).

        Returns:
            Tuple of (heightmap, max_heightmap), each (X, Y) float tensors with scaled heights.
        """
        occ_cfg = self.cfg.occupancy
        Z = voxels_isaac.shape[2]

        z_exp = torch.arange(Z, device=voxels_isaac.device).view(1, 1, -1).expand_as(voxels_isaac)
        any_occupied = torch.any(voxels_isaac, dim=2)  # (X, Y)

        # Max height (always needed)
        highest_idx = torch.where(voxels_isaac, z_exp, -1).amax(dim=2)
        max_height = torch.where(any_occupied, (highest_idx + 1).float() * occ_cfg.voxel_size, 0.0)
        max_hm = max_height * occ_cfg.height_scale

        if not occ_cfg.use_passable_heightmap:
            return max_hm, max_hm

        # Floor (lowest occupied) and ceiling (first occupied above floor)
        floor_idx = torch.where(voxels_isaac, z_exp, Z).amin(dim=2)
        ceiling_idx = torch.where(voxels_isaac & (z_exp > floor_idx.unsqueeze(-1)), z_exp, Z).amin(dim=2)

        # Passable if vertical clearance >= threshold
        passable = (ceiling_idx - floor_idx - 1) >= int(occ_cfg.passable_height / occ_cfg.voxel_size)
        floor_height = (floor_idx + 1).float() * occ_cfg.voxel_size

        hm = torch.where(any_occupied, torch.where(passable, floor_height, max_height), 0.0)
        hm = hm * occ_cfg.height_scale

        return hm, max_hm

    def _compute_global_heightmap(self, voxels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D global heightmap from 3D voxels.

        Args:
            voxels: 3D boolean tensor (X, Y_up, Z) from raw data.

        Returns:
            Tuple of:
            - 2D float tensor (X, Y_isaac) with scaled heights.
            - 3D boolean tensor (X, Y, Z) in Isaac frame.
        """
        occ_cfg = self.cfg.occupancy

        # Coordinate transformation: Y-up -> Z-up (Isaac)
        # Isaac X = Raw Z (dim 2)
        # Isaac Y = Raw X (dim 0)
        # Isaac Z = Raw Y (dim 1)
        # Transpose to (X, Z, Y_up) -> (scene_x_voxels, scene_y_voxels, scene_z_voxels)
        voxels_isaac = voxels.permute(2, 0, 1)

        # Find highest occupied voxel index along vertical axis (dim 2)
        any_occupied = torch.any(voxels_isaac, dim=2)

        # Find highest occupied index (last True along axis 2)
        indices = torch.arange(voxels_isaac.shape[2], device=voxels_isaac.device)
        indices = indices.view(1, 1, -1).expand(voxels_isaac.shape)
        mask = voxels_isaac
        # Set to -1 where not occupied, so max gives last True index or -1 if none
        indices_masked = torch.where(mask, indices, torch.full_like(indices, -1))
        highest_indices = indices_masked.amax(dim=2)

        # Initialize height map with floor level (0.0)
        height_map = torch.zeros_like(any_occupied, dtype=torch.float32)

        # Calculate physical height: (index + 1) * voxel_size
        raw_heights = (highest_indices + 1).float() * occ_cfg.voxel_size

        # Apply to occupied columns
        height_map = torch.where(any_occupied, raw_heights, height_map)

        # Apply scaling
        scaled_height_map = height_map * occ_cfg.height_scale

        # Note: If the heightmap appears mirrored or rotated in visualization,
        # uncomment the following line to rotate it 180 degrees around the Z-axis (flip both X and Y axes).
        # This may be needed depending on the coordinate conventions of your downstream consumers.
        # scaled_height_map = torch.flip(scaled_height_map, dims=(0, 1))

        return scaled_height_map, voxels_isaac

    def _compute_scene_metadata(self) -> None:
        """Compute metadata for scene sampling (clearance maps).

        Computes distance transform for each scene to enable clearance-based sampling.
        """
        occ_cfg = self.cfg.occupancy
        num_scenes = self.global_heightmaps.shape[0]

        # Safe height threshold for "floor"
        safe_height = 0.05

        print("[SceneManager] Computing scene metadata (clearance maps)...")

        self.scene_clearance = []
        self._valid_floor_indices_cache.clear()

        clearance_dtype = torch.float16 if occ_cfg.store_clearance_as_fp16 else torch.float32

        for i in range(num_scenes):
            # Get heightmap (X, Y)
            hm = self.global_heightmaps[i].cpu().numpy()

            # Traversability Map (Floor) - areas below safe height
            is_floor = (hm < safe_height).astype(np.uint8)

            # Compute distance transform (clearance to nearest obstacle)
            dist_px = cv2.distanceTransform(is_floor, cv2.DIST_L2, 5)
            dist_m = dist_px * self._occ_scaled_voxel_size

            self.scene_clearance.append(torch.from_numpy(dist_m).to(device=self.device, dtype=clearance_dtype))

        # Stack into tensor (num_scenes, X, Y)
        self.scene_clearance = torch.stack(self.scene_clearance)

        print(f"[SceneManager] Scene metadata computed for {num_scenes} scenes.")

    def _setup_visualization_grid(self) -> None:
        """Pre-compute visualization grid indices."""
        occ_cfg = self.cfg.occupancy
        vis_res = occ_cfg.vis_resolution

        # Compute scene extent in world coordinates
        scene_x_extent = self._occ_scene_x_size * self._occ_scaled_voxel_size
        scene_y_extent = self._occ_scene_y_size * self._occ_scaled_voxel_size

        vis_num_x = int(scene_x_extent / vis_res)
        vis_num_y = int(scene_y_extent / vis_res)

        # Generate grid points relative to scene origin
        vis_x = torch.linspace(self._occ_scene_x_min, -self._occ_scene_x_min, vis_num_x, device=self.device)
        vis_y = torch.linspace(self._occ_scene_y_min, -self._occ_scene_y_min, vis_num_y, device=self.device)

        vis_grid_x, vis_grid_y = torch.meshgrid(vis_x, vis_y, indexing="ij")
        self._vis_points_x = vis_grid_x.flatten()
        self._vis_points_y = vis_grid_y.flatten()

        # Map to global heightmap indices
        self._vis_indices_i = ((self._vis_points_x - self._occ_scene_x_min) / self._occ_scaled_voxel_size).long()
        self._vis_indices_j = ((self._vis_points_y - self._occ_scene_y_min) / self._occ_scaled_voxel_size).long()

        # Clamp to valid range
        self._vis_indices_i = torch.clamp(self._vis_indices_i, 0, self._occ_scene_x_size - 1)
        self._vis_indices_j = torch.clamp(self._vis_indices_j, 0, self._occ_scene_y_size - 1)

    # ========== USD Scene Loading Methods ==========

    def _resolve_scene_usd_paths(self) -> List[str]:
        """Resolve the list of USD file paths for scene loading.

        Priority:
          1. Explicit ``scene_usd_files`` from config (if non-empty).
          2. ``source_usd`` metadata extracted from ``.npz`` files during loading.

        Returns:
            List of absolute USD file paths (one per scene).

        Raises:
            ValueError: If no USD paths can be resolved.
        """
        occ_cfg = self.cfg.occupancy

        # Priority 1: explicit config
        if occ_cfg.scene_usd_files:
            paths = []
            for p in occ_cfg.scene_usd_files:
                abs_p = os.path.abspath(p)
                if not os.path.isfile(abs_p):
                    print(f"[SceneManager] Warning: scene_usd_files entry not found: {abs_p}")
                else:
                    paths.append(abs_p)
            if paths:
                return paths
            raise ValueError("scene_usd_files specified but none of the paths exist.")

        # Priority 2: from npz metadata
        paths = []
        for idx, usd_path in enumerate(self._scene_usd_paths):
            if usd_path is None:
                raise ValueError(
                    f"enable_scene_usd=True but scene {idx} has no source_usd metadata. "
                    f"Use GRScenes .npz files or provide explicit scene_usd_files."
                )
            abs_p = os.path.abspath(usd_path)
            if not os.path.isfile(abs_p):
                raise ValueError(f"source_usd for scene {idx} not found: {abs_p}")
            paths.append(abs_p)

        if not paths:
            raise ValueError(
                "enable_scene_usd=True but no USD paths available. "
                "Provide scene_usd_files or use .npz files with source_usd metadata."
            )
        return paths

    def setup_scene_usd(self, env_spacing: Optional[float] = None) -> None:
        """Spawn preprocessed USD scene files as static collidable geometry.

        Each scene is placed at a unique world position under ``/World/scenes``
        using IsaacLab's ``sim_utils.UsdFileCfg`` spawner.

        This method:
          1. Resolves USD file paths (config or npz metadata).
          2. Uses ``_scene_origins`` if already set (from terrain mesh), otherwise
             computes a new grid layout.
          3. Spawns each USD via ``UsdFileCfg.func()`` with collision enabled.
          4. Deactivates ``/Root/physicsScene`` inside the referenced USD
             (to avoid conflicts with IsaacLab's physics scene).

        Args:
            env_spacing: Override environment spacing.  If None, uses ``scene.cfg.env_spacing``.
        """
        occ_cfg = self.cfg.occupancy
        if occ_cfg is None or not occ_cfg.enable_scene_usd:
            return

        usd_paths = self._resolve_scene_usd_paths()
        num_scenes = len(usd_paths)

        if env_spacing is None:
            env_spacing = self.env.scene.cfg.env_spacing

        # Reuse scene origins from terrain mesh if already computed,
        # otherwise compute a new grid layout using per-scene extents from npz metadata.
        if self._scene_origins is not None and len(self._scene_origins) == num_scenes:
            scene_origins_np = self._scene_origins.cpu().numpy()
        else:
            # Use the maximum per-scene extent for uniform grid spacing.
            # Fall back to voxel grid dimensions if no extents are available.
            if self._scene_extents:
                max_x_extent = max(ext[0] for ext in self._scene_extents)
                max_y_extent = max(ext[1] for ext in self._scene_extents)
            else:
                max_x_extent = self._occ_scene_x_size * occ_cfg.voxel_size
                max_y_extent = self._occ_scene_y_size * occ_cfg.voxel_size
            scene_spacing_x = max_x_extent * 1.1
            scene_spacing_y = max_y_extent * 1.1
            scene_cols = int(np.ceil(np.sqrt(num_scenes)))

            origins = []
            for scene_idx in range(num_scenes):
                # Grid layout position.  The USD already has centering baked in
                # (geometry centered at local origin), so no additional offset
                # from centering_translation is needed.
                grid_x = (scene_idx % scene_cols) * scene_spacing_x
                grid_y = (scene_idx // scene_cols) * scene_spacing_y
                origins.append([grid_x, grid_y, 0.0])
            scene_origins_np = np.array(origins)
            self._scene_origins = torch.from_numpy(scene_origins_np).float().to(self.device)

            # Assign environments to scenes (round-robin)
            self.env_scene_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            for env_idx in range(self.num_envs):
                self.env_scene_indices[env_idx] = env_idx % num_scenes

            self._terrain_is_static = True

        # Ensure root Xform exists
        root_prim_path = occ_cfg.scene_usd_prim_path
        sim_utils.create_prim(root_prim_path, prim_type="Xform")

        for scene_idx, usd_file in enumerate(usd_paths):
            world_x, world_y, world_z = scene_origins_np[scene_idx]
            scene_prim_path = f"{root_prim_path}/scene_{scene_idx}"

            # Determine scale: the preprocessed USD keeps its original
            # metersPerUnit (e.g. 0.01 for cm).  Isaac Sim's main stage uses
            # metres (metersPerUnit=1.0).  We must apply an explicit scale so
            # that the geometry ends up at the correct physical size.
            mpu = self._scene_meters_per_unit[scene_idx] if scene_idx < len(self._scene_meters_per_unit) else 1.0
            scale = (mpu, mpu, mpu) if abs(mpu - 1.0) > 1e-9 else None

            # Centering offset: the USD geometry is NOT centered — it's at its
            # original position.  centering_translation records what was
            # subtracted from the metre-scaled vertices during voxelization.
            # After the USD is scaled by mpu, the geometry centroid is at
            # centering_translation (in metres, raw-axis order = Isaac order
            # for Z-up stages).  We subtract it so the USD aligns with the
            # centred voxel grid.
            ct = np.zeros(3, dtype=np.float64)
            if scene_idx < len(self._scene_centering_translations):
                ct = self._scene_centering_translations[scene_idx]
            tx = world_x - ct[0]
            ty = world_y - ct[1]
            tz = world_z - ct[2]

            # Spawn USD via UsdFileCfg.  We intentionally do NOT pass
            # collision_props here — the preprocessed USD has PhysxMeshMergeCollisionAPI
            # with relationship targets that use absolute prim paths from the
            # *original* stage.  When the USD is referenced under a new parent
            # (e.g. /World/scenes/scene_0), those relationship targets become
            # dangling pointers and PhysX produces empty collision shapes.
            #
            # Instead we apply CollisionAPI directly on every leaf Mesh prim
            # after spawning (see _apply_collision_to_scene_prims below).
            usd_cfg = sim_utils.UsdFileCfg(
                usd_path=usd_file,
                scale=scale,
            )
            usd_cfg.func(
                scene_prim_path,
                usd_cfg,
                translation=(tx, ty, tz),
            )

            # Post-spawn: apply collision on leaf meshes & clean up embedded physics scene
            try:
                import omni.usd

                stage = omni.usd.get_context().get_stage()
                if stage is not None:
                    # 1) Remove broken mesh-merge collision and re-apply CollisionAPI
                    #    directly on each leaf Mesh prim so PhysX can see them.
                    collision_count = self._apply_collision_to_scene_prims(stage, scene_prim_path)

                    # 2) Deactivate /Root/physicsScene inside the referenced USD
                    #    (avoid conflicting with IsaacLab's own physics scene)
                    physics_scene_path = f"{scene_prim_path}/Root/physicsScene"
                    physics_prim = stage.GetPrimAtPath(physics_scene_path)
                    if physics_prim.IsValid():
                        physics_prim.SetActive(False)
            except ImportError:
                collision_count = 0

            ct_str = f", centering=[{ct[0]:.2f}, {ct[1]:.2f}, {ct[2]:.2f}]" if np.any(np.abs(ct) > 1e-6) else ""
            scale_str = f", scale={mpu}" if scale is not None else ""
            print(
                f"[SceneManager] Spawned USD scene {scene_idx}: {os.path.basename(usd_file)} "
                f"at ({tx:.1f}, {ty:.1f}, {tz:.1f}){scale_str}{ct_str}, "
                f"collision on {collision_count} meshes"
            )

        print(f"[SceneManager] USD scene setup complete: {num_scenes} scenes for {self.num_envs} envs")

    @staticmethod
    def _apply_collision_to_scene_prims(stage, scene_prim_path: str) -> int:
        """Fix mesh-merge collision relationship targets for a referenced USD scene.

        The preprocessed USD uses ``PhysxMeshMergeCollisionAPI`` on Xform prims
        (e.g. each object's ``Instance``) with ``CollisionAPI`` +
        ``MeshCollisionAPI`` already applied.  The mesh-merge collection stores
        relationship targets as absolute paths from the *original* stage
        (e.g. ``/Root/Meshes/Base/wall/.../mesh_0``).

        When the USD is referenced under a new parent (e.g.
        ``/World/scenes/scene_0``), those targets become dangling pointers and
        PhysX produces empty collision shapes.

        This method remaps every mesh-merge ``includes`` target by prepending
        ``scene_prim_path``, so ``/Root/Meshes/...`` becomes
        ``/World/scenes/scene_0/Root/Meshes/...``.  All baked collision APIs
        are preserved as-is.

        Returns:
            Number of prims whose mesh-merge targets were remapped.
        """
        from pxr import PhysxSchema, Sdf, Usd

        root = stage.GetPrimAtPath(scene_prim_path)
        if not root or not root.IsValid():
            return 0

        count = 0
        for prim in Usd.PrimRange(root):
            if not prim.IsActive():
                continue

            if not prim.HasAPI(PhysxSchema.PhysxMeshMergeCollisionAPI):
                continue

            merge_api = PhysxSchema.PhysxMeshMergeCollisionAPI(prim)
            coll_api = merge_api.GetCollisionMeshesCollectionAPI()
            includes_rel = coll_api.GetIncludesRel()
            old_targets = includes_rel.GetTargets()

            if not old_targets:
                continue

            # Remap: if a target doesn't start with scene_prim_path, prepend it
            new_targets = []
            remapped = False
            for target in old_targets:
                target_str = str(target)
                if not target_str.startswith(scene_prim_path):
                    # Original absolute path — prepend the scene mount point
                    new_target = Sdf.Path(scene_prim_path + target_str)
                    new_targets.append(new_target)
                    remapped = True
                else:
                    new_targets.append(target)

            if remapped:
                includes_rel.SetTargets(new_targets)
                count += 1

        return count

    # ========== Terrain Mesh Generation Methods ==========

    def _generate_terrain_meshes(self) -> None:
        """Generate trimesh objects from scene data for all scenes."""
        occ_cfg = self.cfg.occupancy
        mode = occ_cfg.terrain_mesh_mode if occ_cfg else "heightmap"

        if mode == "marching_cubes":
            if self.global_voxels is None or self.num_scenes == 0:
                print("[SceneManager] No voxel data available for marching cubes terrain generation.")
                return
            print(f"[SceneManager] Generating terrain meshes (marching_cubes) for {self.num_scenes} scenes...")
            self.scene_terrain_meshes = []
            for i in range(self.num_scenes):
                voxels = self.global_voxels[i].cpu().numpy()
                mesh = self._voxels_to_trimesh(voxels, scene_idx=i)
                self.scene_terrain_meshes.append(mesh)
        else:  # heightmap mode (default)
            # Use max heightmaps for terrain mesh so physical geometry includes
            # overhangs (door beams, shelves).  The passable heightmaps are used
            # only for observations and navigation queries.
            source_heightmaps = (
                self.global_max_heightmaps if self.global_max_heightmaps is not None else self.global_heightmaps
            )
            if source_heightmaps is None or self.num_scenes == 0:
                print("[SceneManager] No heightmaps available for terrain mesh generation.")
                return
            print(f"[SceneManager] Generating terrain meshes (heightmap) for {self.num_scenes} scenes...")
            self.scene_terrain_meshes = []
            for i in range(self.num_scenes):
                heightmap = source_heightmaps[i].cpu().numpy()
                mesh = self._heightmap_to_trimesh(heightmap, scene_idx=i)
                self.scene_terrain_meshes.append(mesh)

        print(f"[SceneManager] Generated {len(self.scene_terrain_meshes)} terrain meshes.")

    def _heightmap_to_trimesh(self, heightmap: np.ndarray, scene_idx: int = 0) -> trimesh.Trimesh:
        """Convert a 2D heightmap to a trimesh object.

        Args:
            heightmap: 2D numpy array of shape (scene_x_voxels, scene_y_voxels) with height values.
            scene_idx: Index of the scene (used for per-scene bounds).

        Returns:
            trimesh.Trimesh object representing the terrain.
        """
        nx, ny = heightmap.shape

        # All scenes are centred — use uniform origin
        x_min = self._occ_scene_x_min
        y_min = self._occ_scene_y_min

        # Create vertex grid
        x = np.linspace(
            x_min,
            x_min + (nx - 1) * self._occ_scaled_voxel_size,
            nx,
        )
        y = np.linspace(
            y_min,
            y_min + (ny - 1) * self._occ_scaled_voxel_size,
            ny,
        )
        xx, yy = np.meshgrid(x, y, indexing="ij")

        # Flatten and stack vertices (N*M, 3)
        vertices = np.stack([xx.flatten(), yy.flatten(), heightmap.flatten()], axis=-1)

        # Vectorized face generation (two triangles per grid cell)
        # For each cell (i, j), we need vertices at:
        # v0 = i * ny + j
        # v1 = i * ny + (j + 1)
        # v2 = (i + 1) * ny + j
        # v3 = (i + 1) * ny + (j + 1)
        i_idx, j_idx = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        i_idx = i_idx.flatten()
        j_idx = j_idx.flatten()

        v0 = i_idx * ny + j_idx
        v1 = i_idx * ny + (j_idx + 1)
        v2 = (i_idx + 1) * ny + j_idx
        v3 = (i_idx + 1) * ny + (j_idx + 1)

        # Two triangles per cell (counter-clockwise winding for upward normal)
        faces1 = np.stack([v0, v2, v1], axis=-1)
        faces2 = np.stack([v1, v2, v3], axis=-1)
        faces = np.concatenate([faces1, faces2], axis=0)

        # Create mesh
        # process=False prevents trimesh from re-ordering or merging vertices in unexpected ways
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        return mesh

    def _voxels_to_trimesh(self, voxels: np.ndarray, scene_idx: int = 0) -> trimesh.Trimesh:
        """Convert 3D voxel occupancy to trimesh using marching cubes.

        Args:
            voxels: 3D boolean array (scene_x_voxels, scene_y_voxels, scene_z_voxels) of occupancy.
            scene_idx: Index of the scene (used for per-scene bounds).

        Returns:
            trimesh.Trimesh object representing the terrain with smooth surfaces.
        """
        occ_cfg = self.cfg.occupancy
        voxel_size = occ_cfg.voxel_size
        height_scale = occ_cfg.height_scale

        # All scenes are centred — use uniform origin
        x_min = self._occ_scene_x_min
        y_min = self._occ_scene_y_min

        # Create voxel grid with unit transform first (marching cubes in voxel space)
        voxel_grid = trimesh.voxel.VoxelGrid(trimesh.voxel.encoding.DenseEncoding(voxels.astype(bool)))

        # Use marching cubes for smooth surface extraction (in voxel index space)
        mesh = voxel_grid.marching_cubes

        if mesh is None or len(mesh.vertices) == 0:
            # Fallback: create empty mesh if marching cubes fails
            print("[SceneManager] Warning: Marching cubes produced empty mesh, creating placeholder.")
            return trimesh.Trimesh()

        # Manually transform vertices from voxel indices to world coordinates
        # Voxel indices are (i, j, k) -> world (x, y, z)
        # x = scene_x_min + i * voxel_size
        # y = scene_y_min + j * voxel_size
        # z = k * voxel_size * height_scale
        vertices = mesh.vertices.copy()
        vertices[:, 0] = x_min + vertices[:, 0] * voxel_size
        vertices[:, 1] = y_min + vertices[:, 1] * voxel_size
        vertices[:, 2] = vertices[:, 2] * voxel_size * height_scale

        mesh = trimesh.Trimesh(vertices=vertices, faces=mesh.faces)
        return mesh

    def _create_terrain_mesh(self, env_spacing: float) -> Optional[TerrainImporter]:
        """Create terrain geometry from scene heightmap/voxel meshes.

        Internal helper called by :meth:`setup_scene`. Arranges one mesh per
        scene in a world grid, imports spatially contiguous exact-mesh chunks,
        and sets ``_scene_origins`` / ``env_scene_indices``.

        Args:
            env_spacing: Environment spacing.

        Returns:
            TerrainImporter instance, or None on failure.
        """
        occ_cfg = self.cfg.occupancy

        num_scenes = len(self.scene_terrain_meshes)

        # Calculate actual scene size in world units
        scene_x_size = self._occ_scene_x_size * occ_cfg.voxel_size
        scene_y_size = self._occ_scene_y_size * occ_cfg.voxel_size

        # Add margin between scenes (10% of scene size)
        scene_spacing_x = scene_x_size * 1.1
        scene_spacing_y = scene_y_size * 1.1

        # Optimized layout: ONE mesh per scene, multiple envs share the same scene mesh
        # Each scene is placed at a different location, and envs are assigned to scenes
        # Robots from different envs don't collide due to IsaacSim's collision filtering

        # Layout: scenes arranged in a row (or grid if many scenes)
        scene_cols = int(np.ceil(np.sqrt(num_scenes)))
        scene_rows = int(np.ceil(num_scenes / scene_cols))

        print(f"[SceneManager] Setting up shared terrain: {num_scenes} scenes in {scene_rows}x{scene_cols} grid")
        print(f"  - Scene size: {scene_x_size:.1f}m x {scene_y_size:.1f}m")
        print(f"  - Scene spacing: {scene_spacing_x:.1f}m x {scene_spacing_y:.1f}m")

        max_chunk_faces = occ_cfg.terrain_collision_mesh_max_faces
        if max_chunk_faces is not None and max_chunk_faces <= 0:
            raise ValueError(
                f"terrain_collision_mesh_max_faces must be a positive integer or None, got {max_chunk_faces}."
            )
        if max_chunk_faces is not None:
            oversized_scenes = [
                (scene_idx, len(mesh.faces))
                for scene_idx, mesh in enumerate(self.scene_terrain_meshes)
                if len(mesh.faces) > max_chunk_faces
            ]
            if oversized_scenes:
                scene_idx, face_count = oversized_scenes[0]
                raise ValueError(
                    f"Scene {scene_idx} has {face_count:,} faces, exceeding the exact collision-mesh limit "
                    f"of {max_chunk_faces:,}. Face-level spatial partitioning is required for this scene."
                )

        # A small number of exact meshes avoids both the single-mesh cooking
        # limit and the per-collider overhead of importing every scene
        # independently. Row-major scene order keeps each chunk spatially
        # coherent, reducing overlap between chunk AABBs.
        terrain_cfg = TerrainImporterCfg(
            prim_path=occ_cfg.terrain_prim_path,
            terrain_type="plane",
            num_envs=self.num_envs,
            env_spacing=env_spacing,
            collision_group=occ_cfg.terrain_collision_group,
            physics_material=occ_cfg.terrain_physics_material,
            visual_material=occ_cfg.terrain_visual_material,
        )
        self.terrain_importer = TerrainImporter(terrain_cfg)

        scene_origins = []  # Origin for each scene
        total_verts = 0
        total_faces = 0

        chunk_meshes: list[trimesh.Trimesh] = []
        chunk_scene_indices: list[int] = []
        chunk_face_count = 0
        chunk_stats: list[tuple[int, int, int, int]] = []
        scene_collision_mesh_indices = np.empty(num_scenes, dtype=np.int64)

        def import_collision_chunk() -> None:
            """Concatenate and import the pending exact scene meshes."""
            nonlocal chunk_meshes, chunk_scene_indices, chunk_face_count
            if not chunk_meshes:
                return

            collision_mesh = chunk_meshes[0] if len(chunk_meshes) == 1 else trimesh.util.concatenate(chunk_meshes)
            chunk_idx = len(chunk_stats)
            chunk_vertex_count = len(collision_mesh.vertices)
            imported_face_count = len(collision_mesh.faces)
            self.terrain_importer.import_mesh(f"scene_terrain_{chunk_idx:04d}", collision_mesh)
            scene_collision_mesh_indices[chunk_scene_indices] = chunk_idx
            chunk_stats.append(
                (
                    chunk_scene_indices[0],
                    chunk_scene_indices[-1],
                    chunk_vertex_count,
                    imported_face_count,
                )
            )
            print(
                f"  - Imported exact collision chunk {chunk_idx}: scenes "
                f"{chunk_scene_indices[0]}-{chunk_scene_indices[-1]}, "
                f"{chunk_vertex_count:,} vertices, {imported_face_count:,} faces"
            )
            chunk_meshes = []
            chunk_scene_indices = []
            chunk_face_count = 0

        for scene_idx in range(num_scenes):
            base_mesh = self.scene_terrain_meshes[scene_idx]
            scene_row = scene_idx // scene_cols
            scene_col = scene_idx % scene_cols

            # Calculate world position for this scene using scene-based spacing
            world_x = scene_col * scene_spacing_x
            world_y = scene_row * scene_spacing_y
            world_z = 0.0

            # Create translated copy of mesh
            mesh_copy = base_mesh.copy()
            mesh_copy.apply_translation([world_x, world_y, world_z])
            mesh_vertex_count = len(mesh_copy.vertices)
            mesh_face_count = len(mesh_copy.faces)
            total_verts += mesh_vertex_count
            total_faces += mesh_face_count

            if max_chunk_faces is not None and chunk_meshes and chunk_face_count + mesh_face_count > max_chunk_faces:
                import_collision_chunk()
            chunk_meshes.append(mesh_copy)
            chunk_scene_indices.append(scene_idx)
            chunk_face_count += mesh_face_count

            scene_origins.append([world_x, world_y, world_z])

        import_collision_chunk()
        scene_origins = np.array(scene_origins)  # (num_scenes, 3)
        self.scene_collision_mesh_indices = torch.from_numpy(scene_collision_mesh_indices).to(device=self.device)

        # Persist scene origins for dynamic scene reassignment at runtime
        self._scene_origins = torch.from_numpy(scene_origins).float().to(self.device)  # (num_scenes, 3)

        # Assign environments to scenes (round-robin)
        new_scene_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        for env_idx in range(self.num_envs):
            scene_idx = env_idx % num_scenes
            new_scene_indices[env_idx] = scene_idx
        self.env_scene_indices = new_scene_indices
        self.env_collision_mesh_indices = self.scene_collision_mesh_indices[self.env_scene_indices].contiguous()

        # Configure environment origins - each env gets its scene's origin
        # Multiple envs share the same origin (same scene location)
        env_origins = np.zeros((self.num_envs, 3))
        for env_idx in range(self.num_envs):
            scene_idx = self.env_scene_indices[env_idx].item()
            env_origins[env_idx] = scene_origins[scene_idx]

        # Configure environment origins - envs sharing same scene have same origin
        # Manually set environment origins on TerrainImporter since we are using custom mesh layout
        # and bypassing the internal grid/curriculum generation which configure_env_origins() expects
        self.terrain_importer.env_origins = torch.from_numpy(env_origins).float().to(self.device)

        # Mark that terrain is static (scene switching disabled)
        self._terrain_is_static = True

        print("[SceneManager] Terrain setup complete.")
        print(f"  - Exact collision mesh chunks: {len(chunk_stats)} ({total_verts:,} vertices, {total_faces:,} faces)")
        if max_chunk_faces is not None:
            print(f"  - Configured maximum: {max_chunk_faces:,} faces per collision mesh")
        print(f"  - {num_scenes} scene meshes shared by {self.num_envs} envs")
        print("  - Scene reassignment supported at runtime via assign_scenes_to_envs()")

        # Free source scene meshes after their exact chunks are in IsaacSim.
        mesh_count = len(self.scene_terrain_meshes)
        mesh_mem_mb = (total_verts * 12 + total_faces * 12) / (1024 * 1024)
        self.scene_terrain_meshes = []
        print(f"  - Freed {mesh_count} scene meshes (~{mesh_mem_mb:.1f} MB)")

        return self.terrain_importer

    def _apply_scene_origins_to_terrain(self, terrain_importer: TerrainImporter) -> None:
        """Override ``env_origins`` on a TerrainImporter to match scene grid positions.

        Internal helper called by :meth:`setup_scene`.  Maps each environment
        to its assigned scene's world location.

        Args:
            terrain_importer: The TerrainImporter whose ``env_origins`` will be overridden.
        """
        if self._scene_origins is None:
            print("[SceneManager] Warning: _apply_scene_origins_to_terrain called but no scene origins available.")
            return

        self.terrain_importer = terrain_importer

        env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        for env_idx in range(self.num_envs):
            scene_idx = self.env_scene_indices[env_idx].item()
            env_origins[env_idx] = self._scene_origins[scene_idx]

        self.terrain_importer.env_origins = env_origins
        print(
            f"[SceneManager] Overrode env_origins for {self.num_envs} envs from "
            f"{len(self._scene_origins)} scene origins."
        )

    @property
    def terrain(self) -> Optional[TerrainImporter]:
        """Get the terrain importer if available."""
        return self.terrain_importer

    @property
    def env_origins(self) -> torch.Tensor:
        """Get environment origins from terrain."""
        return self.env.terrain.env_origins

    def assign_scenes_to_envs(
        self, env_ids: Optional[torch.Tensor] = None, scene_indices: Optional[torch.Tensor] = None
    ) -> None:
        """Assign scene indices to environments.

        When terrain mesh is enabled, all scenes exist in a small set of exact
        collision-mesh chunks at different world positions. This method updates the
        scene index, the ray-caster collision-mesh selector, and the environment
        origin. The robot must be reset after calling this for the position change
        to take effect.

        Args:
            env_ids: Environment indices to assign. If None, assigns to all envs.
            scene_indices: Scene indices to assign. If None, assigns randomly.
        """
        if self.num_scenes == 0:
            return

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        if scene_indices is None:
            scene_indices = torch.randint(0, self.num_scenes, (len(env_ids),), device=self.device)

        self.env_scene_indices[env_ids] = scene_indices
        if self.env_collision_mesh_indices is not None:
            if self.scene_collision_mesh_indices is None:
                raise RuntimeError("Environment collision-mesh indices exist without a scene mapping.")
            self.env_collision_mesh_indices[env_ids] = self.scene_collision_mesh_indices[scene_indices]

        # When terrain mesh is enabled, all scene meshes are already present in the
        # exact mesh chunks at different world positions. Re-point env_origins so that
        # the robot (and all world↔local conversions) lands on the correct scene.
        if self._terrain_is_static and self._scene_origins is not None:
            self.terrain_importer.env_origins[env_ids] = self._scene_origins[scene_indices]

    def get_height_at_positions(
        self, positions_w: torch.Tensor, env_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Query heightmap values at world positions.

        Args:
            positions_w: World positions of shape (N, 3) or (N, P, 3).
            env_ids: Environment indices corresponding to positions. If None, uses all envs.

        Returns:
            Heights tensor of shape (N,) or (N, P).
        """
        if self.global_heightmaps is None or self.num_scenes == 0:
            # Return zeros if no occupancy data
            if positions_w.dim() == 3:
                return torch.zeros(positions_w.shape[0], positions_w.shape[1], device=self.device)
            return torch.zeros(positions_w.shape[0], device=self.device)

        if env_ids is None:
            env_ids = torch.arange(positions_w.shape[0], device=self.device)

        # Get grid indices
        grid_i, grid_j = self._world_to_grid_indices(positions_w, env_ids)

        # Get scene indices for each environment
        if positions_w.dim() == 3:
            scene_idx = self.env_scene_indices[env_ids].unsqueeze(1).expand(-1, positions_w.shape[1])
        else:
            scene_idx = self.env_scene_indices[env_ids]

        # Sample heights from global heightmaps
        heights = self.global_heightmaps[scene_idx, grid_i, grid_j]

        return heights

    def _world_to_grid_indices(self, pos_w: torch.Tensor, env_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert world positions to grid indices.

        Args:
            pos_w: World positions (N, 3) or (N, P, 3).
            env_ids: Environment indices (N,).

        Returns:
            Tuple of (x_indices, y_indices).
        """
        # Get positions relative to environment origin
        env_origins = self.env.terrain.env_origins[env_ids]

        if pos_w.dim() == 3:
            env_origins = env_origins.unsqueeze(1)

        rel_pos = pos_w - env_origins

        x = rel_pos[..., 0]
        y = rel_pos[..., 1]

        # Per-scene x_min / y_min
        scene_idx = self.env_scene_indices[env_ids]
        x_min = self._scene_x_min[scene_idx]
        y_min = self._scene_y_min[scene_idx]
        if pos_w.dim() == 3:
            x_min = x_min.unsqueeze(1)
            y_min = y_min.unsqueeze(1)

        # Convert to indices
        i = ((x - x_min) / self._occ_scaled_voxel_size).long()
        j = ((y - y_min) / self._occ_scaled_voxel_size).long()

        # Clamp to valid range
        i = torch.clamp(i, 0, self._occ_scene_x_size - 1)
        j = torch.clamp(j, 0, self._occ_scene_y_size - 1)

        return i, j

    def _world_to_voxel_indices(
        self, pos_w: torch.Tensor, env_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert world positions to voxel indices.

        Args:
            pos_w: World positions (N, 3) or (N, P, 3).
            env_ids: Environment indices (N,).

        Returns:
            Tuple of (x_indices, y_indices, z_indices).
        """
        # Get positions relative to environment origin
        env_origins = self.env.terrain.env_origins[env_ids]

        if pos_w.dim() == 3:
            env_origins = env_origins.unsqueeze(1)

        rel_pos = pos_w - env_origins

        x = rel_pos[..., 0]
        y = rel_pos[..., 1]
        z = rel_pos[..., 2]

        # Per-scene x_min / y_min
        scene_idx = self.env_scene_indices[env_ids]
        x_min = self._scene_x_min[scene_idx]
        y_min = self._scene_y_min[scene_idx]
        if pos_w.dim() == 3:
            x_min = x_min.unsqueeze(1)
            y_min = y_min.unsqueeze(1)

        # Convert to indices
        i = ((x - x_min) / self._occ_scaled_voxel_size).long()
        j = ((y - y_min) / self._occ_scaled_voxel_size).long()
        k = (z / self._occ_scaled_voxel_size).long()

        # Clamp to valid range
        i = torch.clamp(i, 0, self._occ_scene_x_size - 1)
        j = torch.clamp(j, 0, self._occ_scene_y_size - 1)
        k = torch.clamp(k, 0, self._occ_scene_z_size - 1)

        return i, j, k

    def sample_local_heightmap(
        self,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        grid_size: Tuple[float, float] = (1.6, 1.6),
        grid_res: float = 0.1,
        offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        env_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample local heightmap around robot positions.

        Args:
            root_pos_w: Robot root positions in world frame (N, 3).
            root_quat_w: Robot root quaternions in world frame (N, 4).
            grid_size: Size of local grid (width, height) in meters.
            grid_res: Resolution of local grid in meters.
            offset: Offset from robot root in local frame.
            env_ids: Environment indices. If None, uses all envs.

        Returns:
            Local heightmap tensor of shape (N, num_points) with heights relative to robot.
        """
        if self.global_heightmaps is None or self.num_scenes == 0:
            num_points = int(grid_size[0] / grid_res) * int(grid_size[1] / grid_res)
            num_envs = root_pos_w.shape[0]
            zero_heightmap = torch.zeros(num_envs, num_points, device=self.device)
            zero_points = torch.zeros(num_envs, num_points, 3, device=self.device)
            return zero_heightmap, zero_points, zero_points.clone()

        if env_ids is None:
            env_ids = torch.arange(root_pos_w.shape[0], device=self.device)

        num_envs = root_pos_w.shape[0]

        # Apply scene scale to grid
        scaled_grid_width = grid_size[0]
        scaled_grid_height = grid_size[1]

        num_x = int(grid_size[0] / grid_res)
        num_y = int(grid_size[1] / grid_res)

        # Create local grid
        x = torch.linspace(-scaled_grid_width / 2, scaled_grid_width / 2, num_x, device=self.device)
        y = torch.linspace(-scaled_grid_height / 2, scaled_grid_height / 2, num_y, device=self.device)

        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
        local_grid_x = grid_x.flatten() + offset[0]
        local_grid_y = grid_y.flatten() + offset[1]
        num_points = num_x * num_y

        # Expand to (num_envs, num_points)
        local_points_x = local_grid_x.unsqueeze(0).expand(num_envs, -1)
        local_points_y = local_grid_y.unsqueeze(0).expand(num_envs, -1)
        local_points_z = torch.zeros_like(local_points_x)

        local_points = torch.stack([local_points_x, local_points_y, local_points_z], dim=-1)

        # Transform to world frame using ONLY YAW (Heading Coordinate)
        roll, pitch, yaw = euler_xyz_from_quat(root_quat_w)

        half_yaw = yaw * 0.5
        cy = torch.cos(half_yaw)
        sy = torch.sin(half_yaw)
        zeros = torch.zeros_like(cy)

        yaw_quat = torch.stack([cy, zeros, zeros, sy], dim=-1)

        # Rotate by yaw
        q_expanded = yaw_quat.unsqueeze(1).repeat(1, num_points, 1)
        points_rotated = quat_apply(q_expanded, local_points)

        # Add translation
        pos_expanded = root_pos_w.unsqueeze(1)
        points_w = points_rotated + pos_expanded

        # Get grid indices
        grid_i, grid_j = self._world_to_grid_indices(points_w, env_ids)

        # Sample heights
        scene_idx = self.env_scene_indices[env_ids].unsqueeze(1).expand(-1, num_points)
        sampled_heights = self.global_heightmaps[scene_idx, grid_i, grid_j]

        # Compute relative height
        env_origins = self.env.terrain.env_origins[env_ids]
        env_z = env_origins[:, 2].unsqueeze(1)

        sampled_z_w = sampled_heights + env_z

        # Relative to robot base Z
        robot_z = root_pos_w[:, 2].unsqueeze(1)
        local_heightmap = sampled_z_w - robot_z

        # Auto offset to align minimum height (matching control_commands.py pattern)
        auto_offset = root_pos_w[:, 2:3] - env_z + local_heightmap.min(dim=1, keepdim=True)[0]
        local_heightmap = local_heightmap - auto_offset + offset[2]

        return local_heightmap, points_w, local_points

    # ========== Visualization Methods ==========

    def set_debug_vis(self, enabled: bool) -> None:
        """Enable or disable debug visualization for SceneManager.

        Follows IsaacLab debug_vis pattern. Called by environment's _set_debug_vis_impl().
        Creates visualizers lazily on first enable.

        Args:
            enabled: Whether to enable visualization.
        """
        if enabled:
            # Lazy initialization of heightmap visualizer
            if self.cfg.occupancy is not None and self.cfg.occupancy.enable_visualization:
                if self.heightmap_visualizer is None:
                    self._create_heightmap_visualizer()
                if self.heightmap_visualizer is not None:
                    self.heightmap_visualizer.set_visibility(True)

            # Lazy initialization of object point visualizer
            if self.cfg.enable_object_visualization:
                if self.object_point_visualizer is None:
                    self._create_object_point_visualizer()
                if self.object_point_visualizer is not None:
                    self.object_point_visualizer.set_visibility(True)

            if self.bps_visualizer is not None:
                self.bps_visualizer.set_visibility(True)
        else:
            # Hide visualizers
            if self.heightmap_visualizer is not None:
                self.heightmap_visualizer.set_visibility(False)
            if self.object_point_visualizer is not None:
                self.object_point_visualizer.set_visibility(False)
            if self.bps_visualizer is not None:
                self.bps_visualizer.set_visibility(False)

    def _create_heightmap_visualizer(self) -> None:
        """Create visualization markers for heightmap (internal, called lazily)."""
        if self._vis_points_x is None:
            # Need to setup visualization grid first
            if self.cfg.occupancy is not None:
                self._setup_visualization_grid()

        if self._vis_points_x is None:
            return

        num_vis_points = len(self._vis_points_x)

        vis_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/Scene/heightmap",
            markers={
                f"point_{i}": sim_utils.SphereCfg(
                    radius=0.01,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
                )
                for i in range(num_vis_points)
            },
        )
        self.heightmap_visualizer = VisualizationMarkers(vis_cfg)

    def visualize(self) -> None:
        """Update all SceneManager visualizations.

        Called by environment's _debug_vis_callback() each frame.
        Delegates to specific visualization methods.
        """
        self._visualize_heightmap()
        self._visualize_object_points()

    def _visualize_heightmap(self) -> None:
        """Update heightmap visualization (internal). Only visualizes env 0."""
        if self.heightmap_visualizer is None or self._vis_points_x is None:
            return

        # Only visualize for env 0 to reduce overhead
        env_idx = 0
        scene_idx = self.env_scene_indices[env_idx]
        heights = self.global_heightmaps[scene_idx, self._vis_indices_i, self._vis_indices_j]

        # Construct world points for env 0
        points_xy = torch.stack([self._vis_points_x, self._vis_points_y], dim=-1)

        # Add env origin for env 0
        env_origin = self.env.terrain.env_origins[env_idx]
        points_xy = points_xy + env_origin[:2]
        points_z = heights + env_origin[2]

        points = torch.cat([points_xy, points_z.unsqueeze(-1)], dim=-1)

        self.heightmap_visualizer.visualize(points)

    def _create_object_point_visualizer(self) -> None:
        """Create visualization markers for object points (internal, called lazily)."""
        num_objects = len(self.movable_objects)
        points_per_obj = self.cfg.mesh_sample_points_per_object
        total_points = num_objects * points_per_obj * self.num_envs

        if total_points == 0:
            return

        vis_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/Scene/object_points",
            markers={
                f"point_{i}": sim_utils.SphereCfg(
                    radius=0.01,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                )
                for i in range(total_points)
            },
        )
        self.object_point_visualizer = VisualizationMarkers(vis_cfg)

    def _visualize_object_points(self) -> None:
        """Update object point visualization (internal). Visualizes all envs."""
        if self.object_point_visualizer is None:
            return

        # Visualize for all environments
        env_ids = torch.arange(self.num_envs, device=self.device)
        all_points = []

        # Iterate in deterministic order
        for obj_name in self.movable_objects.keys():
            points, _ = self.sample_object_mesh_points(obj_name, env_ids=env_ids)
            # points is (num_envs, P, 3) -> flatten to (num_envs * P, 3)
            all_points.append(points.reshape(-1, 3))

        if not all_points:
            return

        points_flat = torch.cat(all_points, dim=0)
        self.object_point_visualizer.visualize(points_flat)

    # ========== Rigid Object Management Methods ==========

    def reset(self, env_ids: torch.Tensor):
        """
        Resets the internal buffer of all managed objects.

        Args:
            env_ids: The indices of the environments to reset.
        """
        for obj_name, obj in self._all_objects.items():
            self._all_objects[obj_name].reset(env_ids)

    def reset_scene(
        self,
        env_ids: torch.Tensor,
        visible_objects: Optional[List[str]] = None,
        root_states: Optional[Dict[str, torch.Tensor]] = None,
    ):
        """
        Resets all objects in the scene to their default or specified root states.

        Objects in `visible_objects` are shown; all others are hidden (moved to z=-1000).
        If `visible_objects` is None, all objects are made visible.

        Args:
            env_ids: The indices of the environments to reset.
            visible_objects: List of object names to make visible. If None, all objects are visible.
            root_states: Optional dict mapping object names to their desired root states.
                         Each root state tensor should be of shape (len(env_ids), 13)
                         containing [pos, quat, lin_vel, ang_vel].
                         If None, uses each object's default root state.
        """
        if len(env_ids) == 0:
            return

        num_resets = len(env_ids)

        # Convert to set for O(1) lookup
        visible_set = set(visible_objects) if visible_objects is not None else None

        # Pre-allocate masks once (reuse for visible/hidden)
        visible_mask = torch.ones(num_resets, dtype=torch.bool, device=self.device)
        hidden_mask = torch.zeros(num_resets, dtype=torch.bool, device=self.device)

        for obj_name in self._all_objects.keys():
            # Determine visibility: if visible_objects is None, all visible; otherwise check set
            is_visible = (visible_set is None) or (obj_name in visible_set)
            mask = visible_mask if is_visible else hidden_mask

            # Get state if provided
            state = root_states.get(obj_name) if root_states is not None else None

            self.reset_object_state(name=obj_name, root_state=state, env_ids=env_ids, mask=mask)

    def reset_object_state(
        self,
        name: str,
        root_state: Optional[torch.Tensor] = None,
        env_ids: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        """
        Resets the state of a specific object to the provided root state.

        Args:
            name: Name of the object.
            root_state: Tensor of shape (len(env_ids), 13) containing [pos, quat, lin_vel, ang_vel].
                        If None, uses the object's default root state.
            env_ids: The indices of the environments to reset. If None, resets all environments.
            mask: Optional boolean tensor of shape (len(env_ids),) or (num_envs,).
                  If False for an env, the object is hidden (moved to z=-1000).
                  If None, all objects are assumed visible.
        """
        if name not in self._all_objects:
            raise ValueError(f"Object '{name}' not found in SceneManager.")

        obj = self._all_objects[name]

        # Determine the number of environments to reset
        if env_ids is None:
            effective_env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            effective_env_ids = env_ids

        # Get root state: use provided or default
        if root_state is not None:
            state_to_write = root_state.clone()
        else:
            # Use default state for the specified env_ids
            state_to_write = obj.data.default_root_state[effective_env_ids].clone()

        # Handle visibility mask
        if mask is not None:
            # Update internal mask storage
            self.object_masks[name][effective_env_ids] = mask

            # Hide objects where mask is False by moving them far below
            hide_indices = ~mask
            if torch.any(hide_indices):
                state_to_write[hide_indices, 0] = 0.0  # x
                state_to_write[hide_indices, 1] = 0.0  # y
                state_to_write[hide_indices, 2] = -1000.0  # z (hidden)
                state_to_write[hide_indices, 7:] = 0.0  # velocities
        else:
            # No mask provided: assume all visible
            self.object_masks[name][effective_env_ids] = True

        # Write state to simulation
        obj.write_root_state_to_sim(state_to_write, env_ids)

    def get_object(self, name: str) -> RigidObject:
        """Retrieve the raw Isaac Lab object wrapper."""
        if name in self._all_objects:
            return self._all_objects[name]
        raise ValueError(f"Object '{name}' not found in SceneManager.")

    def get_object_mask(self, name: str, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get the visibility mask of an object.

        Args:
            name: Name of the object.
            env_ids: Optional subset of environment IDs.

        Returns:
            Boolean tensor indicating if object is visible/active.
        """
        if name in self.object_masks:
            if env_ids is None:
                return self.object_masks[name]
            else:
                return self.object_masks[name][env_ids]
        raise ValueError(f"Object '{name}' not found in SceneManager.")

    def get_object_pose(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get the world position, orientation (quaternion), and visibility mask of an object.

        Args:
            name: Name of the object.
            env_ids: Optional subset of environment IDs.

        Returns:
            (position, orientation, mask) tuple.
        """
        obj = self.get_object(name)
        mask = self.get_object_mask(name, env_ids)
        if env_ids is None:
            return obj.data.root_pos_w, obj.data.root_quat_w, mask
        else:
            return obj.data.root_pos_w[env_ids], obj.data.root_quat_w[env_ids], mask

    def get_object_velocity(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the linear and angular velocity of an object.

        Args:
            name: Name of the object.
            env_ids: Optional subset of environment IDs.

        Returns:
            (linear_velocity, angular_velocity) tuple.
        """
        obj = self.get_object(name)
        if env_ids is None:
            return obj.data.root_lin_vel_w, obj.data.root_ang_vel_w
        else:
            return obj.data.root_lin_vel_w[env_ids], obj.data.root_ang_vel_w[env_ids]

    # ========== Object Contact Sensor Methods ==========

    def _setup_object_contact_sensors(self) -> None:
        """Create a ContactSensor per movable object with terrain/robot filter paths.

        Must be called during ``setup_scene()`` **before** ``clone_environments()``.
        """
        terrain_paths = []
        robot_paths = []

        if self.cfg.object_contact_filter_terrain and self.terrain_importer is not None:
            terrain_prims = sim_utils.find_matching_prims(self.terrain_importer.cfg.prim_path)
            # Each shared collider uses PhysX's singleton broadcast. A wildcard
            # matching several colliders is interpreted as one collider per env.
            terrain_paths = [
                str(prim.GetPath())
                for root in terrain_prims
                for prim in Usd.PrimRange(root)
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            ]

        if self.cfg.object_contact_filter_robot:
            robot_path = self.env.cfg.robot.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
            source_path = robot_path.replace("env_.*", "env_0")
            robot_paths = [
                f"{robot_path}/{prim.GetName()}"
                for prim in sim_utils.find_matching_prims(f"{source_path}/.*")
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ]

        filter_paths = terrain_paths + robot_paths
        if not filter_paths:
            print("[SceneManager] Warning: Object contact sensor enabled but no filter paths configured.")
            return

        self._object_contact_terrain_filter_count = len(terrain_paths)
        print(f"[SceneManager] Object contact filters: {len(terrain_paths)} terrain, {len(robot_paths)} robot links")

        for obj_name, obj_cfg in self.cfg.movable_objects.items():
            # Imported USD objects can put their rigid body under the asset root.
            source_path = obj_cfg.prim_path.replace("env_.*", "env_0")
            body = sim_utils.get_first_matching_child_prim(
                source_path, lambda prim: prim.HasAPI(UsdPhysics.RigidBodyAPI)
            )
            if body is None:
                raise RuntimeError(f"No rigid body found for object contact sensor on {source_path}.")
            body_path = obj_cfg.prim_path + str(body.GetPath())[len(source_path) :]
            sensor_cfg = ContactSensorCfg(
                prim_path=body_path,
                filter_prim_paths_expr=filter_paths,
                history_length=self.cfg.object_contact_sensor_history_length,
                force_threshold=self.cfg.object_contact_sensor_force_threshold,
            )
            sensor = ContactSensor(sensor_cfg)
            sensor_key = f"object_contact_{obj_name}"
            self.env.scene.sensors[sensor_key] = sensor
            self.object_contact_sensors[obj_name] = sensor
            print(f"[SceneManager] Created contact sensor for '{obj_name}' -> {body_path}")

    def get_object_contact_forces(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the full pair-wise contact force matrix for a movable object.

        Args:
            name: Object name (must be a movable object with contact sensor enabled).
            env_ids: Environment indices. None = all environments.

        Returns:
            force_matrix: (N, M, 3) pair-wise contact forces from each filter target
                in world frame.  M is the number of filter targets (terrain, robot, etc.).
            mask: (N,) boolean visibility mask.
        """
        if name not in self.object_contact_sensors:
            raise ValueError(
                f"No contact sensor for object '{name}'. "
                f"Ensure enable_object_contact_sensor=True and '{name}' is a movable object."
            )
        sensor = self.object_contact_sensors[name]
        mask = self.get_object_mask(name, env_ids)

        # force_matrix_w shape: (N_total, B=1, M, 3)
        if env_ids is not None:
            fm = sensor.data.force_matrix_w[env_ids, 0, :, :]  # (N, M, 3)
        else:
            fm = sensor.data.force_matrix_w[:, 0, :, :]  # (N, M, 3)

        # Zero out hidden objects
        fm = fm * mask.unsqueeze(-1).unsqueeze(-1).float()
        return fm, mask

    def get_object_contact_forces_by_source(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return terrain collider forces, robot link forces, and object visibility.

        Each force tensor contains world-frame vectors with shape (N, M, 3).
        A group with no configured filters has M = 0.
        """
        forces, mask = self.get_object_contact_forces(name, env_ids)
        terrain_count = self._object_contact_terrain_filter_count
        return forces[:, :terrain_count], forces[:, terrain_count:], mask

    def get_object_terrain_contact_forces(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get contact forces between an object and all terrain prims.

        Sums forces from all terrain filter targets (ground plane + scene terrain).

        Args:
            name: Object name.
            env_ids: Environment indices. None = all environments.

        Returns:
            forces: (N, 3) summed terrain contact force in world frame.
            mask: (N,) boolean visibility mask.
        """
        terrain_forces, _, mask = self.get_object_contact_forces_by_source(name, env_ids)
        return terrain_forces.sum(dim=1), mask

    def get_object_net_contact_forces(
        self, name: str, env_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the aggregate net contact forces on a movable object (from all colliders).

        Unlike ``get_object_contact_forces`` which returns pair-wise filtered forces,
        this returns the total net force from *all* contacting bodies.

        Args:
            name: Object name.
            env_ids: Environment indices. None = all environments.

        Returns:
            forces: (N, 3) net contact force in world frame.
            mask: (N,) boolean visibility mask.
        """
        if name not in self.object_contact_sensors:
            raise ValueError(
                f"No contact sensor for object '{name}'. "
                f"Ensure enable_object_contact_sensor=True and '{name}' is a movable object."
            )
        sensor = self.object_contact_sensors[name]
        mask = self.get_object_mask(name, env_ids)

        # net_forces_w shape: (N_total, B=1, 3)
        if env_ids is not None:
            forces = sensor.data.net_forces_w[env_ids, 0, :]  # (N, 3)
        else:
            forces = sensor.data.net_forces_w[:, 0, :]  # (N, 3)

        forces = forces * mask.unsqueeze(-1).float()
        return forces, mask

    def is_object_on_terrain(
        self, name: str, env_ids: Optional[torch.Tensor] = None, force_threshold: Optional[float] = None
    ) -> torch.Tensor:
        """Check if an object is in contact with terrain.

        Uses the filtered terrain contact forces (not net forces) to determine
        whether the object is specifically touching the terrain.

        Args:
            name: Object name.
            env_ids: Environment indices. None = all environments.
            force_threshold: Force norm threshold (N). If None, uses the configured default.

        Returns:
            (N,) boolean tensor — True if terrain contact force norm > threshold.
        """
        if force_threshold is None:
            force_threshold = self.cfg.object_contact_sensor_force_threshold

        terrain_forces, mask = self.get_object_terrain_contact_forces(name, env_ids)
        force_norm = torch.norm(terrain_forces, dim=-1)  # (N,)
        return (force_norm > force_threshold) & mask

    def check_collision(
        self, body_pos_w: torch.Tensor, env_ids: Optional[torch.Tensor] = None, buffer: float = 0.0
    ) -> torch.Tensor:
        """Check if body positions are in collision with the scene occupancy.

        Note: When terrain mesh is enabled, physical collision is handled by the simulation
        and this method returns all False (no collision) since manual checking is unnecessary.

        Args:
            body_pos_w: World positions of body parts (N, P, 3) or (N, 3).
            env_ids: Environment indices.
            buffer: Safety buffer distance. Positive means object must be that far above surface.
                    Negative allows some penetration.

        Returns:
            Boolean tensor of shape (N, P) or (N,) indicating collision.
        """
        if env_ids is None:
            env_ids = torch.arange(body_pos_w.shape[0], device=self.device)

        # When terrain mesh is enabled, physics simulation handles collision
        # No need for manual collision checking
        if self._terrain_is_static:
            if body_pos_w.dim() == 3:
                return torch.zeros(body_pos_w.shape[0], body_pos_w.shape[1], dtype=torch.bool, device=self.device)
            else:
                return torch.zeros(body_pos_w.shape[0], dtype=torch.bool, device=self.device)

        # Check if voxel data is available
        if self.global_voxels is None or self.global_voxels.numel() == 0:
            # Fallback to heightmap-based collision check
            # Check if position Z is below heightmap value (+ buffer)
            heights = self.get_height_at_positions(body_pos_w, env_ids)
            if body_pos_w.dim() == 3:
                pos_z = body_pos_w[..., 2]
            else:
                pos_z = body_pos_w[:, 2]
            is_collision = pos_z < (heights + buffer)
            return is_collision

        # If we have voxel data, use it for more accurate collision
        # Apply buffer: check a point 'buffer' distance away from the obstacle.
        # For floor penetration (buffer < 0), we check a point higher up (z - buffer).
        # If that point is occupied, we are deep inside.
        check_pos_w = body_pos_w.clone()
        check_pos_w[..., 2] -= buffer

        i, j, k = self._world_to_voxel_indices(check_pos_w, env_ids)

        # Get scene indices
        if body_pos_w.dim() == 3:
            scene_idx = self.env_scene_indices[env_ids].unsqueeze(1).expand(-1, body_pos_w.shape[1])
        else:
            scene_idx = self.env_scene_indices[env_ids]

        # Query voxels
        is_collision = self.global_voxels[scene_idx, i, j, k]
        return is_collision

    def is_line_of_sight_blocked(
        self,
        start_w: torch.Tensor,
        end_w: torch.Tensor,
        env_ids: Optional[torch.Tensor] = None,
        num_samples: int = 32,
        start_offset: float = 0.0,
        end_offset: float = 0.0,
        height_buffer: float = 0.0,
    ) -> torch.Tensor:
        """Check whether a straight line segment is blocked by scene occupancy.

        Args:
            start_w: Segment start points of shape (N, 3).
            end_w: Segment end points of shape (N, 3).
            env_ids: Environment indices. None = all environments.
            num_samples: Number of samples along the segment.
            start_offset: Distance in meters to ignore near the start point.
            end_offset: Distance in meters to ignore near the end point.
            height_buffer: Extra height margin used by the heightmap fallback.

        Returns:
            Boolean tensor of shape (N,) where True means the segment is blocked.
        """
        if env_ids is None:
            env_ids = torch.arange(start_w.shape[0], device=self.device)

        if self.cfg.occupancy is None or self.num_scenes == 0 or num_samples <= 0:
            return torch.zeros(start_w.shape[0], dtype=torch.bool, device=self.device)

        direction_w = end_w - start_w
        distance = torch.norm(direction_w, dim=-1, keepdim=True)
        safe_distance = torch.clamp(distance, min=1.0e-6)

        start_t = torch.clamp(torch.full_like(safe_distance, start_offset) / safe_distance, 0.0, 1.0)
        end_t = torch.clamp(1.0 - torch.full_like(safe_distance, end_offset) / safe_distance, 0.0, 1.0)
        valid = distance.squeeze(-1) > (start_offset + end_offset)

        base_t = torch.linspace(0.0, 1.0, num_samples, device=self.device).view(1, num_samples, 1)
        interp_t = start_t.unsqueeze(1) + (end_t - start_t).unsqueeze(1) * base_t
        samples_w = start_w.unsqueeze(1) + interp_t * direction_w.unsqueeze(1)

        if self.global_voxels is not None and self.global_voxels.numel() > 0:
            sample_i, sample_j, sample_k = self._world_to_voxel_indices(samples_w, env_ids)
            scene_idx = self.env_scene_indices[env_ids].unsqueeze(1).expand(-1, num_samples)
            blocked = self.global_voxels[scene_idx, sample_i, sample_j, sample_k]
        else:
            heights = self.get_height_at_positions(samples_w, env_ids)
            blocked = samples_w[..., 2] <= (heights + height_buffer)

        blocked = blocked & valid.unsqueeze(1)
        return blocked.any(dim=1)

    def _get_valid_floor_flat_indices(self, scene_idx: int, clearance_radius: float) -> torch.Tensor:
        """Return cached flat floor indices that satisfy a clearance constraint."""
        cache_key = None
        if self.cfg.occupancy.cache_valid_floor_indices:
            cache_key = (scene_idx, int(round(clearance_radius * 1000.0)))
            cached = self._valid_floor_indices_cache.get(cache_key)
            if cached is not None:
                return cached

        valid_flat = torch.nonzero(
            (self.scene_clearance[scene_idx] >= clearance_radius).reshape(-1), as_tuple=False
        ).squeeze(1)
        if cache_key is not None:
            self._valid_floor_indices_cache[cache_key] = valid_flat
        return valid_flat

    def _floor_flat_indices_to_local_xy(self, flat_indices: torch.Tensor, scene_idx: int) -> torch.Tensor:
        """Convert flat occupancy-grid indices to scene-local XY positions."""
        grid_i = flat_indices // self._occ_scene_y_size
        grid_j = flat_indices % self._occ_scene_y_size
        return torch.stack(
            (
                grid_i.float() * self._occ_scaled_voxel_size + self._scene_x_min[scene_idx],
                grid_j.float() * self._occ_scaled_voxel_size + self._scene_y_min[scene_idx],
            ),
            dim=-1,
        )

    def _sample_exact_floor_position_star(
        self,
        scene_idx: int,
        valid_sets: List[torch.Tensor],
        satellite_constraints: List[Tuple[float, float, float]],
        layout_count: int,
    ) -> Optional[List[torch.Tensor]]:
        """Find feasible star layouts exactly using bounded distance matrices."""
        largest_satellite_set = max(int(valid.numel()) for valid in valid_sets[1:])
        center_chunk_size = max(1, 1_000_000 // largest_satellite_set)
        satellite_xy_sets = [self._floor_flat_indices_to_local_xy(valid, scene_idx) for valid in valid_sets[1:]]

        feasible_center_parts = []
        for center_chunk in valid_sets[0].split(center_chunk_size):
            center_xy = self._floor_flat_indices_to_local_xy(center_chunk, scene_idx)
            center_is_feasible = torch.ones(center_chunk.numel(), dtype=torch.bool, device=self.device)
            for satellite_xy, (_, min_dist, max_dist) in zip(satellite_xy_sets, satellite_constraints, strict=True):
                distance_sq = (center_xy.unsqueeze(1) - satellite_xy.unsqueeze(0)).square().sum(dim=-1)
                center_is_feasible &= ((distance_sq >= min_dist * min_dist) & (distance_sq <= max_dist * max_dist)).any(
                    dim=1
                )
                if not torch.any(center_is_feasible):
                    break
            if torch.any(center_is_feasible):
                feasible_center_parts.append(center_chunk[center_is_feasible])

        if not feasible_center_parts:
            return None

        feasible_centers = torch.cat(feasible_center_parts)
        center_choices = torch.randint(feasible_centers.numel(), (layout_count,), device=self.device)
        selected_centers = feasible_centers[center_choices]
        selected_center_xy = self._floor_flat_indices_to_local_xy(selected_centers, scene_idx)
        layouts = [selected_centers]

        for valid_satellites, satellite_xy, (_, min_dist, max_dist) in zip(
            valid_sets[1:], satellite_xy_sets, satellite_constraints, strict=True
        ):
            selected_satellites = torch.empty(layout_count, dtype=torch.long, device=self.device)
            layout_chunk_size = max(1, 1_000_000 // int(valid_satellites.numel()))
            layout_indices = torch.arange(layout_count, device=self.device)
            for layout_chunk in layout_indices.split(layout_chunk_size):
                distance_sq = (
                    (selected_center_xy[layout_chunk].unsqueeze(1) - satellite_xy.unsqueeze(0)).square().sum(dim=-1)
                )
                valid_distance = (distance_sq >= min_dist * min_dist) & (distance_sq <= max_dist * max_dist)
                selected_indices = torch.multinomial(valid_distance.float(), 1).squeeze(1)
                selected_satellites[layout_chunk] = valid_satellites[selected_indices]
            layouts.append(selected_satellites)

        return layouts

    def sample_floor_position_star(
        self,
        env_ids: torch.Tensor,
        center_clearance_radius: float,
        satellite_constraints: List[Tuple[float, float, float]],
        max_attempts: int = 20,
    ) -> List[torch.Tensor]:
        """Jointly sample a center and distance-constrained satellite positions.

        A satellite constraint is ``(clearance_radius, min_dist, max_dist)``. All
        satellite distances are measured from the center in the XY plane.

        Args:
            env_ids: Environment indices to sample for.
            center_clearance_radius: Minimum center clearance from obstacles [m].
            satellite_constraints: Clearance and center-distance constraints for
                each satellite position.
            max_attempts: Number of random proposal batches before an exact,
                bounded-memory feasibility search.

        Returns:
            Center positions followed by one tensor for each satellite constraint.

        Raises:
            ValueError: If a clearance, distance bound, or retry count is invalid.
            RuntimeError: If no complete layout satisfies the requested constraints.
        """
        if center_clearance_radius < 0.0:
            raise ValueError(f"center_clearance_radius must be non-negative, got {center_clearance_radius}.")
        if max_attempts < 0:
            raise ValueError(f"max_attempts must be non-negative, got {max_attempts}.")
        for clearance_radius, min_dist, max_dist in satellite_constraints:
            if clearance_radius < 0.0:
                raise ValueError(f"clearance_radius must be non-negative, got {clearance_radius}.")
            if min_dist < 0.0 or max_dist < min_dist:
                raise ValueError(f"Invalid distance range [{min_dist}, {max_dist}] m.")

        if self.global_heightmaps is None or self.num_scenes == 0:
            origin = self.env.terrain.env_origins[env_ids]
            return [origin.clone() for _ in range(len(satellite_constraints) + 1)]

        if not satellite_constraints:
            return [self.sample_floor_positions(env_ids, clearance_radius=center_clearance_radius)]

        scene_indices = self.env_scene_indices[env_ids]
        sampled_flat = [torch.empty(len(env_ids), dtype=torch.long, device=self.device)]
        sampled_flat.extend(
            torch.empty(len(env_ids), dtype=torch.long, device=self.device) for _ in satellite_constraints
        )

        for scene_idx_tensor in torch.unique(scene_indices):
            scene_idx = int(scene_idx_tensor.item())
            scene_env_indices = torch.nonzero(scene_indices == scene_idx_tensor, as_tuple=False).flatten()
            valid_sets = [self._get_valid_floor_flat_indices(scene_idx, center_clearance_radius)]
            valid_sets.extend(
                self._get_valid_floor_flat_indices(scene_idx, clearance_radius)
                for clearance_radius, _, _ in satellite_constraints
            )
            if any(valid.numel() == 0 for valid in valid_sets):
                affected_env_ids = env_ids[scene_env_indices].detach().cpu().tolist()
                raise RuntimeError(
                    f"Unable to sample a floor-position layout for envs {affected_env_ids}, scene {scene_idx}: "
                    "at least one position has no cells satisfying its clearance constraint."
                )

            proposal_count = max(4096, 4 * int(scene_env_indices.numel()))
            successful_proposals = None
            for _ in range(max_attempts):
                proposal_flats = [
                    valid[torch.randint(valid.numel(), (proposal_count,), device=self.device)] for valid in valid_sets
                ]
                center_xy = self._floor_flat_indices_to_local_xy(proposal_flats[0], scene_idx)
                valid_layout = torch.ones(proposal_count, dtype=torch.bool, device=self.device)
                for satellite_flat, (_, min_dist, max_dist) in zip(
                    proposal_flats[1:], satellite_constraints, strict=True
                ):
                    satellite_xy = self._floor_flat_indices_to_local_xy(satellite_flat, scene_idx)
                    distance_sq = (satellite_xy - center_xy).square().sum(dim=-1)
                    valid_layout &= (distance_sq >= min_dist * min_dist) & (distance_sq <= max_dist * max_dist)

                if torch.any(valid_layout):
                    successful_proposals = [proposal[valid_layout] for proposal in proposal_flats]
                    break

            if successful_proposals is None:
                successful_proposals = self._sample_exact_floor_position_star(
                    scene_idx,
                    valid_sets,
                    satellite_constraints,
                    layout_count=int(scene_env_indices.numel()),
                )

            if successful_proposals is None:
                constraints = ", ".join(
                    f"clearance={clearance}, distance=[{min_dist}, {max_dist}] m"
                    for clearance, min_dist, max_dist in satellite_constraints
                )
                raise RuntimeError(
                    f"Unable to sample a floor-position layout in scene {scene_idx} "
                    f"with center clearance {center_clearance_radius} m and satellites ({constraints})."
                )

            choices = torch.randint(successful_proposals[0].numel(), (scene_env_indices.numel(),), device=self.device)
            for output, successful in zip(sampled_flat, successful_proposals, strict=True):
                output[scene_env_indices] = successful[choices]

        origins = self.env.terrain.env_origins[env_ids]
        positions = []
        for flat_indices in sampled_flat:
            sampled_i = flat_indices // self._occ_scene_y_size
            sampled_j = flat_indices % self._occ_scene_y_size
            positions.append(
                torch.stack(
                    (
                        sampled_i.float() * self._occ_scaled_voxel_size
                        + self._scene_x_min[scene_indices]
                        + origins[:, 0],
                        sampled_j.float() * self._occ_scaled_voxel_size
                        + self._scene_y_min[scene_indices]
                        + origins[:, 1],
                        self.global_heightmaps[scene_indices, sampled_i, sampled_j] + origins[:, 2],
                    ),
                    dim=1,
                )
            )
        return positions

    def sample_floor_positions(
        self,
        env_ids: torch.Tensor,
        clearance_radius: float = 0.25,
        reference_positions: Optional[torch.Tensor] = None,
        min_dist: float = 0.0,
        max_dist: float = float("inf"),
        max_attempts: int = 20,
    ) -> torch.Tensor:
        """Sample valid floor positions with clearance and optional distance constraints.

        This is the core sampling primitive. Use it directly or from task-level code
        for sampling robot start positions, goal positions, or object placements.

        Optimized for batch operations - all envs are processed in parallel.

        Args:
            env_ids: Environment indices to sample for.
            clearance_radius: Minimum clearance from obstacles in meters.
            reference_positions: Optional world positions (N, 3) to constrain distance from.
            min_dist: Minimum distance from reference_positions (if provided).
            max_dist: Maximum distance from reference_positions (if provided).
            max_attempts: Maximum rejection sampling attempts for distance constraints.

        Returns:
            Tensor of world positions (N, 3).

        Raises:
            ValueError: If the distance bounds or retry count are invalid.
            RuntimeError: If a scene has no floor cell satisfying the requested constraints.
        """
        if min_dist < 0.0:
            raise ValueError(f"min_dist must be non-negative, got {min_dist}.")
        if max_dist < min_dist:
            raise ValueError(f"max_dist ({max_dist}) must be greater than or equal to min_dist ({min_dist}).")
        if max_attempts < 0:
            raise ValueError(f"max_attempts must be non-negative, got {max_attempts}.")

        if self.global_heightmaps is None or self.num_scenes == 0:
            return self.env.terrain.env_origins[env_ids]

        num_envs = len(env_ids)
        scene_indices = self.env_scene_indices[env_ids]  # (N,)
        origins = self.env.terrain.env_origins[env_ids]  # (N, 3)
        sampled_flat = torch.empty(num_envs, dtype=torch.long, device=self.device)
        has_distance_constraint = reference_positions is not None and (min_dist > 0.0 or max_dist < float("inf"))

        # Build sparse valid index lists per scene instead of materializing a dense
        # per-env CDF table of shape (N, X*Y), which can easily OOM on GPU.

        if has_distance_constraint:
            local_ref_xy = (reference_positions - origins)[:, :2]
            min_dist_sq = min_dist * min_dist
            max_dist_sq = max_dist * max_dist

            def _within_distance_bounds(candidate_xy: torch.Tensor, reference_xy: torch.Tensor) -> torch.Tensor:
                dist_sq = (candidate_xy - reference_xy).square().sum(dim=-1)
                return (dist_sq >= min_dist_sq) & (dist_sq <= max_dist_sq)

        for scene_idx_tensor in torch.unique(scene_indices):
            scene_idx = int(scene_idx_tensor.item())
            scene_env_indices = torch.nonzero(scene_indices == scene_idx_tensor, as_tuple=False).flatten()
            valid_flat = self._get_valid_floor_flat_indices(scene_idx, clearance_radius)
            if valid_flat.numel() == 0:
                affected_env_ids = env_ids[scene_env_indices].detach().cpu().tolist()
                raise RuntimeError(
                    f"Unable to sample a floor position for envs {affected_env_ids}, scene {scene_idx}: "
                    f"no cells satisfy clearance {clearance_radius} m."
                )

            if not has_distance_constraint:
                choices = torch.randint(valid_flat.numel(), (scene_env_indices.numel(),), device=self.device)
                sampled_flat[scene_env_indices] = valid_flat[choices]
                continue

            # Draw all rejection candidates at once and keep the first valid
            # candidate per environment. This preserves the original sampling
            # distribution without synchronizing once per retry.
            choices = torch.randint(
                valid_flat.numel(),
                (scene_env_indices.numel(), max_attempts + 1),
                device=self.device,
            )
            retry_flat = valid_flat[choices]
            retry_xy = self._floor_flat_indices_to_local_xy(retry_flat, scene_idx)
            retry_valid = _within_distance_bounds(
                retry_xy,
                local_ref_xy[scene_env_indices].unsqueeze(1),
            )
            has_valid_retry = retry_valid.any(dim=1)
            first_valid_column = retry_valid.to(torch.int8).argmax(dim=1, keepdim=True)
            first_valid_flat = retry_flat.gather(1, first_valid_column).squeeze(1)
            sampled_flat[scene_env_indices[has_valid_retry]] = first_valid_flat[has_valid_retry]

            unresolved_indices = scene_env_indices[~has_valid_retry]
            if unresolved_indices.numel() == 0:
                continue

            # Resolve the uncommon rejection misses exactly. Chunking bounds
            # the temporary (environments x valid cells) distance matrix.
            candidate_xy = self._floor_flat_indices_to_local_xy(valid_flat, scene_idx)
            chunk_size = max(1, 1_000_000 // int(valid_flat.numel()))
            for unresolved_chunk in unresolved_indices.split(chunk_size):
                valid_dist = _within_distance_bounds(
                    candidate_xy.unsqueeze(0),
                    local_ref_xy[unresolved_chunk].unsqueeze(1),
                )
                missing_rows = torch.nonzero(~valid_dist.any(dim=1), as_tuple=False).flatten()
                if missing_rows.numel() > 0:
                    missing_env_ids = env_ids[unresolved_chunk[missing_rows]].detach().cpu().tolist()
                    raise RuntimeError(
                        f"Unable to sample a valid floor position for envs {missing_env_ids}, scene {scene_idx}, "
                        f"distance range [{min_dist}, {max_dist}] m, and clearance {clearance_radius} m."
                    )

                selected_candidate_indices = torch.multinomial(valid_dist.float(), 1).squeeze(1)
                sampled_flat[unresolved_chunk] = valid_flat[selected_candidate_indices]

        # Clamp grid indices to valid range
        sampled_i = sampled_flat // self._occ_scene_y_size
        sampled_j = sampled_flat % self._occ_scene_y_size
        sampled_i = torch.clamp(sampled_i, 0, self._occ_scene_x_size - 1)
        sampled_j = torch.clamp(sampled_j, 0, self._occ_scene_y_size - 1)

        # Convert grid to local coordinates (per-scene offsets)
        x_min_per_env = self._scene_x_min[scene_indices]
        y_min_per_env = self._scene_y_min[scene_indices]
        x_local = sampled_i.float() * self._occ_scaled_voxel_size + x_min_per_env
        y_local = sampled_j.float() * self._occ_scaled_voxel_size + y_min_per_env

        # Batch lookup heights using advanced indexing: heightmaps[scene_idx, i, j]
        z_local = self.global_heightmaps[scene_indices, sampled_i, sampled_j]

        # Build world positions
        positions_w = torch.stack(
            [
                x_local + origins[:, 0],
                y_local + origins[:, 1],
                z_local + origins[:, 2],
            ],
            dim=1,
        )

        return positions_w
