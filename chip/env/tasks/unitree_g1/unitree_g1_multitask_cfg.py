"""Multi-task environment configuration for Unitree G1.

This configuration extends UnitreeG1EnvCfg to enable training a generalist
policy across multiple tasks (locomotion and manipulation).

Observation Space Architecture:
- Base observations from UnitreeG1EnvCfg (robot proprioception, etc.)
- Task-specific observations from each task's observation_space
- Task ID one-hot encoding (if include_task_id=True)

All task observation spaces are merged (union) since tasks mask internally.
"""

from dataclasses import field

import isaaclab.sim as sim_utils
from isaaclab.terrains import HfRandomUniformTerrainCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from chip.data.assets.objects import OMOMO_SELECTED_OBJECTS
from chip.env.tasks.mdp.commands import MotionCommandCfg
from chip.env.tasks.mdp.observations import ObservationManagerCfg
from chip.env.tasks.mdp.observations.clip_features import RuntimeClipTextCfg
from chip.env.tasks.mdp.observations.prop_history_feature import PropHistoryFeatureCfg, PropKeyframesFeatureCfg
from chip.env.tasks.mdp.scene import SceneManagerCfg, SceneOccupancyCfg
from chip.env.tasks.mdp.task_manager import TaskManagerCfg
from chip.env.tasks.mdp.tasks.move_object import (
    SceneMoveObjectTaskCfg,
    SceneNavigateMoveObjectTaskCfg,
)
from chip.env.tasks.unitree_g1.unitree_g1_base_cfg import (
    UnitreeG1DepthCameraEventCfg,
    UnitreeG1EnvCfg,
    UnitreeG1EventCfg,
)


@configclass
class UnitreeG1MultitaskEventCfg(UnitreeG1EventCfg):
    """Configuration for randomization in multi-task environment.

    Inherits all events from UnitreeG1EventCfg.
    """

    pass


@configclass
class UnitreeG1MultitaskEnvCfg(UnitreeG1EnvCfg):
    """Configuration for the Unitree G1 multi-task environment.

    Inherits from UnitreeG1EnvCfg:
    - Robot configuration (G1_29DOF_WITH_GRIPPER)
    - Scene manager configuration
    - Contact sensor configuration
    - Terrain configuration
    - Body name patterns (pelvis, torso, feet, hands, etc.)
    - Observation noise settings
    - Simulation settings

    Adds:
    - Task manager configuration with task_cfgs list
    - Aggregated observation space from all tasks
    """

    num_prop_his_buf = 5
    num_prop_his_obs = 3
    prop_history_key_frames: list[int] = [10, 20, 50, 100]
    # prop_history_key_frames: list[int] = [10, 15, 20, 25]
    # Override episode length for multi-task (some tasks need more time)
    episode_length_s: float = 50.0

    visualize: bool = False

    # Viewer
    # viewer: ViewerCfg = ViewerCfg(
    #     eye=(0, 0, 7.0),
    #     # eye=(-1., -1., 1.0),
    #     origin_type="asset_root",
    #     asset_name="robot",
    #     env_index=0,
    # )

    # Populated with the camera reset event when the policy or a direct consumer enables the sensor.
    events: UnitreeG1DepthCameraEventCfg | None = None

    # Optional motion command for motion-based resets
    # If set, subtasks can access env.motion_command for sampling poses
    motion_command: MotionCommandCfg | None = None
    # motion_command: MotionCommandCfg | None = MotionCommandCfg(
    #     asset_name="robot",
    #     anchor_body_name="pelvis",
    #     motion_files=[
    #         # "chip/data/motions/LAFAN1/",
    #         # "chip/data/motions/g1_locomotion/",
    #         # "chip/data/motions/pickup_box_1027/",
    #         # "chip/data/motions/box1124/",
    #         # "chip/data/motions/pickup_box_1027/pick_box_035.hdf5",
    #         # "chip/data/motions/trumans_retarget/"
    #         # "chip/data/motions/trumans_idle_retarget/"
    #         "chip/data/motions/omomo_g1_holosoma/",
    #     ],
    #     motion_weights=None,
    #     motion_include_keys=["largetable"],
    #     motion_exclude_keys=None,
    #     motion_extend_time=0.0,
    #     sample_type=MotionSampleType.Start,
    #     body_names=ROBOT_BODY_NAMES,
    #     joint_names=ROBOT_JOINT_NAMES,
    # )

    # Scene Manager - handles the simulation scene and objects
    scene_manager = SceneManagerCfg(
        movable_objects={
            # "cube": CUBE_CFG,
            "plasticbox": OMOMO_SELECTED_OBJECTS["plasticbox"],
            # "largetable": OMOMO_SELECTED_OBJECTS["largetable"],
            # "woodchair": OMOMO_SELECTED_OBJECTS["woodchair"],
            # "trashcan": OMOMO_SELECTED_OBJECTS["trashcan"],
        },
        mesh_sample_points_per_object=256,
        bps_num_points=512,
        occupancy=SceneOccupancyCfg(
            # scene_data_files=["chip/data/scene_occ/"],
            # scene_data_files=["chip/data/scene_occ_selected/"],
            scene_data_files=[
                "chip/data/scene_occ/1d43e076-fc80-4d55-a07d-1b7a8c6dc6e7.npy"
            ],  # single scene for debugging
            # scene_data_files=[
            #     "/home/jnli/DATA/home_scenes/scenes/MV7J6NIKTKJZ2AABAAAAADA8_usd/"
            #     "start_result_navigation_simplified_voxels.npz"
            # ],
            # scene_data_files=[
            #     "chip/data/scene_occ/1d43e076-fc80-4d55-a07d-1b7a8c6dc6e7.npy",
            #     "chip/data/scene_occ/1a1e205b-3f54-49fb-8154-e2d61c3682ae.npy",
            #     "chip/data/scene_occ/2a6d5f03-79ed-4fde-83c4-1548ef7082d0.npy",
            # ],
            enable_terrain_mesh=True,
            enable_scene_usd=False,
            terrain_mesh_mode="marching_cubes",
            height_scale=0.8,  # 0.8
        ),
    )

    # Task Manager - contains list of task configurations
    task_manager: TaskManagerCfg = field(
        default_factory=lambda: TaskManagerCfg(
            task_cfgs=[
                # SceneMoveObjectTaskCfg(
                #     object_name="plasticbox",
                #     runtime_clip=RuntimeClipTextCfg(
                #         enabled=True,
                #         texts=[
                #             "Push the plasticbox, and set it back down.",
                #             "Lift the plasticbox, move the plasticbox, and put down the plasticbox.",
                #             "Pull the plasticbox, and set it back down.",
                #             "Kick the plasticbox, and set it back down.",
                #         ],
                #         sampling_mode="uniform",
                #     ),
                # ),
                SceneNavigateMoveObjectTaskCfg(
                    object_name="plasticbox",
                    move_cfg=SceneMoveObjectTaskCfg(
                        object_name="plasticbox",
                        runtime_clip=RuntimeClipTextCfg(
                            enabled=True,
                            texts=[
                                "Push the plasticbox, and set it back down.",
                                "Lift the plasticbox, move the plasticbox, and put down the plasticbox.",
                                "Pull the plasticbox, and set it back down.",
                                "Kick the plasticbox, and set it back down.",
                            ],
                            sampling_mode="uniform",
                        ),
                    ),
                    # terminate_on_collision=False,
                ),
                # SceneNavigationTaskCfg(
                #     terminate_on_collision=False,
                #     # enable_phys_collision=False,
                #     enable_path_planning=False,
                #     enable_observation_augmentation=True,
                #     obs_heightmap_mask_prob=0.1,
                #     obs_heightmap_use_estimated_robot_pose=True,
                #     obs_heightmap_noise_std=0.02,
                #     obs_heightmap_dropout_prob=0.08,
                #     obs_heightmap_dropout_value=-1.0,
                #     obs_heightmap_vertical_bias_range=(-0.02, 0.02),
                #     obs_target_mask_prob=0.05,
                #     obs_target_use_estimated_robot_pose=True,
                #     obs_target_pos_noise_std=0.01,
                # ),
                # SceneObjectMovingTaskCfg(
                #     enable_geo_collision=False,
                #     object_name="plasticbox",
                #     runtime_clip=RuntimeClipTextCfg(
                #         enabled=True,
                #         texts=["Lift the plasticbox, rotate the plasticbox, and set it back down."],
                #     ),
                # ),
                # ChainedSceneTaskCfg(
                #     num_cycles=2,
                #     object_names=["cube", "plasticbox"],
                #     link_nav_target_to_object=True,
                # ),
            ],  # Override in subclass or instance
            sampling_strategy="weighted",
            include_task_id=True,
        )
    )

    # terrain
    TERRAIN_CFG = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=False,
        use_cache=False,
        sub_terrains={
            "random_rough": HfRandomUniformTerrainCfg(
                proportion=0.2, noise_range=(0.01, 0.03), noise_step=0.02, border_width=0.25
            ),
        },
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=TERRAIN_CFG,
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
        debug_vis=False,
    )

    def __post_init__(self):
        # Configure shared observation features
        if self.observation_manager is None:
            self.observation_manager = ObservationManagerCfg(features=[])

        self.observation_manager.features.append(
            PropHistoryFeatureCfg(
                name="prop_hist",
                history_length=15,
                num_prop_state=3 + 3 + self.num_joints * 3,
            )
        )

        # Add shared Prop History Feature
        self.observation_manager.features.append(
            PropKeyframesFeatureCfg(
                name="prop_keyframes",
                key_frames=self.prop_history_key_frames,
                num_prop_state=3 + 3 + self.num_joints * 3,
                dropout_prob=0.3,
            )
        )

        # Call parent post_init to set up base observation/action spaces
        super().__post_init__()

        # Aggregate observation spaces from all enabled tasks
        self._aggregate_task_observation_spaces()

    def _aggregate_task_observation_spaces(self):
        """Merge observation spaces from all enabled tasks.

        Uses get_aggregated_observation_space() which recursively collects
        observation spaces from subtasks for CompositeTaskCfg.

        Tasks may have overlapping observation keys with the same dimension,
        which is fine since tasks mask internally. For conflicting dimensions,
        take the maximum to ensure all tasks can use the space.

        Also adds observation mask dimensions for each task that enables it.
        """
        enabled_tasks = [cfg for cfg in self.task_manager.task_cfgs if cfg.enabled]
        num_tasks = len(enabled_tasks)

        # Add task_id one-hot encoding
        if self.task_manager.include_task_id and num_tasks > 0:
            self.observation_space["task_id"] = num_tasks

        # Merge observation spaces from all tasks (recursively for CompositeTaskCfg)
        for task_cfg in enabled_tasks:
            # Get aggregated observation space (includes subtasks for CompositeTaskCfg)
            task_obs_space = task_cfg.get_aggregated_observation_space()

            # Merge task observations
            for obs_name, obs_dim in task_obs_space.items():
                if obs_name in self.observation_space:
                    # Take maximum dimension if there's a conflict
                    existing_dim = self.observation_space[obs_name]
                    if existing_dim != obs_dim:
                        print(
                            f"[MultitaskCfg] Warning: observation '{obs_name}' has "
                            f"conflicting dims ({existing_dim} vs {obs_dim}), using max"
                        )
                        self.observation_space[obs_name] = max(existing_dim, obs_dim)
                else:
                    self.observation_space[obs_name] = obs_dim

                # Add task observation mask (1-dim per observation key)
                if task_cfg.include_observation_mask:
                    mask_name = f"{obs_name}_mask"
                    self.observation_space[mask_name] = 1


# =============================================================================
# Helper Functions for Task Configurations
# =============================================================================


@configclass
class UnitreeG1MultitaskEnvCfg_Play(UnitreeG1MultitaskEnvCfg):
    """Play configuration for multi-task environment.

    Base play configuration that can be extended with specific tasks.
    Disables randomization events and extends episode length.
    """

    visualize: bool = True

    episode_length_s: float = 1000.0

    def __post_init__(self):
        super().__post_init__()

        for feature_cfg in self.observation_manager.features:
            if isinstance(feature_cfg, PropKeyframesFeatureCfg):
                feature_cfg.dropout_prob = 0.0

        # Disable events for play mode
        self.events = None

        self.terrain.terrain_type = "plane"
        # self.terrain.terrain_generator.size = (3.0, 3.0)
        # self.terrain.terrain_generator.border_width = 10.0
        # self.terrain.terrain_generator.num_rows = 3
        # self.terrain.terrain_generator.num_cols = 3
