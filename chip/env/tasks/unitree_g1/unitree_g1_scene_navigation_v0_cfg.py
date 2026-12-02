"""Unitree G1 scene-navigation environment presets."""

from dataclasses import field

from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations import ObservationManagerCfg
from chip.env.tasks.mdp.observations.prop_history_feature import PropKeyframesFeatureCfg
from chip.env.tasks.mdp.scene import SceneManagerCfg, SceneOccupancyCfg
from chip.env.tasks.mdp.task_manager import TaskManagerCfg
from chip.env.tasks.mdp.tasks.scene_navigation import SceneNavigationTaskCfg

from .unitree_g1_base_cfg import make_g1_depth_observation_manager_cfg
from .unitree_g1_multitask_cfg import UnitreeG1MultitaskEnvCfg

_OCCUPANCY_FILE = "chip/data/scene_occ/1d43e076-fc80-4d55-a07d-1b7a8c6dc6e7.npy"


def _navigation_play_viewer_cfg() -> ViewerCfg:
    """Create a near-vertical viewport that follows the robot root."""
    return ViewerCfg(
        eye=(0.01, 0.0, 7.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="asset_root",
        env_index=0,
        asset_name="robot",
    )


def _scene_manager_cfg() -> SceneManagerCfg:
    """Create the navigation-only scene configuration."""
    return SceneManagerCfg(
        mesh_sample_points_per_object=0,
        enable_bps=False,
        enable_ig=False,
        occupancy=SceneOccupancyCfg(
            scene_data_files=[_OCCUPANCY_FILE],
            enable_terrain_mesh=True,
            enable_scene_usd=False,
            terrain_mesh_mode="marching_cubes",
            height_scale=0.8,
        ),
    )


def _scene_navigation_task_cfg(*, play: bool = False) -> SceneNavigationTaskCfg:
    """Use legacy navigation success, observation, and reward defaults."""
    cfg = SceneNavigationTaskCfg(
        terminate_on_collision=False,
        enable_path_planning=False,
        randomize_initial_step=not play,
        position_threshold=0.1,
        success_dwell_time=2.5,
        # Infinite bounds disable the additional speed gate and reward clipping.
        max_standing_velocity=float("inf"),
        success_requires_good_posture=False,
        success_requires_collision_free=False,
        max_distance_improvement=float("inf"),
        max_energy_cost=float("inf"),
        enable_observation_augmentation=False,
        obs_heightmap_mask_prob=0.0,
        obs_heightmap_use_estimated_robot_pose=False,
        obs_heightmap_noise_std=0.0,
        obs_heightmap_dropout_prob=0.0,
        obs_heightmap_dropout_value=-1.0,
        obs_heightmap_vertical_bias_range=(0.0, 0.0),
        obs_target_mask_prob=0.0,
        obs_target_use_estimated_robot_pose=False,
        obs_target_pos_noise_std=0.0,
    )
    cfg.rewards_weights["stillness_near_goal"] = 0.0
    return cfg


def _task_manager_cfg(*, play: bool = False) -> TaskManagerCfg:
    """Create a task manager containing only scene navigation."""
    return TaskManagerCfg(
        task_cfgs=[_scene_navigation_task_cfg(play=play)],
        sampling_strategy="weighted",
        include_task_id=True,
    )


@configclass
class UnitreeG1SceneNavigationV0EnvCfg(UnitreeG1MultitaskEnvCfg):
    """Training preset for the standalone SceneNavigation task."""

    enable_depthmap: bool = False
    scene_manager: SceneManagerCfg = field(default_factory=_scene_manager_cfg)
    task_manager: TaskManagerCfg = field(default_factory=_task_manager_cfg)
    observation_manager: ObservationManagerCfg = field(default_factory=make_g1_depth_observation_manager_cfg)

    def __post_init__(self):
        super().__post_init__()

        for feature_cfg in self.observation_manager.features:
            if isinstance(feature_cfg, PropKeyframesFeatureCfg):
                feature_cfg.dropout_prob = 0.0


@configclass
class UnitreeG1SceneNavigationV0EnvCfg_Play(UnitreeG1SceneNavigationV0EnvCfg):
    """Evaluation preset without task-observation augmentation or history dropout."""

    visualize: bool = True
    episode_length_s: float = 1000.0
    viewer: ViewerCfg = field(default_factory=_navigation_play_viewer_cfg)
    task_manager: TaskManagerCfg = field(default_factory=lambda: _task_manager_cfg(play=True))

    def __post_init__(self):
        super().__post_init__()

        self.events = None
        self.terrain.terrain_type = "plane"
