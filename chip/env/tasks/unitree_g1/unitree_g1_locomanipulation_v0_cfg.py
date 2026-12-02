"""Unitree G1 scene-aware loco-manipulation environment presets."""

import os
from collections import OrderedDict
from dataclasses import field

from isaaclab.utils import configclass

from chip.data.assets.objects import CUBE_CFG, OMOMO_SELECTED_OBJECTS
from chip.env.tasks.mdp.observations import ObservationManagerCfg
from chip.env.tasks.mdp.observations.clip_features import RuntimeClipTextCfg
from chip.env.tasks.mdp.observations.prop_history_feature import PropKeyframesFeatureCfg
from chip.env.tasks.mdp.scene import SceneManagerCfg, SceneOccupancyCfg
from chip.env.tasks.mdp.task_manager import TaskManagerCfg
from chip.env.tasks.mdp.tasks.move_object import SceneMoveObjectTaskCfg, SceneNavigateMoveObjectTaskCfg
from chip.env.tasks.mdp.tasks.object_manipulation import SceneNavigateToObjectTaskCfg

from .unitree_g1_base_cfg import make_g1_depth_observation_manager_cfg
from .unitree_g1_multitask_cfg import UnitreeG1MultitaskEnvCfg

_OBJECT_NAME = "cube"
_OBJECT_CFGS = {**OMOMO_SELECTED_OBJECTS, "cube": CUBE_CFG}
_OCCUPANCY_FILE = "chip/data/scene_occ/1d43e076-fc80-4d55-a07d-1b7a8c6dc6e7.npy"
_TEXT_PROMPT_ENV = "CHIP_LOCOMANIP_TEXT_PROMPT"
_DEFAULT_CLIP_PROMPTS = (
    "Push the {object_name}, and set it back down.",
    "Lift the {object_name}, move the {object_name}, and put down the {object_name}.",
    "Pull the {object_name}, and set it back down.",
    "Kick the {object_name}, and set it back down.",
)


def _scene_manager_cfg() -> SceneManagerCfg:
    """Create the scene configuration for the selected movable object."""
    return SceneManagerCfg(
        movable_objects={_OBJECT_NAME: _OBJECT_CFGS[_OBJECT_NAME]},
        mesh_sample_points_per_object=256,
        bps_num_points=512,
        occupancy=SceneOccupancyCfg(
            scene_data_files=[_OCCUPANCY_FILE],
            enable_terrain_mesh=True,
            enable_scene_usd=False,
            terrain_mesh_mode="marching_cubes",
            height_scale=0.8,
        ),
    )


def _runtime_clip_cfg() -> RuntimeClipTextCfg:
    """Configure the move phase's CLIP text observation."""
    text_prompt = os.getenv(_TEXT_PROMPT_ENV, "").strip()
    clip_prompts = [text_prompt] if text_prompt else list(_DEFAULT_CLIP_PROMPTS)
    return RuntimeClipTextCfg(
        enabled=True,
        texts=clip_prompts,
        sampling_mode="fixed" if len(clip_prompts) == 1 else "uniform",
        resample_on_reset=len(clip_prompts) > 1,
    )


def _locomanipulation_task_cfg() -> SceneNavigateMoveObjectTaskCfg:
    """Sample the relocation goal at handoff and expose its planar position to the policy."""
    goal_distance_range = (1.5, 3.0)
    navigate_cfg = SceneNavigateToObjectTaskCfg(
        object_name=_OBJECT_NAME,
        object_height=-1.0,
        approach_success_dwell_time=0.0,
        approach_success_speed_threshold=1.5,
    )
    move_cfg = SceneMoveObjectTaskCfg(
        object_name=_OBJECT_NAME,
        task_episode_length=40.0,
        base_height_threshold=0.3,
        randomize_initial_step=False,
        include_z=False,
        max_obs_distance=4.0,
        shared_obs_prefix="object",
        target_obs_name="target_location",
        clearance_radius=0.15,
        min_goal_distance=goal_distance_range[0],
        max_goal_distance=goal_distance_range[1],
        runtime_clip=_runtime_clip_cfg(),
    )
    # Pay terminal events once at the composite level.
    move_cfg.rewards_weights.update(success=0.0, failure=0.0)
    return SceneNavigateMoveObjectTaskCfg(
        object_name=_OBJECT_NAME,
        task_episode_length=40.0,
        randomize_initial_step=False,
        near_goal_distance_range=goal_distance_range,
        far_goal_distance_range=goal_distance_range,
        far_goal_prob=0.0,
        navigate_cfg=navigate_cfg,
        move_cfg=move_cfg,
        share_collision_settings=True,
        rewards_weights=OrderedDict(
            # Match the four-subtask baseline's navigation progress reward scale.
            phase_progress=0.5,
            scene_collision_penalty=0.0,
            phase_0_complete_bonus=5.0,
            phase_1_complete_bonus=5.0,
            task_failure_penalty=-10.0,
        ),
    )


def _task_manager_cfg() -> TaskManagerCfg:
    """Create a task manager containing only loco-manipulation."""
    return TaskManagerCfg(
        task_cfgs=[_locomanipulation_task_cfg()],
        sampling_strategy="weighted",
        include_task_id=True,
    )


@configclass
class UnitreeG1LocomanipulationV0EnvCfg(UnitreeG1MultitaskEnvCfg):
    """Training preset for two-stage object relocation."""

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
class UnitreeG1LocomanipulationV0EnvCfg_Play(UnitreeG1LocomanipulationV0EnvCfg):
    """Play preset for two-stage object relocation."""

    visualize: bool = True
    episode_length_s: float = 1000.0

    def __post_init__(self):
        super().__post_init__()

        self.events = None
        self.terrain.terrain_type = "plane"
