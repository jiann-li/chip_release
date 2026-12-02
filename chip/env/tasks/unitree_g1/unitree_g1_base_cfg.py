from dataclasses import field

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.ray_caster import RayCasterCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

import chip.env.tasks.mdp as mdp
from chip.data.assets.unitree_g1 import (
    G1_29DOF_WITH_GRIPPER_REV_1_0_CFG,
    G1_ACTION_SCALE,
)
from chip.env.sensors import DEFAULT_DEPTH_CAMERA_RIG_CFG, DepthCameraRigCfg
from chip.env.tasks.mdp.observations import DepthMapFeatureCfg, ObservationManagerCfg
from chip.env.tasks.mdp.scene import SceneManagerCfg
from chip.env.tasks.utils.camera_controller import AdaptiveCameraControllerCfg
from chip.env.tasks.utils.common import load_file
from chip.env.tasks.utils.state_estimator import EstimatorNoiseCfg

ROBOT_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]
ROBOT_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

RANDOM_POSE_RANGE = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.2, 0.2),
}
RANDOM_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}
RANDOM_JOINT_POSITION_RANGE = (-0.1, 0.1)
RANDOM_JOINT_VELOCITY_RANGE = (-0.5, 0.5)


@configclass
class UnitreeG1DepthCameraEventCfg:
    """Reset events needed only by the optional depth-camera rig."""

    randomize_depth_camera_extrinsics = EventTerm(
        func=mdp.randomize_depth_camera_extrinsics,
        mode="reset",
    )


@configclass
class UnitreeG1EventCfg(UnitreeG1DepthCameraEventCfg):
    """Configuration for randomization."""

    # ------------------ startup ------------------
    random_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )

    add_torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (0.0, 3.0),
            "operation": "add",
        },
    )

    random_torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    random_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 3.0),
            "dynamic_friction_range": (0.3, 2.5),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    random_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    # ------------------ reset ------------------
    random_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    random_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.1),
            "armature_distribution_params": (0.005, 0.025),
            "operation": "abs",
            "distribution": "uniform",
        },
    )

    # ------------------ interval ------------------
    random_push_robot = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(3.0, 6.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-1.0, 1.0),
        },
    )


def make_g1_depth_camera_cfg() -> DepthCameraRigCfg:
    """Create the logical depth sensor mounted on the G1 torso."""
    return DEFAULT_DEPTH_CAMERA_RIG_CFG.replace(
        extrinsic_dr=DEFAULT_DEPTH_CAMERA_RIG_CFG.extrinsic_dr.replace(enabled=True),
        # Keep the visible limbs continuous around the elbow and knee while excluding the large
        # torso/pelvis meshes. Fixed gripper and foot geometry is merged into wrist-yaw and
        # ankle-roll links.
        visible_robot_body_names=[
            ".*_hip_roll_link",
            ".*_hip_yaw_link",
            ".*_knee_link",
            ".*_ankle_pitch_link",
            ".*_ankle_roll_link",
            ".*_shoulder_roll_link",
            ".*_shoulder_yaw_link",
            ".*_elbow_link",
            ".*_wrist_roll_link",
            ".*_wrist_pitch_link",
            ".*_wrist_yaw_link",
        ],
    ).replace_camera_fields(
        prim_path="/World/envs/env_.*/Robot/torso_link",
        max_distance=5.0,
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=(0.0576235, 0.01753, 0.42987),
            rot=(0.9149596678498247, 0.0, 0.40354529635239006, 0.0),
            convention="world",
        ),
    )


def make_g1_depth_map_feature_cfg() -> DepthMapFeatureCfg:
    """Create the policy-side feature consuming the G1 depth sensor."""
    camera_rig = make_g1_depth_camera_cfg()
    camera_cfg = camera_rig.get_primary_camera_cfg()
    return DepthMapFeatureCfg(
        enabled=False,
        sensor_name=camera_rig.primary_sensor_name,
        width=camera_cfg.pattern_cfg.width,
        height=camera_cfg.pattern_cfg.height,
        max_distance=camera_cfg.max_distance,
        history_length=4,
        history_frame_offsets=(7, 4, 2, 0),
    )


def make_g1_depth_observation_manager_cfg() -> ObservationManagerCfg:
    """Create a global observation manager containing the optional G1 depth feature."""
    return ObservationManagerCfg(features=[make_g1_depth_map_feature_cfg()])


@configclass
class UnitreeG1EnvCfg(DirectRLEnvCfg):
    # env
    robot: ArticulationCfg = G1_29DOF_WITH_GRIPPER_REV_1_0_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    scene_manager: SceneManagerCfg = SceneManagerCfg()
    depth_camera: DepthCameraRigCfg | None = field(default_factory=make_g1_depth_camera_cfg)
    enable_depth_camera: bool = False
    observation_manager: ObservationManagerCfg | None = None
    num_joints: int = 29
    num_prop_his_buf: int = 5  # number of stored prop history frames
    num_prop_his_obs: int = 1  # number of prop used in observations
    episode_length_s: float = 10.0
    decimation: int = 4  # inner loop number
    visualize: bool = False  # visualize markers
    replay: bool = False  # replay data
    use_mocap: bool = False  # enable mocap device
    obs_noise: dict = dict(
        noise_level=1.0,
        noise_scales=dict(
            dof_pos=0.01,
            dof_vel=0.5,
            ang_vel=0.2,
            gravity=0.005,
            robot_pos=0.0,
            robot_rot=0.0,
            object_pos=0.0,
            object_rot=0.0,
        ),
    )
    # state estimator noise config
    robot_estimator_noise: EstimatorNoiseCfg = EstimatorNoiseCfg(pos_std=0.03, rot_std=0.05, enabled=True)
    object_estimator_noise: EstimatorNoiseCfg = EstimatorNoiseCfg(pos_std=0.03, rot_std=0.05, enabled=True)
    camera_controller: AdaptiveCameraControllerCfg = AdaptiveCameraControllerCfg()

    # body patterns
    pelvis_names = "pelvis"
    torso_names = "torso_link"
    shoulder_names = ".*_shoulder_roll_link"
    elbow_names = ".*_elbow_link"
    hand_names = ".*_wrist_yaw_link"
    hip_names = ".*_hip_yaw_link"
    knee_names = ".*_knee_link"
    feet_names = ".*_ankle_roll_link"
    gripper_names = ".*_gripper_f90c_end_effector_link"
    ee_link_names = [hand_names, feet_names]
    contact_link_names = [hand_names, feet_names]

    # simulation
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,  # inner simulation time step
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=sim_utils.PhysxCfg(gpu_max_rigid_patch_count=40 * 2**15, gpu_collision_stack_size=2**29),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
        debug_vis=True,
    )

    def get_depth_map_feature_cfg(self, *, enabled_only: bool = True) -> DepthMapFeatureCfg | None:
        """Return the unique global depth feature, optionally requiring it to be enabled."""
        if self.observation_manager is None:
            return None

        depth_features = [
            feature_cfg
            for feature_cfg in self.observation_manager.features
            if isinstance(feature_cfg, DepthMapFeatureCfg)
        ]
        if len(depth_features) > 1:
            raise ValueError("UnitreeG1EnvCfg supports at most one global DepthMapFeatureCfg.")
        if not depth_features:
            return None

        depth_feature_cfg = depth_features[0]
        if enabled_only and not depth_feature_cfg.enabled:
            return None
        return depth_feature_cfg

    def sync_global_observation_spaces(self) -> None:
        """Reconcile task flags, camera lifecycle, reset events, and Gym spaces."""
        depth_feature_cfg = self.get_depth_map_feature_cfg(enabled_only=False)
        if depth_feature_cfg is not None and hasattr(self, "enable_depthmap"):
            depth_feature_cfg.enabled = bool(self.enable_depthmap)

        depth_camera_enabled = self.is_depth_camera_enabled()
        if depth_camera_enabled and self.depth_camera is None:
            raise ValueError("Depth camera is enabled but UnitreeG1EnvCfg.depth_camera is None.")

        events_cfg = getattr(self, "events", None)
        if depth_camera_enabled and events_cfg is None:
            self.events = UnitreeG1DepthCameraEventCfg()
        elif not depth_camera_enabled and type(events_cfg) is UnitreeG1DepthCameraEventCfg:
            self.events = None

        if self.observation_manager is None:
            return

        if not isinstance(getattr(self, "observation_space", None), dict):
            return

        for feature_cfg in self.observation_manager.features:
            self.observation_space.pop(feature_cfg.name, None)
            self.observation_space.pop(f"{feature_cfg.name}_mask", None)

        for feature_cfg in self.observation_manager.features:
            if feature_cfg.enabled:
                self.observation_space[feature_cfg.name] = feature_cfg.get_dim()
                self.observation_space[f"{feature_cfg.name}_mask"] = 1

    def is_depth_camera_enabled(self) -> bool:
        """Return whether a camera is needed by observations or direct consumers."""
        depth_feature_cfg = self.get_depth_map_feature_cfg(enabled_only=True)
        return self.enable_depth_camera or depth_feature_cfg is not None

    def get_observation_storage_dtypes(self) -> dict[str, str]:
        """Return rollout-only dtype overrides declared by enabled global features."""
        if self.observation_manager is None:
            return {}

        return {
            feature_cfg.name: feature_cfg.rollout_storage_dtype
            for feature_cfg in self.observation_manager.features
            if feature_cfg.enabled and feature_cfg.rollout_storage_dtype is not None
        }

    def __post_init__(self):
        # simulation settings
        self.sim.physics_material = self.terrain.physics_material
        self.sim.render_interval = self.decimation
        # env
        self.num_physical_params = 2 + 2 + self.num_joints * 2
        self.num_prop_state = 3 + 3 + self.num_joints * 3
        self.num_priv_state = 3 + self.num_prop_state + self.num_physical_params

        self.observation_space: dict = dict(prop=self.num_prop_state * self.num_prop_his_obs, priv=self.num_priv_state)

        self.action_space: int = self.num_joints
        self.action_scale: float | dict = G1_ACTION_SCALE
        self.state_space: int = 0

        self.sync_global_observation_spaces()

    def load(self, cfg_file: str):
        def _set_param(obj, parameters):
            _invalid_params = []
            for key, value in parameters.items():
                if hasattr(obj, key):
                    if isinstance(value, dict):
                        for sub_key in _set_param(getattr(obj, key), value):
                            _invalid_params.append(f"{key}.{sub_key}")
                    else:
                        setattr(obj, key, value)
                else:
                    _invalid_params.append(key)
            return _invalid_params

        params = load_file(cfg_file)
        invalid_params = _set_param(self, params)
        self.sync_global_observation_spaces()
        if len(invalid_params):
            print(f"\033[93mInvlid params from cfg: {cfg_file}: {invalid_params}\033[0m")
        return params
