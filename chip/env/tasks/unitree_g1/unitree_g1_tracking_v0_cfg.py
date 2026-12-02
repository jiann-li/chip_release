from collections import OrderedDict

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.terrains import HfRandomUniformTerrainCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.envs import ViewerCfg

from chip.data.assets.objects import CUBE_CFG, OMOMO_SELECTED_OBJECTS
from chip.env.tasks.mdp import MotionSampleType
from chip.env.tasks.mdp.commands import MotionCommandCfg
from chip.env.tasks.mdp.observations import (
    ObjectStateFeatureCfg,
    ObservationManagerCfg,
    PropHistoryFeatureCfg,
    PropKeyframesFeatureCfg,
    AggregateObjectIGFeatureCfg,
    AggregateObjectBPSFeatureCfg,
    AggregateObjectStateFeatureCfg,
    AggregateMotionObjectTargetLocationFeatureCfg,
    MotionClipTextEmbeddingFeatureCfg,
    MotionWaypointsFeatureCfg,
    MotionHeightmapFeatureCfg,
    MotionTargetLocationFeatureCfg,
)
from chip.env.tasks.mdp.scene import SceneManagerCfg
from chip.env.tasks.unitree_g1.unitree_g1_base_cfg import (
    RANDOM_JOINT_POSITION_RANGE,
    ROBOT_BODY_NAMES,
    ROBOT_JOINT_NAMES,
    UnitreeG1EnvCfg,
    UnitreeG1EventCfg,
)


@configclass
class UnitreeG1TrackingV0EnvCfg(UnitreeG1EnvCfg):
    # env
    num_prop_his_buf = 5
    num_prop_his_obs = 3

    prop_history_key_frames = [10, 20, 50, 100]
    # prop_history_key_frames = [10, 15, 20, 25]

    stride_future_key_frames = [0, 1, 2, 3, 4]
    stride_t = len(stride_future_key_frames)

    use_mocap = True

    # Viewer
    # viewer: ViewerCfg = ViewerCfg(
    #     eye=(0, 5.0, 2.0),
    #     origin_type="asset_root",
    #     env_index=0,
    #     asset_name="robot",
    # )

    scene_manager = SceneManagerCfg(
        movable_objects={
            # "cube": CUBE_CFG,
            # "plasticbox": OMOMO_SELECTED_OBJECTS["plasticbox"],
            # "largetable": OMOMO_SELECTED_OBJECTS["largetable"],
            # "woodchair": OMOMO_SELECTED_OBJECTS["woodchair"],
            # "trashcan": OMOMO_SELECTED_OBJECTS["trashcan"],
        },
        mesh_sample_points_per_object=256,
        bps_num_points=512,
    )

    observation_manager = ObservationManagerCfg(
        features=[
            # Object state features
            ObjectStateFeatureCfg(name="cube_state", object_name="cube", num_history_obs=3),
            ObjectStateFeatureCfg(name="plasticbox_state", object_name="plasticbox", num_history_obs=3),
            ObjectStateFeatureCfg(name="trashcan_state", object_name="trashcan", num_history_obs=3),
            ObjectStateFeatureCfg(name="woodchair_state", object_name="woodchair", num_history_obs=3),
            ObjectStateFeatureCfg(name="largetable_state", object_name="largetable", num_history_obs=3),
            # Aggregate Object features
            # AggregateObjectIGFeatureCfg(mask_prob=0.05, name='all_object_ig', object_names=[
            #     'cube', 'plasticbox', 'trashcan', 'woodchair', 'largetable'
            # ]),
            # AggregateObjectBPSFeatureCfg(mask_prob=0.05, name='all_object_bps', num_points=512, object_names=[
            #     'cube', 'plasticbox', 'trashcan', 'woodchair', 'largetable'
            # ]),
            # AggregateObjectStateFeatureCfg(
            #     mask_prob=0.3,
            #     name='all_object_state',
            #     object_names=[
            #         'cube', 'plasticbox', 'trashcan', 'woodchair', 'largetable'
            #     ],
            #     num_history_obs=3,
            # ),
            # AggregateMotionObjectTargetLocationFeatureCfg(
            #     mask_prob=0.3,
            #     name='all_object_target_location',
            #     object_names=[
            #         'cube', 'plasticbox', 'trashcan', 'woodchair', 'largetable'
            #     ],
            #     include_time_phase=False,
            #     lookahead_offset_range=(100, 250),
            #     include_z=True,
            # ),
            # # AggregateMotionObjectWaypointsFeatureCfg(mask_prob=0.3),
            # # Control Command features
            # MotionWaypointsFeatureCfg(mask_prob=0.3, enable_temporal_aug=True),
            # MotionHeightmapFeatureCfg(mask_prob=0.2, noise_std=0.02, vertical_bias_range=(-0.02, 0.02), dropout_prob=0.1, dropout_value=-0.76),
            # MotionTargetLocationFeatureCfg(mask_prob=0.3, include_time_phase=False, lookahead_offset_range=(100, 250)),
            # MotionClipTextEmbeddingFeatureCfg(mask_prob=0.3, embedding_dim=512),
        ],
    )

    command = MotionCommandCfg(
        asset_name="robot",
        anchor_body_name="pelvis",
        motion_files=[
            # "chip/data/motions/LAFAN1/",
            # "chip/data/motions/g1_locomotion/",
            # "chip/data/motions/pickup_box_1027/",
            # "chip/data/motions/box1124/",
            # "chip/data/motions/pickup_box_1027/pick_box_035.hdf5",
            # "chip/data/motions/trumans_retarget/",
            "chip/data/motions/trumans_idle_retarget/",
            # "chip/data/motions/omomo_g1_holosoma/",
            # "chip/data/motions/OMOMO_retarget_g1_25fps/",
            # "chip/data/motions/trumans_retarget/2023-01-14@22-06-10_236_645.json"
        ],
        # motion_weights=[0.1, 0.7, 0.2],
        # motion_include_keys=["plasticbox", "*/LAFAN1/*", "*/g1_locomotion/*", "*/box1124/*", "*/pickup_box_1027/*", "*/trumans_idle_retarget/*", "*/trumans_retarget/*"],
        # motion_include_keys=["plasticbox", "*/trumans_retarget/*", "*/LAFAN1/*", "*/g1_locomotion/*", "*/box1124/*", "*/pickup_box_1027/*"],
        motion_exclude_keys=None,
        motion_extend_time=0.0,
        # expert_mapping=[
        #     # {"folder": "chip/data/motions/LAFAN1/", "expert_id": 0},
        #     {"folder": "chip/data/motions/g1_locomotion/", "expert_id": 0},
        #     {"folder": "chip/data/motions/pickup_box_1027/", "expert_id": 0},
        #     {"folder": "chip/data/motions/box1124/", "expert_id": 0},
        #     {"folder": "chip/data/motions/trumans_retarget/", "expert_id": 1},
        # ],
        # expert_mapping=[
        #     {"pattern": "trashcan", "expert_id": 0},
        #     {"pattern": "plasticbox", "expert_id": 1},
        #     {"pattern": "largetable", "expert_id": 2},
        #     {"pattern": "woodchair", "expert_id": 3},
        #     {"folder": "chip/data/motions/LAFAN1/", "expert_id": 4},
        #     {"folder": "chip/data/motions/g1_locomotion/", "expert_id": 4},
        #     {"folder": "chip/data/motions/box1124/", "expert_id": 4},
        #     {"folder": "chip/data/motions/pickup_box_1027/", "expert_id": 4},
        #     {"folder": "chip/data/motions/trumans_idle_retarget/", "expert_id": 5},
        #     {"folder": "chip/data/motions/trumans_retarget/", "expert_id": 5},
        # ],
        sample_type=MotionSampleType.Uniform,
        hybrid_start_ratio=0.2,
        reset_with_default_pose_ratio=0.1,
        body_names=ROBOT_BODY_NAMES,
        joint_names=ROBOT_JOINT_NAMES,
    )

    body_weights = {}  # defaut weight is 1.0
    rewards = OrderedDict(
        motion_global_anchor_pos=0.5,
        motion_global_anchor_ori=0.5,
        motion_relative_body_pos=1.0,
        motion_relative_body_ori=1.0,
        motion_global_body_lin_vel=1.0,
        motion_global_body_ang_vel=1.0,
        object_relative_pos=0.5,
        object_global_rot=0.5,
        action_rate_l2=-0.1,
        joint_limit=-10.0,
        undesired_contacts=-0.1,
    )
    adaptive_reward_params = {
        "enable": False,
        "reward_smooth_coef": 1e-4,
        "reward_sigma_range": OrderedDict(
            motion_global_anchor_pos=[0.15, 0.3],
            motion_global_anchor_ori=[0.2, 0.4],
            motion_relative_body_pos=[0.1, 0.3],
            motion_relative_body_ori=[0.15, 0.4],
            motion_global_body_lin_vel=[0.3, 1.0],
            motion_global_body_ang_vel=[1.5, 3.14],
            object_relative_pos=[0.1, 0.3],
            object_global_rot=[0.2, 0.4],
        ),
    }
    safe_time_after_reset: float = 0.5  # seconds during which terminations are suppressed after reset
    terminations = OrderedDict(
        anchor_pos_z=0.25,
        anchor_pos=0.5,  # 3D distance threshold for anchor
        anchor_ori=0.8,
        ee_body_pos_z=0.25,
        ee_body_pos=0.5,  # 3D distance threshold for end effectors
        object_pos=0.5,
        object_rot=0.8,
    )
    # randomizations
    events: UnitreeG1EventCfg = UnitreeG1EventCfg()
    # events = None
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
        terrain_type="generator",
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
    # visualize
    robot_anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)

    def __post_init__(self):
        configured_objects = set(self.scene_manager.movable_objects.keys()) if self.scene_manager is not None else set()
        filtered_features = []
        for feature_cfg in self.observation_manager.features:
            object_name = getattr(feature_cfg, "object_name", None)
            if object_name is not None and object_name not in configured_objects:
                continue

            object_names = getattr(feature_cfg, "object_names", None)
            if object_names is not None and any(name not in configured_objects for name in object_names):
                continue

            filtered_features.append(feature_cfg)
        self.observation_manager.features = filtered_features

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

        super().__post_init__()

        # env
        self.num_future_state = 9 + 2 * len(self.command.joint_names)
        self.num_priv_future = self.num_future_state + len(self.command.body_names) * 9
        self.num_object_future = 9  # 3 pos + 6 tan-norm per object
        self.num_object_future_priv = 15  # 3 pos + 6 tan-norm + 3 lin_vel + 3 ang_vel per object

        self.observation_space.update(
            dict(
                future=self.num_future_state,  # Clean future (no noise) - for value
                priv_future=self.num_priv_future,  # Privileged future (clean) - for value
            )
        )

        # Add object future observation space
        if self.scene_manager is not None:
            for obj_name in self.scene_manager.movable_objects.keys():
                self.observation_space[f"{obj_name}_future"] = self.num_object_future
                self.observation_space[f"{obj_name}_future_priv"] = self.num_object_future_priv

        # Add expert label for MoE networks
        if self.command.num_experts is not None or self.command.expert_mapping is not None:
            self.observation_space["expert_label"] = 1


@configclass
class UnitreeG1TrackingV0EnvCfg_Play(UnitreeG1TrackingV0EnvCfg):
    episode_length_s = 1000
    visualize = True
    replay = False

    def __post_init__(self):
        super().__post_init__()

        self.observation_manager.features[0].dropout_prob = 0.0

        self.command.sample_type = MotionSampleType.Start
        self.command.motion_extend_time = 0.0
        self.command.reset_with_default_pose_ratio = 0.0
        self.events = None

        # self.terrain.terrain_type = "plane"
        self.terrain.terrain_generator.size = (3.0, 3.0)
        self.terrain.terrain_generator.border_width = 10.0
        self.terrain.terrain_generator.num_rows = 3
        self.terrain.terrain_generator.num_cols = 3
