from collections import OrderedDict

import isaaclab.sim as sim_utils
import numpy as np
import torch
from gym import spaces
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from chip.env.sensors import DepthCameraRig
from chip.env.tasks.mdp.observations import ObservationManager
from chip.env.tasks.mdp.scene import SceneManager
from chip.env.tasks.unitree_g1.unitree_g1_base_cfg import UnitreeG1EnvCfg
from chip.env.tasks.utils.camera_controller import AdaptiveCameraController
from chip.env.tasks.utils.noise import uniform_noise
from chip.env.tasks.utils.state_estimator import StateEstimator


class UnitreeG1Env(DirectRLEnv):
    cfg: UnitreeG1EnvCfg

    def __init__(self, cfg: UnitreeG1EnvCfg, render_mode: str | None = None, **kwargs):
        # Reconcile post-construction feature toggles before DirectRLEnv consumes the spaces.
        cfg.sync_global_observation_spaces()
        super().__init__(cfg, render_mode, **kwargs)

        # Define observation & action spaces
        self.observation_space = spaces.Dict(
            OrderedDict(
                {
                    k: spaces.Box(
                        low=0.0,
                        high=0.0,
                        shape=((v,) if isinstance(v, int) else tuple(v)),
                        dtype=(bool if k.endswith("mask") else (int if k.endswith("label") else np.float32)),
                    )
                    for k, v in self.cfg.observation_space.items()
                }
            )
        )
        self.observation_storage_dtypes = cfg.get_observation_storage_dtypes()
        self.action_space = spaces.Box(np.ones(self.cfg.action_space) * -1.0, np.ones(self.cfg.action_space) * 1.0)

        # Initialize data and constants
        assert self.cfg.num_prop_his_buf >= self.cfg.num_prop_his_obs > 0
        self.prop_states_buf = torch.zeros(
            self.num_envs, self.cfg.num_prop_his_buf, self.cfg.num_prop_state, dtype=torch.float32, device=self.device
        )

        self._prop_noise_scales = self._get_prop_noise_scales()
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._action_scales = torch.zeros_like(self._actions)
        if isinstance(self.cfg.action_scale, dict):
            for k, v in self.cfg.action_scale.items():
                self._action_scales[:, self.robot.find_joints(k)[0]] = v
        else:
            self._action_scales += self.cfg.action_scale

        # Get specific body indices
        self._pelvis_ids, self._pelvis_names = self.robot.find_bodies(self.cfg.pelvis_names)
        self._torso_ids, self._torso_names = self.robot.find_bodies(self.cfg.torso_names)
        self._shoulder_ids, self._shoulder_names = self.robot.find_bodies(self.cfg.shoulder_names)
        self._elbow_ids, self._elbow_names = self.robot.find_bodies(self.cfg.elbow_names)
        self._hand_ids, self._hand_names = self.robot.find_bodies(self.cfg.hand_names)
        self._hip_ids, self._hip_names = self.robot.find_bodies(self.cfg.hip_names)
        self._knee_ids, self._knee_names = self.robot.find_bodies(self.cfg.knee_names)
        self._feet_ids, self._feet_names = self.robot.find_bodies(self.cfg.feet_names)
        self._ee_ids, self._ee_names = self.robot.find_bodies(self.cfg.ee_link_names)
        self._contact_feet_ids, _ = self.contact_sensor.find_bodies(self.cfg.feet_names)
        self._contact_ids, _ = self.contact_sensor.find_bodies(self.cfg.contact_link_names)
        self._noncontact_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_ids]

        # physical params on startup
        body_mass = self.robot.root_physx_view.get_masses()
        body_material = self.robot.root_physx_view.get_material_properties()
        self.physical_params = {
            "body_mass": (body_mass / self.robot.data.default_mass).to(self.device),  # relative to default mass
            "body_material": body_material.to(self.device),  # dynamic friction, static friction, restitution
        }
        self.num_shapes_per_body = []
        for link_path in self.robot.root_physx_view.link_paths[0]:
            link_physx_view = self.robot._physics_sim_view.create_rigid_body_view(link_path)  # type: ignore
            self.num_shapes_per_body.append(link_physx_view.max_shapes)
        self._material_feet_ids = [sum(self.num_shapes_per_body[:j]) for j in self._feet_ids]

        # Initialize state estimator for noisy observations
        self.state_estimator = StateEstimator(
            robot_cfg=self.cfg.robot_estimator_noise,
            object_cfg=self.cfg.object_estimator_noise,
            num_envs=self.num_envs,
            device=self.device,
        )

        # Initialize observation manager for feature observations
        if self.cfg.observation_manager is not None:
            self.observation_manager = ObservationManager(self.cfg.observation_manager, self)
        else:
            self.observation_manager = None

        if self.cfg.camera_controller.enabled and self.viewport_camera_controller is not None:
            self.camera_controller = AdaptiveCameraController(self.cfg.camera_controller, self)
            self.camera_controller.update()
        else:
            self.camera_controller = None

    def _setup_scene(self):
        self.scene_manager = SceneManager(self.cfg.scene_manager, self)
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        # Setup rigid objects, terrain, and USD scenes in one call
        self.terrain = self.scene_manager.setup_scene(
            fallback_terrain_cfg=self.cfg.terrain,
            env_spacing=self.scene.cfg.env_spacing,
        )

        self.depth_camera_rig = None
        if self.cfg.is_depth_camera_enabled():
            if self.cfg.depth_camera is None:
                raise RuntimeError("Depth camera is enabled but no sensor configuration is available.")
            self.depth_camera_rig = DepthCameraRig(self.cfg.depth_camera)
            self.depth_camera_rig.setup(
                scene=self.scene,
                terrain=self.terrain,
                robot_prim_path=self.cfg.robot.prim_path,
                scene_manager=self.scene_manager,
            )

        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._previous_actions[:] = self._actions
        self._actions[:] = actions
        self._processed_actions = self._action_scales * self._actions + self.robot.data.default_joint_pos

    def _apply_action(self):
        self.robot.set_joint_position_target(self._processed_actions)

    def _post_physics_step(self):
        # Clear state estimator cache for new timestep
        self.state_estimator.step()
        if self.camera_controller is not None:
            self.camera_controller.update()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._post_physics_step()

        terminate = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = self.episode_length_buf >= self.max_episode_length

        return terminate, time_out

    def _get_observations(self) -> OrderedDict[str, torch.Tensor]:
        observations = OrderedDict()

        e_g = self.robot.data.projected_gravity_b
        base_lin_vel = self.robot.data.root_lin_vel_b
        base_ang_vel = self.robot.data.root_ang_vel_b
        joint_pos = self.robot.data.joint_pos - self.robot.data.default_joint_pos
        joint_vel = self.robot.data.joint_vel - self.robot.data.default_joint_vel

        prop_state = torch.cat(
            [
                base_ang_vel,
                e_g,
                joint_pos,
                joint_vel,
                self._actions,
            ],
            dim=-1,
        )
        priv_state = torch.cat(
            [
                self.physical_params["body_mass"][:, self._pelvis_ids + self._torso_ids] - 1.0,
                self.physical_params["body_material"][:, self._material_feet_ids, 0],
                self.physical_params["joint_stiffness"] - 1.0,
                self.physical_params["joint_damping"] - 1.0,
                base_lin_vel,
                prop_state,
            ],
            dim=-1,
        )
        prop_state = uniform_noise(prop_state, -self._prop_noise_scales, self._prop_noise_scales)

        # Save current prop state for features (e.g. PropKeyframesFeature)
        self.current_prop_state = prop_state.clone()

        self.prop_states_buf = torch.cat(
            [
                prop_state.unsqueeze(1),
                self.prop_states_buf[:, :-1],
            ],
            dim=1,
        )

        observations["prop"] = self.prop_states_buf[:, : self.cfg.num_prop_his_obs].view(self.num_envs, -1)
        observations["priv"] = priv_state

        # Add conditioning from observation_manager (new ObservationManager)
        if hasattr(self, "observation_manager") and self.observation_manager is not None:
            obs_features = self.observation_manager.compute()
            observations.update(obs_features)

        return observations

    def reset_buffers(self, env_ids):
        # Reset scene
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self.prop_states_buf[env_ids] = 0.0

        # Reset state estimator cache
        self.state_estimator.reset(env_ids)

        # Reset observation manager features
        if self.observation_manager is not None:
            self.observation_manager.reset(env_ids)

    def _get_prop_noise_scales(self):
        noise_vector = torch.zeros(self.cfg.num_prop_state, device=self.device)
        noise_scales = self.cfg.obs_noise["noise_scales"]

        noise_vector[:3] = noise_scales["ang_vel"]
        noise_vector[3:6] = noise_scales["gravity"]
        noise_vector[6 : 6 + self.cfg.action_space] = noise_scales["dof_pos"]
        noise_vector[6 + self.cfg.action_space : 6 + self.cfg.action_space * 2] = noise_scales["dof_vel"]

        return noise_vector * self.cfg.obs_noise["noise_level"]

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # Reset scene
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        self.scene_manager.reset(env_ids)
        super()._reset_idx(env_ids)
        # Reset data and constants
        self._update_physical_params()
        self.reset_buffers(env_ids)
        if self.camera_controller is not None and self.viewport_camera_controller is not None:
            viewed_env_idx = int(self.viewport_camera_controller.cfg.env_index)
            if torch.any(env_ids == viewed_env_idx):
                self.camera_controller.reset()

    def _reset_robot(self, env_ids):
        for name, robot in self.scene.articulations.items():
            joint_pos = robot.data.default_joint_pos[env_ids]
            joint_vel = robot.data.default_joint_vel[env_ids]
            root_state = robot.data.default_root_state[env_ids]
            root_state[:, :3] += self.terrain.env_origins[env_ids]

            robot.write_root_state_to_sim(root_state, env_ids)
            robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _update_physical_params(self):
        """
        Get physical parameters.
        :param joint stiffness: relative to defualt joint stiffness.
        :param joint damping: relative to defualt joint damping.
        """
        joint_stiffness = self.robot.data.default_joint_stiffness.clone()
        joint_damping = self.robot.data.default_joint_damping.clone()
        for actuator in self.robot.actuators.values():
            joint_stiffness[:, actuator.joint_indices] = actuator.stiffness
            joint_damping[:, actuator.joint_indices] = actuator.damping
        self.physical_params["joint_stiffness"] = joint_stiffness / self.robot.data.default_joint_stiffness
        self.physical_params["joint_damping"] = joint_damping / self.robot.data.default_joint_damping
