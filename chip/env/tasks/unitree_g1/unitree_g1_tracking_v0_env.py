from collections import OrderedDict

import torch
from isaaclab.markers import VisualizationMarkers

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp import MotionLoader
from chip.env.tasks.mdp.commands import MotionCommand
from chip.env.tasks.unitree_g1.unitree_g1_base_env import UnitreeG1Env
from chip.env.tasks.unitree_g1.unitree_g1_tracking_v0_cfg import UnitreeG1TrackingV0EnvCfg


class UnitreeG1TrackingV0Env(UnitreeG1Env):
    cfg: UnitreeG1TrackingV0EnvCfg

    def __init__(self, cfg: UnitreeG1TrackingV0EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Logging
        self._episode_rewards = dict()
        self._episode_terminations = dict()

        # command
        motion = MotionLoader(
            self.step_dt,
            sim_quat_order="wxyz",
            sim_joint_order={"robot": self.cfg.command.joint_names},
            sim_body_order={"robot": self.cfg.command.body_names},
            motion_files=self.cfg.command.motion_files,
            motion_weights=self.cfg.command.motion_weights,
            motion_include_keys=self.cfg.command.motion_include_keys,
            motion_exclude_keys=self.cfg.command.motion_exclude_keys,
            motion_extend_time=self.cfg.command.motion_extend_time,
            movable_object_names=list(self.scene_manager.movable_objects.keys()),
            num_experts=self.cfg.command.num_experts,
            expert_mapping=self.cfg.command.expert_mapping,
            device=self.device,
        )
        self.command = MotionCommand(self.cfg.command, motion, self)

        # Initialize observation manager now that motion commands are available
        if self.observation_manager is not None:
            self.observation_manager.initialize()

        # constants
        self._command_ee_ids = [i for i, name in enumerate(self.command.cfg.body_names) if name in self._ee_names]
        self._body_weights = torch.tensor([self.cfg.body_weights.get(k, 1.0) for k in self.cfg.command.body_names])
        self._body_weights = self._body_weights / torch.sum(self._body_weights)
        self._body_weights = (
            self._body_weights.unsqueeze(0).repeat(self.num_envs, 1).to(dtype=torch.float32, device=self.device)
        )
        self.adaptive_reward_sigmas = {
            name: sigma[1] * torch.ones(1, 1, dtype=torch.float32, device=self.device)
            for name, sigma in self.cfg.adaptive_reward_params["reward_sigma_range"].items()
        }
        self.adaptive_reward_errors = {}

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.visualize)

    def _apply_action(self):
        super()._apply_action()
        if self.cfg.replay:
            # visualize only for play (mocap) data, not for inference dynamics (different from render);
            # to be consistent with isaaclab directenv, dynamics is open all the time in isaaclab framework;
            # no support for play kinematics; in pybullet and mujoco, this is controllable; the consequence is,
            # you may observe the robot or object jitter, but it is ok. Play faster will alleviate.
            root_state = torch.cat(
                [
                    self.command.body_pos_w["robot"][:, 0],
                    self.command.body_quat_w["robot"][:, 0],
                    self.command.body_lin_vel_w["robot"][:, 0],
                    self.command.body_ang_vel_w["robot"][:, 0],
                ],
                dim=-1,
            )
            self.robot.write_root_state_to_sim(root_state)
            self.robot.write_joint_state_to_sim(self.command.joint_pos["robot"], self.command.joint_vel["robot"])

            # Replay objects
            for obj_name in self.scene_manager.movable_objects.keys():
                if obj_name in self.command.motion.root_pos_w:
                    frame_idx = self.command.time_steps
                    mask = self.command.motion.object_masks[obj_name][frame_idx]

                    root_pos = self.command.motion.root_pos_w[obj_name][frame_idx] + self.terrain.env_origins
                    root_quat = self.command.motion.root_quat_w[obj_name][frame_idx]
                    root_lin_vel = self.command.motion.root_lin_vel_w[obj_name][frame_idx]
                    root_ang_vel = self.command.motion.root_ang_vel_w[obj_name][frame_idx]

                    root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)

                    # Apply to all envs
                    self.scene_manager.reset_object_state(obj_name, root_state, mask=mask)

    def _post_physics_step(self):
        super()._post_physics_step()

        self.motion_global_anchor_pos_err = torch.norm(
            self.command.anchor_pos_w - self.command.robot_anchor_pos_w, dim=-1
        ).unsqueeze(dim=-1)
        self.motion_global_anchor_ori_err = math_utils.quat_error_magnitude(
            self.command.anchor_quat_w, self.command.robot_anchor_quat_w
        ).unsqueeze(dim=-1)
        self.motion_relative_body_pos_err = torch.norm(
            (self.command.body_pos_relative_w - self.command.robot_body_pos_w), dim=-1
        )
        self.motion_relative_body_ori_err = math_utils.quat_error_magnitude(
            self.command.body_quat_relative_w, self.command.robot_body_quat_w
        )
        self.motion_global_body_lin_vel_err = torch.norm(
            self.command.body_lin_vel_w["robot"] - self.command.robot_body_lin_vel_w, dim=-1
        )
        self.motion_global_body_ang_vel_err = torch.norm(
            self.command.body_ang_vel_w["robot"] - self.command.robot_body_ang_vel_w, dim=-1
        )

        # Object tracking errors
        object_relative_pos_errs = []
        object_global_rot_errs = []
        object_masks = []
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            for obj_name in self.scene_manager.movable_objects.keys():
                if obj_name in self.command.motion.root_pos_w:
                    frame_idx = self.command.time_steps
                    mask = self.command.motion.object_masks[obj_name][frame_idx]
                    object_masks.append(mask.float())

                    # Target
                    target_pos = self.command.motion.root_pos_w[obj_name][frame_idx] + self.terrain.env_origins
                    target_quat = self.command.motion.root_quat_w[obj_name][frame_idx]

                    # Current
                    current_pos, current_quat, _ = self.scene_manager.get_object_pose(obj_name)

                    # Relative Position Error
                    target_rel_pos = target_pos - self.command.anchor_pos_w
                    current_rel_pos = current_pos - self.command.robot_anchor_pos_w

                    pos_err = torch.norm(target_rel_pos - current_rel_pos, dim=-1) * mask.float()
                    object_relative_pos_errs.append(pos_err)

                    # Global Rotation Error
                    rot_err = math_utils.quat_error_magnitude(target_quat, current_quat) * mask.float()
                    object_global_rot_errs.append(rot_err)

        if len(object_relative_pos_errs) > 0:
            self.object_relative_pos_err = torch.stack(object_relative_pos_errs, dim=1)
            self.object_global_rot_err = torch.stack(object_global_rot_errs, dim=1)
            self.object_masks_tensor = torch.stack(object_masks, dim=1)
        else:
            self.object_relative_pos_err = torch.zeros((self.num_envs, 1), device=self.device)
            self.object_global_rot_err = torch.zeros((self.num_envs, 1), device=self.device)
            self.object_masks_tensor = torch.zeros((self.num_envs, 1), device=self.device)

        if self.cfg.adaptive_reward_params["enable"]:
            self._update_reward_sigma("motion_global_anchor_pos", self.motion_global_anchor_pos_err)
            self._update_reward_sigma("motion_global_anchor_ori", self.motion_global_anchor_ori_err)
            self._update_reward_sigma("motion_relative_body_pos", self.motion_relative_body_pos_err)
            self._update_reward_sigma("motion_relative_body_ori", self.motion_relative_body_ori_err)
            self._update_reward_sigma("motion_global_body_lin_vel", self.motion_global_body_lin_vel_err)
            self._update_reward_sigma("motion_global_body_ang_vel", self.motion_global_body_ang_vel_err)

            valid_mask = self.object_masks_tensor
            self._update_reward_sigma(
                "object_relative_pos",
                self.object_relative_pos_err.sum(dim=1, keepdim=True) / (valid_mask.sum(dim=1, keepdim=True) + 1e-6),
            )
            self._update_reward_sigma(
                "object_global_rot",
                self.object_global_rot_err.sum(dim=1, keepdim=True) / (valid_mask.sum(dim=1, keepdim=True) + 1e-6),
            )

        self.feet_contact_forces = self.contact_sensor.data.net_forces_w_history[:, :, self._contact_feet_ids]
        self.robot_feet_contact = torch.max(torch.norm(self.feet_contact_forces, dim=-1), dim=1)[0] > 1.0

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminate, time_out = super()._get_dones()

        if self.cfg.terminations is not None:
            anchor_pos_z_err = torch.abs(self.command.anchor_pos_w[:, -1] - self.command.robot_anchor_pos_w[:, -1])
            bad_anchor_pos_z_only = anchor_pos_z_err > self.cfg.terminations["anchor_pos_z"]

            # Anchor 3D position termination
            anchor_pos_err = torch.norm(self.command.anchor_pos_w - self.command.robot_anchor_pos_w, dim=-1)
            bad_anchor_pos = anchor_pos_err > self.cfg.terminations["anchor_pos"]

            motion_projected_gravity_b = math_utils.quat_apply_inverse(
                self.command.anchor_quat_w, self.robot.data.GRAVITY_VEC_W
            )
            robot_projected_gravity_b = math_utils.quat_apply_inverse(
                self.command.robot_anchor_quat_w, self.robot.data.GRAVITY_VEC_W
            )
            anchor_ori_err = torch.abs(motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2])
            bad_anchor_ori = anchor_ori_err > self.cfg.terminations["anchor_ori"]

            ee_body_pos_err = torch.abs(
                self.command.body_pos_relative_w[:, self._command_ee_ids, -1]
                - self.command.robot_body_pos_w[:, self._command_ee_ids, -1]
            )
            bad_ee_body_pos_z_only = torch.any(ee_body_pos_err > self.cfg.terminations["ee_body_pos_z"], dim=-1)

            # End effector 3D position termination
            ee_body_pos_3d_err = torch.norm(
                self.command.body_pos_relative_w[:, self._command_ee_ids, :]
                - self.command.robot_body_pos_w[:, self._command_ee_ids, :],
                dim=-1,
            )
            bad_ee_body_pos = torch.any(ee_body_pos_3d_err > self.cfg.terminations["ee_body_pos"], dim=-1)

            terminate |= bad_anchor_pos_z_only
            terminate |= bad_anchor_pos
            terminate |= bad_anchor_ori
            terminate |= bad_ee_body_pos_z_only
            terminate |= bad_ee_body_pos

            # Check object terminations
            if hasattr(self, "scene_manager") and self.scene_manager is not None:
                for obj_name in self.scene_manager.movable_objects.keys():
                    if obj_name in self.command.motion.root_pos_w:
                        frame_idx = self.command.time_steps

                        # Current state
                        current_pos, current_quat, mask = self.scene_manager.get_object_pose(obj_name)

                        # Target state
                        target_pos = self.command.motion.root_pos_w[obj_name][frame_idx] + self.terrain.env_origins
                        target_quat = self.command.motion.root_quat_w[obj_name][frame_idx]

                        # Position error
                        pos_err = torch.norm(target_pos - current_pos, dim=-1)
                        bad_obj_pos = (pos_err > self.cfg.terminations["object_pos"]) & mask

                        # Orientation error
                        rot_err = math_utils.quat_error_magnitude(target_quat, current_quat)
                        bad_obj_rot = (rot_err > self.cfg.terminations["object_rot"]) & mask

                        terminate |= bad_obj_pos
                        terminate |= bad_obj_rot

                        self._episode_terminations[f"{obj_name}_pos"] = bad_obj_pos
                        self._episode_terminations[f"{obj_name}_rot"] = bad_obj_rot

            # Logging terminations
            self._episode_terminations["anchor_pos_z"] = bad_anchor_pos_z_only
            self._episode_terminations["anchor_pos"] = bad_anchor_pos
            self._episode_terminations["anchor_ori"] = bad_anchor_ori
            self._episode_terminations["ee_body_pos_z"] = bad_ee_body_pos_z_only
            self._episode_terminations["ee_body_pos"] = bad_ee_body_pos

        # Suppress terminations during the safe window after reset
        safe_steps = int(self.cfg.safe_time_after_reset / self.step_dt)
        in_safe_window = self.episode_length_buf < safe_steps
        terminate = terminate & ~in_safe_window

        self._episode_terminations["time_out"] = time_out

        return terminate, time_out

    def _update_reward_sigma(self, name, err):
        smooth = self.cfg.adaptive_reward_params["reward_smooth_coef"]
        self.adaptive_reward_sigmas[name] = torch.clamp(
            self.adaptive_reward_sigmas[name] * (1 - smooth) + err.mean(0) * smooth,
            min=self.cfg.adaptive_reward_params["reward_sigma_range"][name][0],
            max=self.cfg.adaptive_reward_params["reward_sigma_range"][name][1],
        )
        self.adaptive_reward_errors[name] = err

    def _body_weighted_rbf_kernel(self, err, sigma):
        return torch.sum(math_utils.rbf_kernel(err, sigma) * self._body_weights, dim=-1)

    def _get_rewards(self) -> torch.Tensor:
        # motion tracking
        rew_motion_global_anchor_pos = math_utils.rbf_kernel(
            self.motion_global_anchor_pos_err, self.adaptive_reward_sigmas["motion_global_anchor_pos"]
        ).mean(dim=-1)
        rew_motion_global_anchor_ori = math_utils.rbf_kernel(
            self.motion_global_anchor_ori_err, self.adaptive_reward_sigmas["motion_global_anchor_ori"]
        ).mean(dim=-1)
        rew_motion_relative_body_pos = self._body_weighted_rbf_kernel(
            self.motion_relative_body_pos_err, self.adaptive_reward_sigmas["motion_relative_body_pos"]
        )
        rew_motion_relative_body_ori = self._body_weighted_rbf_kernel(
            self.motion_relative_body_ori_err, self.adaptive_reward_sigmas["motion_relative_body_ori"]
        )
        rew_motion_global_body_lin_vel = self._body_weighted_rbf_kernel(
            self.motion_global_body_lin_vel_err, self.adaptive_reward_sigmas["motion_global_body_lin_vel"]
        )
        rew_motion_global_body_ang_vel = self._body_weighted_rbf_kernel(
            self.motion_global_body_ang_vel_err, self.adaptive_reward_sigmas["motion_global_body_ang_vel"]
        )

        # Object rewards (average over active objects)
        rbf_pos = math_utils.rbf_kernel(
            self.object_relative_pos_err, self.adaptive_reward_sigmas["object_relative_pos"]
        )
        rbf_rot = math_utils.rbf_kernel(self.object_global_rot_err, self.adaptive_reward_sigmas["object_global_rot"])

        valid_mask = self.object_masks_tensor
        rew_object_relative_pos = (rbf_pos * valid_mask).sum(dim=1) / (valid_mask.sum(dim=1) + 1e-6)
        rew_object_global_rot = (rbf_rot * valid_mask).sum(dim=1) / (valid_mask.sum(dim=1) + 1e-6)

        # motion penalty
        rew_action_rate_l2 = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)
        out_of_limits = -(self.robot.data.joint_pos - self.robot.data.soft_joint_pos_limits[..., 0]).clip(max=0.0)
        out_of_limits += (self.robot.data.joint_pos - self.robot.data.soft_joint_pos_limits[..., 1]).clip(min=0.0)
        # Clamp out_of_limits to prevent extreme values from simulation instability (e.g., joint explosion)
        out_of_limits = out_of_limits.clamp(max=1.0)
        rew_joint_limit = torch.sum(out_of_limits, dim=1)
        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        is_contact = torch.max(torch.norm(net_contact_forces[:, :, self._noncontact_ids], dim=-1), dim=1)[0] > 1.0
        rew_undesired_contacts = torch.sum(is_contact, dim=1)

        # Logging rewards
        rewards = {k[4:]: v * self.step_dt for k, v in locals().items() if k.startswith("rew_")}
        rewards = {k: w * rewards[k] for k, w in self.cfg.rewards.items()}
        for key, value in rewards.items():
            if key not in self._episode_rewards:
                self._episode_rewards[key] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            self._episode_rewards[key] += value
        rewards = torch.stack([rewards[k] for k in self.cfg.rewards.keys()], dim=-1)
        return torch.sum(rewards, dim=-1)

    def _get_observations(self) -> OrderedDict[str, torch.Tensor]:
        observations = super()._get_observations()
        self.command.compute(self.step_dt)

        # Clean relative transform (no noise) - for value function
        motion_anchor_pos_b, motion_anchor_ori_b_quat = math_utils.subtract_frame_transforms(
            self.command.robot_anchor_pos_w,
            self.command.robot_anchor_quat_w,
            self.command.anchor_pos_w,
            self.command.anchor_quat_w,
        )
        motion_anchor_ori_b = math_utils.tan_norm_from_quat(motion_anchor_ori_b_quat)

        num_bodies = len(self.command.cfg.body_names)
        body_pos, body_ori = math_utils.subtract_frame_transforms(
            self.command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            self.command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            self.command.robot_body_pos_w,
            self.command.robot_body_quat_w,
        )
        body_pos = body_pos.view(self.num_envs, -1)
        body_ori = math_utils.matrix_from_quat(body_ori)
        body_ori = body_ori[..., :2].reshape(self.num_envs, -1)

        # Clean future observation (no noise) - for value function
        future = torch.cat(
            [
                motion_anchor_pos_b * float(self.cfg.use_mocap),
                motion_anchor_ori_b,
                self.command.joint_pos["robot"],
                self.command.joint_vel["robot"],
            ],
            dim=-1,
        )

        # Privileged future (clean, with body poses) - for value function
        priv_future = torch.cat(
            [
                motion_anchor_pos_b,
                motion_anchor_ori_b,
                self.command.joint_pos["robot"],
                self.command.joint_vel["robot"],
                body_pos,
                body_ori,
            ],
            dim=-1,
        )

        observations["future"] = future
        observations["priv_future"] = priv_future

        # Object future observations - target pose relative to robot anchor
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            for obj_name in self.scene_manager.movable_objects.keys():
                if obj_name in self.command.motion.root_pos_w:
                    frame_idx = self.command.time_steps
                    mask = self.command.motion.object_masks[obj_name][frame_idx]

                    # Target object pose (world frame)
                    target_pos_w = self.command.motion.root_pos_w[obj_name][frame_idx] + self.terrain.env_origins
                    target_quat_w = self.command.motion.root_quat_w[obj_name][frame_idx]

                    # Clean: relative to robot anchor (for value function)
                    obj_pos_b, obj_quat_b = math_utils.subtract_frame_transforms(
                        self.command.robot_anchor_pos_w,
                        self.command.robot_anchor_quat_w,
                        target_pos_w,
                        target_quat_w,
                    )
                    obj_ori_b = math_utils.tan_norm_from_quat(obj_quat_b)

                    # Object future: 3 pos + 6 tan-norm = 9 dims
                    obj_future = torch.cat([obj_pos_b, obj_ori_b], dim=-1)

                    # Privileged object future: pose + velocity (for value function)
                    target_lin_vel_w = self.command.motion.root_lin_vel_w[obj_name][frame_idx]
                    target_ang_vel_w = self.command.motion.root_ang_vel_w[obj_name][frame_idx]
                    # Transform velocities to robot anchor frame
                    obj_lin_vel_b = math_utils.quat_apply(
                        math_utils.quat_inv(self.command.robot_anchor_quat_w), target_lin_vel_w
                    )
                    obj_ang_vel_b = math_utils.quat_apply(
                        math_utils.quat_inv(self.command.robot_anchor_quat_w), target_ang_vel_w
                    )
                    obj_future_priv = torch.cat([obj_pos_b, obj_ori_b, obj_lin_vel_b, obj_ang_vel_b], dim=-1)

                    # Apply mask: zero out if object not present
                    mask_float = mask.unsqueeze(-1).float()
                    observations[f"{obj_name}_future"] = obj_future * mask_float
                    observations[f"{obj_name}_future_priv"] = obj_future_priv * mask_float

        # Add expert label for MoE networks (if num_experts is configured)
        if self.cfg.command.num_experts is not None or self.cfg.command.expert_mapping is not None:
            observations["expert_label"] = self.command.expert_label.unsqueeze(-1).float()

        return observations

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)
        self.command.reset(env_ids)

        # Logging episode info
        extras = dict()
        for key in self._episode_terminations.keys():
            extras["Episode_Termination/" + key] = torch.count_nonzero(self._episode_terminations[key][env_ids]).item()
        for key in self._episode_rewards.keys():
            episodic_sum_avg = torch.mean(self._episode_rewards[key][env_ids]).item()
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_rewards[key][env_ids] = 0.0
        for k, v in self.command.metrics.items():
            extras[f"Metrics/motion/{k}"] = v[env_ids].mean().item()
        if self.cfg.adaptive_reward_params["enable"]:
            for k in self.adaptive_reward_errors.keys():
                extras[f"Metrics/reward/sigma_{k}"] = self.adaptive_reward_sigmas[k].mean().item()
        self.extras["log"] = extras

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.command.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

                # Object visualizers
                self.object_visualizers = {}
                if hasattr(self.cfg, "object_visualizer_cfg") and self.cfg.object_visualizer_cfg is not None:
                    for obj_name in self.scene_manager.movable_objects.keys():
                        self.object_visualizers[obj_name] = VisualizationMarkers(
                            self.cfg.object_visualizer_cfg.replace(prim_path=f"/Visuals/Command/goal/{obj_name}")
                        )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.command.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

            if hasattr(self, "object_visualizers"):
                for vis in self.object_visualizers.values():
                    vis.set_visibility(True)

            # Enable scene manager visualization
            if hasattr(self, "scene_manager") and self.scene_manager is not None:
                self.scene_manager.set_debug_vis(True)

            # Enable observation manager visualization
            if hasattr(self, "observation_manager") and self.observation_manager is not None:
                self.observation_manager.set_debug_vis(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.command.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

                if hasattr(self, "object_visualizers"):
                    for vis in self.object_visualizers.values():
                        vis.set_visibility(False)

            # Disable scene manager visualization
            if hasattr(self, "scene_manager") and self.scene_manager is not None:
                self.scene_manager.set_debug_vis(False)

            # Disable observation manager visualization
            if hasattr(self, "observation_manager") and self.observation_manager is not None:
                self.observation_manager.set_debug_vis(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.current_anchor_visualizer.visualize(self.command.robot_anchor_pos_w, self.command.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.command.anchor_pos_w, self.command.anchor_quat_w)

        for i in range(len(self.command.cfg.body_names)):
            self.current_body_visualizers[i].visualize(
                self.command.robot_body_pos_w[:, i], self.command.robot_body_quat_w[:, i]
            )
            if self.cfg.use_mocap:
                self.goal_body_visualizers[i].visualize(
                    self.command.body_pos_w[self.cfg.command.asset_name][:, i],
                    self.command.body_quat_w[self.cfg.command.asset_name][:, i],
                )
            else:
                self.goal_body_visualizers[i].visualize(
                    self.command.body_pos_relative_w[:, i], self.command.body_quat_relative_w[:, i]
                )

        # Visualize objects
        if hasattr(self, "object_visualizers"):
            for obj_name, vis in self.object_visualizers.items():
                if obj_name in self.command.motion.root_pos_w:
                    frame_idx = self.command.time_steps

                    root_pos = self.command.motion.root_pos_w[obj_name][frame_idx] + self.terrain.env_origins
                    root_quat = self.command.motion.root_quat_w[obj_name][frame_idx]

                    # Apply mask: if mask is False, move to far away
                    mask = self.command.motion.object_masks[obj_name][frame_idx]
                    not_visible = ~mask
                    if torch.any(not_visible):
                        root_pos[not_visible] = torch.tensor([0.0, 0.0, -100.0], device=self.device)

                    vis.visualize(root_pos, root_quat)

        # Visualize scene manager (heightmap, etc.)
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            self.scene_manager.visualize()

        # Visualize observation manager features
        if hasattr(self, "observation_manager") and self.observation_manager is not None:
            self.observation_manager.visualize()
