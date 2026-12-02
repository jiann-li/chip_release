import os
import time
from collections import Counter

import numpy as np
import torch
import torch.distributed as dist
from rl_games.algos_torch import central_value, model_builder, torch_ext
from rl_games.common import common_losses
from rl_games.common.a2c_common import A2CBase, print_statistics, swap_and_flatten01
from torch import optim

from chip.learning.datasets import PPODataset
from chip.learning.experience import ExperienceBuffer
from chip.learning.lr_scheduler import CosineWarmupScheduler, LossCoefScheduler


class BatchPpoAgent(A2CBase):
    def __init__(self, base_name, params):
        super(BatchPpoAgent, self).__init__(base_name, params)

        if self.config.get("lr_schedule") == "cosine":
            self.scheduler = CosineWarmupScheduler(self.config)

        self.actor_coef = params["config"].get("actor_coef", 1.0)

        self.action_space = self.env_info["action_space"]
        self.actor_std = params["config"].get("std", None)
        obs_shape = self.obs_shape
        build_config = {
            "action_space": self.action_space,
            "input_shape": obs_shape,
            "num_seqs": self.num_actors * self.num_agents,
            "value_size": self.env_info.get("value_size", 1),
            "normalize_value": self.normalize_value,
            "normalize_input": self.normalize_input,
            "actor_std": self.actor_std,
        }
        if self.value_size > 1:
            self._reward_weight = self.env_info["reward_weight"].to(self.ppo_device)
        self.model = self.network.build(build_config)
        self.model.to(self.ppo_device)
        self.states = None
        self.init_rnn_from_model(self.model)
        self.amp_dtype = torch.bfloat16
        if self.mixed_precision:
            # Default AMP runs to BF16 without introducing new config keys.
            # BF16 does not require gradient scaling, so override any inherited
            # scaler to a disabled pass-through instance.
            self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.last_lr = float(self.last_lr)
        self.weight_decay = float(self.weight_decay)
        self.optimizer = optim.AdamW(self.model.parameters(), self.last_lr, weight_decay=self.weight_decay)

        if self.has_central_value:
            cv_config = {
                "state_shape": self.state_shape,
                "value_size": self.value_size,
                "ppo_device": self.ppo_device,
                "num_agents": self.num_agents,
                "horizon_length": self.horizon_length,
                "num_actors": self.num_actors,
                "action_space": self.action_space,
                "seq_length": self.seq_length,
                "normalize_value": self.normalize_value,
                "network": self.central_value_config["network"],
                "config": self.central_value_config,
                "writter": self.writer,
                "max_epochs": self.max_epochs,
                "multi_gpu": self.multi_gpu,
                "zero_rnn_on_done": self.zero_rnn_on_done,
            }
            self.central_value_net = central_value.CentralValueTrain(**cv_config).to(self.ppo_device)

        self.use_experimental_cv = self.config.get("use_experimental_cv", True)
        self.dataset = PPODataset(self.batch_size, self.minibatch_size, self.is_rnn, self.ppo_device, self.seq_length)
        if self.normalize_value:
            self.value_mean_std = (
                self.central_value_net.model.value_mean_std if self.has_central_value else self.model.value_mean_std
            )

        self.has_value_loss = self.use_experimental_cv or not self.has_central_value
        self.algo_observer.after_init(self)

        self.loss_coef_scheduler = LossCoefScheduler(self.config["loss_coef"], self.max_epochs)
        self.loss_coef = self.loss_coef_scheduler.get_coefs(0)

        pretrained_model_checkpoint = params["config"].get("pretrained_model_checkpoint", "")
        if pretrained_model_checkpoint != "":
            checkpoint = torch_ext.load_checkpoint(pretrained_model_checkpoint)
            self.model.load_pretrained_model_state_dict(checkpoint["model"])

        if "behavior_cloning" in params and params["behavior_cloning"]["enabled"]:
            teacher_params = params["behavior_cloning"]["teachers"]
            builder = model_builder.ModelBuilder()
            teacher_network = builder.load(teacher_params)
            obs_shape = self.obs_shape
            teacher_build_config = {
                "action_space": self.action_space,
                "input_shape": obs_shape,
                "num_seqs": self.num_actors * self.num_agents,
                "value_size": self.env_info.get("value_size", 1),
                "normalize_value": self.normalize_value,
                "normalize_input": self.normalize_input,
            }
            self.teacher_model = teacher_network.build(teacher_build_config)
            self.teacher_model.to(self.ppo_device)
            self.teacher_model.eval()
            if "checkpoint" in teacher_params:
                checkpoint = torch_ext.load_checkpoint(teacher_params["checkpoint"])
                self.teacher_model.load_state_dict(checkpoint["model"])
            self.bc_coef = params["config"]["bc_coef"]
            self.dagger_start_beta = params["config"].get("dagger_beta", 0.0)
            self.dagger_beta = self.dagger_start_beta
            self.dagger_decay = params["config"].get("dagger_decay", 1.0)
            self.dagger_min_beta = params["config"].get("dagger_min_beta", 0.0)
            self.dagger_schedule = params["config"].get("dagger_schedule", "exponential")
            self.dagger_hold_epochs = int(params["config"].get("dagger_hold_epochs", 0))
            self.dagger_decay_epochs = int(params["config"].get("dagger_decay_epochs", 0))
        else:
            self.teacher_model = None
            self.dagger_start_beta = 0.0
            self.dagger_beta = 0.0
            self.dagger_schedule = "exponential"
            self.dagger_hold_epochs = 0
            self.dagger_decay_epochs = 0

    def init_tensors(self):
        batch_size = self.num_agents * self.num_actors
        algo_info = {
            "num_actors": self.num_actors,
            "horizon_length": self.horizon_length,
            "has_central_value": self.has_central_value,
            "use_action_masks": self.use_action_masks,
        }
        self.experience_buffer = ExperienceBuffer(self.env_info, algo_info, self.ppo_device)

        # val_shape = (self.horizon_length, batch_size, self.value_size)
        current_rewards_shape = (batch_size, self.value_size)
        self.current_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.ppo_device)
        self.current_shaped_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.ppo_device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.float32, device=self.ppo_device)
        self.dones = torch.ones((batch_size,), dtype=torch.uint8, device=self.ppo_device)

        if self.is_rnn:
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states = [s.to(self.ppo_device) for s in self.rnn_states]

            total_agents = self.num_agents * self.num_actors
            num_seqs = self.horizon_length // self.seq_length
            assert (self.horizon_length * total_agents // self.num_minibatches) % self.seq_length == 0
            self.mb_rnn_states = [
                torch.zeros(
                    (num_seqs, s.size()[0], total_agents, s.size()[2]), dtype=torch.float32, device=self.ppo_device
                )
                for s in self.rnn_states
            ]

        self.update_list = ["actions", "neglogpacs", "values"]
        if self.use_action_masks:
            self.update_list += ["action_masks"]
        self.tensor_list = self.update_list + ["obses", "states", "dones"]

    def update_epoch(self):
        self.loss_coef = self.loss_coef_scheduler.get_coefs(self.epoch_num)
        self.epoch_num += 1
        if self.teacher_model is not None:
            if self.dagger_schedule == "linear":
                if self.epoch_num <= self.dagger_hold_epochs:
                    self.dagger_beta = self.dagger_start_beta
                elif self.dagger_decay_epochs <= 0:
                    self.dagger_beta = self.dagger_min_beta
                else:
                    decay_progress = min(
                        max((self.epoch_num - self.dagger_hold_epochs) / self.dagger_decay_epochs, 0.0), 1.0
                    )
                    self.dagger_beta = self.dagger_start_beta + (
                        self.dagger_min_beta - self.dagger_start_beta
                    ) * decay_progress
            elif self.dagger_beta > self.dagger_min_beta:
                self.dagger_beta *= self.dagger_decay
                self.dagger_beta = max(self.dagger_beta, self.dagger_min_beta)
        return self.epoch_num

    def get_masked_action_values(self, obs, action_masks):
        raise NotImplementedError

    def train_actor_critic(self, obs_dict, opt_step=None):
        self.set_train()
        self.calc_gradients(obs_dict)
        return self.train_result

    def prepare_dataset(self, batch_dict):
        obses = batch_dict["obses"]
        rnn_masks = batch_dict.get("rnn_masks", None)
        returns = batch_dict["returns"]
        dones = batch_dict["dones"]
        values = batch_dict["values"]
        actions = batch_dict["actions"]
        neglogpacs = batch_dict["neglogpacs"]
        rnn_states = batch_dict.get("rnn_states", None)
        # dist_params = batch_dict['dist_params']
        advantages = returns - values

        if self.normalize_value:
            self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()

        if self.value_size > 1:
            advantages = torch.sum(advantages * self._reward_weight, axis=1)
        else:
            advantages = torch.sum(advantages, axis=1)

        if self.normalize_advantage:
            if self.is_rnn:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages, mask=rnn_masks)
                else:
                    advantages = torch_ext.normalization_with_masks(advantages, rnn_masks)
            else:
                if self.normalize_rms_advantage:
                    advantages = self.advantage_mean_std(advantages)
                else:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_dict = {}
        dataset_dict["old_values"] = values
        dataset_dict["old_logp_actions"] = neglogpacs
        dataset_dict["advantages"] = advantages
        dataset_dict["returns"] = returns
        dataset_dict["actions"] = actions
        dataset_dict["obs"] = obses
        dataset_dict["dones"] = dones
        dataset_dict["rnn_states"] = rnn_states
        dataset_dict["rnn_masks"] = rnn_masks
        # dataset_dict['dist_params'] = dist_params

        if self.use_action_masks:
            dataset_dict["action_masks"] = batch_dict["action_masks"]

        self.dataset.update_values_dict(dataset_dict)

        if self.has_central_value:
            dataset_dict = {}
            dataset_dict["old_values"] = values
            dataset_dict["advantages"] = advantages
            dataset_dict["returns"] = returns
            dataset_dict["actions"] = actions
            dataset_dict["obs"] = batch_dict["states"]
            dataset_dict["dones"] = dones
            dataset_dict["rnn_masks"] = rnn_masks
            self.central_value_net.update_dataset(dataset_dict)

    def play_steps(self):
        update_list = self.update_list

        step_time = 0.0
        for n in range(self.horizon_length):
            if self.use_action_masks:
                masks = self.vec_env.get_action_masks()
                res_dict = self.get_masked_action_values(self.obs, masks)
            else:
                res_dict = self.get_action_values(self.obs)
            self.experience_buffer.update_data("obses", n, self.obs["obs"])

            for k in update_list:
                self.experience_buffer.update_data(k, n, res_dict[k])

            if self.has_central_value:
                self.experience_buffer.update_data("states", n, self.obs["states"])

            step_time_start = time.time()
            self.obs, rewards, self.dones, infos = self.env_step(res_dict["actions"])
            step_time_end = time.time()
            step_time += step_time_end - step_time_start
            shaped_rewards = self.rewards_shaper(rewards)
            if self.value_bootstrap and "time_outs" in infos:
                shaped_rewards += (
                    self.gamma * res_dict["values"] * self.cast_obs(infos["time_outs"]).unsqueeze(1).float()
                )

            self.experience_buffer.update_data("rewards", n, shaped_rewards)
            self.experience_buffer.update_data("dones", n, self.dones)

            self.current_rewards += rewards
            self.current_shaped_rewards += shaped_rewards
            self.current_lengths += 1
            all_done_indices = self.dones.nonzero(as_tuple=False)
            env_done_indices = all_done_indices[:: self.num_agents]

            self.game_rewards.update(self.current_rewards[env_done_indices])
            self.game_shaped_rewards.update(self.current_shaped_rewards[env_done_indices])
            self.game_lengths.update(self.current_lengths[env_done_indices])
            self.algo_observer.process_infos(infos, env_done_indices)

            not_dones = 1.0 - self.dones.float()

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_shaped_rewards = self.current_shaped_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        last_values = self.get_values(self.obs)

        mb_fdones = self.experience_buffer.tensor_dict["dones"].float()
        mb_values = self.experience_buffer.tensor_dict["values"]
        mb_rewards = self.experience_buffer.tensor_dict["rewards"]
        mb_advs = self.discount_values(last_values, mb_fdones, mb_values, mb_rewards)
        mb_returns = mb_advs + mb_values

        batch_dict = self.experience_buffer.get_transformed_list(swap_and_flatten01, self.tensor_list)
        batch_dict["returns"] = swap_and_flatten01(mb_returns)
        batch_dict["played_frames"] = self.batch_size
        batch_dict["step_time"] = step_time
        return batch_dict

    def discount_values(self, last_values, mb_fdones, mb_values, mb_rewards):
        lastgaelam = 0
        mb_advs = torch.zeros_like(mb_rewards)

        for t in reversed(range(self.horizon_length)):
            if t == self.horizon_length - 1:
                nextvalues = last_values
            else:
                nextvalues = mb_values[t + 1]
            nextnonterminal = 1.0 - mb_fdones[t]
            nextnonterminal = nextnonterminal.unsqueeze(1)

            delta = mb_rewards[t] + self.gamma * nextvalues * nextnonterminal - mb_values[t]
            mb_advs[t] = lastgaelam = delta + self.gamma * self.tau * nextnonterminal * lastgaelam
        return mb_advs

    def play_steps_rnn(self):
        raise NotImplementedError

    def get_action_values(self, obs):
        processed_obs = self._preproc_obs(obs["obs"])
        self.model.eval()
        input_dict = {"is_train": False, "prev_actions": None, "obs": processed_obs, "rnn_states": self.rnn_states}

        with torch.no_grad():
            res_dict = self.model(input_dict)
            if self.has_central_value:
                states = obs["states"]
                input_dict = {
                    "is_train": False,
                    "states": states,
                }
                value = self.get_central_value(input_dict)
                res_dict["values"] = value

            if self.teacher_model is not None and self.dagger_beta > 0:
                teacher_input = {
                    "is_train": False,
                    "prev_actions": None,
                    "obs": processed_obs,
                    "rnn_states": None,
                }
                teacher_res = self.teacher_model(teacher_input)
                teacher_actions = teacher_res["argmax_actions"]

                num_envs = teacher_actions.shape[0]
                dagger_mask = torch.rand(num_envs, device=self.ppo_device) < self.dagger_beta

                if dagger_mask.any():
                    res_dict["actions"][dagger_mask] = teacher_actions[dagger_mask]
        return res_dict

    def train_epoch(self):
        self.vec_env.set_train_info(self.frame, self)

        self.set_eval()
        play_time_start = time.time()
        with torch.no_grad():
            if self.is_rnn:
                batch_dict = self.play_steps_rnn()
            else:
                batch_dict = self.play_steps()

        play_time_end = time.time()
        update_time_start = time.time()

        self.set_train()
        self.curr_frames = batch_dict.pop("played_frames")
        self.prepare_dataset(batch_dict)
        self.algo_observer.after_steps()
        if self.has_central_value:
            self.train_central_value()

        a_losses = []
        c_losses = []
        entropies = []
        kls = []
        returns = []
        bc_losses = []
        other_losses = []

        for mini_ep in range(0, self.mini_epochs_num):
            ep_kls = []
            for i in range(len(self.dataset)):
                a_loss, c_loss, entropy, kl, last_lr, lr_mul, bc_loss, other_loss = self.train_actor_critic(
                    self.dataset[i]
                )
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                entropies.append(entropy)
                returns.append(torch.mean(self.dataset[i]["returns"]))
                bc_losses.append(bc_loss)
                other_losses.append(other_loss)
                if self.schedule_type == "legacy":
                    av_kls = kl
                    if self.multi_gpu:
                        dist.all_reduce(kl, op=dist.ReduceOp.SUM)
                        av_kls /= self.world_size
                    self.last_lr, self.entropy_coef = self.scheduler.update(
                        self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item()
                    )
                    self.update_lr(self.last_lr)
            av_kls = torch_ext.mean_list(ep_kls)
            if self.multi_gpu:
                dist.all_reduce(av_kls, op=dist.ReduceOp.SUM)
                av_kls /= self.world_size
            if self.schedule_type == "standard":
                self.last_lr, self.entropy_coef = self.scheduler.update(
                    self.last_lr, self.entropy_coef, self.epoch_num, 0, av_kls.item()
                )
                self.update_lr(self.last_lr)
            kls.append(av_kls)
            self.diagnostics.mini_epoch(self, mini_ep)
            if self.normalize_input:
                self.model.running_mean_std.eval()  # don't need to update statstics more than one miniepoch

        update_time_end = time.time()
        play_time = play_time_end - play_time_start
        update_time = update_time_end - update_time_start
        total_time = update_time_end - play_time_start

        return (
            batch_dict["step_time"],
            play_time,
            update_time,
            total_time,
            a_losses,
            c_losses,
            bc_losses,
            other_losses,
            entropies,
            returns,
            kls,
            last_lr,
            lr_mul,
        )

    def calc_gradients(self, input_dict):
        value_preds_batch = input_dict["old_values"]
        old_action_log_probs_batch = input_dict["old_logp_actions"]
        advantage = input_dict["advantages"]
        return_batch = input_dict["returns"]
        actions_batch = input_dict["actions"]
        obs_batch = input_dict["obs"]
        obs_batch = self._preproc_obs(obs_batch)
        # dist_params = input_dict['dist_params']

        lr_mul = 1.0
        curr_e_clip = self.e_clip

        batch_dict = {
            "is_train": True,
            "prev_actions": actions_batch,
            "obs": obs_batch,
        }

        rnn_masks = None
        if self.is_rnn:
            rnn_masks = input_dict["rnn_masks"]
            batch_dict["rnn_states"] = input_dict["rnn_states"]
            batch_dict["seq_length"] = self.seq_length

            if self.zero_rnn_on_done:
                batch_dict["dones"] = input_dict["dones"]

        if self.teacher_model:
            teacher_batch_dict = {
                "is_train": False,
                "prev_actions": None,
                "obs": obs_batch,
            }
            with torch.no_grad():
                teacher_res_dict = self.teacher_model(teacher_batch_dict)

        with torch.amp.autocast("cuda", enabled=self.mixed_precision, dtype=self.amp_dtype):
            res_dict = self.model(batch_dict)
            action_log_probs = res_dict["prev_neglogp"]
            values = res_dict["values"]
            entropy = res_dict["entropy"]
            loss_dict = res_dict["loss_dict"]
            with torch.no_grad():
                ratio = torch.exp(old_action_log_probs_batch - action_log_probs)
                clip_events = (torch.abs(ratio - 1.0) > curr_e_clip).float()
                if rnn_masks is not None:
                    if clip_events.dim() < rnn_masks.dim():
                        clip_events = clip_events.unsqueeze(-1)
                    clip_frac = (clip_events * rnn_masks).sum() / rnn_masks.numel()
                else:
                    clip_frac = clip_events.mean()
                loss_dict["clip_frac"] = clip_frac.detach()
            a_loss = self.actor_loss_func(
                old_action_log_probs_batch, action_log_probs, advantage, self.ppo, curr_e_clip
            )

            if self.has_value_loss:
                c_loss = common_losses.critic_loss(
                    self.model, value_preds_batch, values, curr_e_clip, return_batch, self.clip_value
                )
            else:
                c_loss = torch.zeros_like(a_loss)

            if self.teacher_model:
                bc_loss = (
                    torch.mean(res_dict["action_dist"].kl_divergence(teacher_res_dict["action_dist"]), dim=-1)
                    * self.bc_coef
                )
            else:
                bc_loss = torch.zeros_like(c_loss)

            losses, _ = torch_ext.apply_masks(
                [a_loss.unsqueeze(1), c_loss, entropy.unsqueeze(1), bc_loss.unsqueeze(1)], rnn_masks
            )
            a_loss, c_loss, entropy, bc_loss = losses[0], losses[1], losses[2], losses[3]

            other_loss = torch.zeros_like(a_loss)
            for loss_name, loss_coef in self.loss_coef.items():
                other_loss += loss_dict[loss_name] * loss_coef
                # Feed observed value to adaptive scheduler (no-op for non-adaptive)
                observed_value = torch.as_tensor(loss_dict[loss_name], device=self.ppo_device, dtype=torch.float32)
                observed_value = observed_value.mean()
                if self.multi_gpu:
                    dist.all_reduce(observed_value, op=dist.ReduceOp.SUM)
                    observed_value /= self.world_size
                self.loss_coef_scheduler.update(loss_name, observed_value.item())
            loss = (
                a_loss * self.actor_coef
                + 0.5 * c_loss * self.critic_coef
                - entropy * self.entropy_coef
                + bc_loss
                + other_loss
            )

            if self.multi_gpu:
                self.optimizer.zero_grad()
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        self.trancate_gradients_and_step()

        with torch.no_grad():
            kl_dist = 0.5 * ((old_action_log_probs_batch - action_log_probs) ** 2)
            if rnn_masks is not None:
                kl_dist = (kl_dist * rnn_masks).sum() / rnn_masks.numel()  # / sum_mask
            else:
                kl_dist = kl_dist.mean()

        self.diagnostics.mini_batch(
            self,
            {
                "values": value_preds_batch,
                "returns": return_batch,
                "new_neglogp": action_log_probs,
                "old_neglogp": old_action_log_probs_batch,
                "masks": rnn_masks,
            },
            curr_e_clip,
            0,
        )

        self.train_result = (a_loss, c_loss, entropy, kl_dist, self.last_lr, lr_mul, bc_loss, loss_dict)

    def env_reset(self):
        obs, info = self.vec_env.reset()
        obs = self.obs_to_tensors(obs)
        return obs

    def train(self):
        self.init_tensors()
        self.mean_rewards = self.last_mean_rewards = -100500
        # start_time = time.time()
        total_time = 0
        # rep_count = 0
        self.obs = self.env_reset()
        self.curr_frames = self.batch_size_envs

        if self.multi_gpu:
            print("====================broadcasting parameters")
            model_params = [self.model.state_dict()]
            dist.broadcast_object_list(model_params, 0)
            self.model.load_state_dict(model_params[0])

        while True:
            epoch_num = self.update_epoch()
            (
                step_time,
                play_time,
                update_time,
                sum_time,
                a_losses,
                c_losses,
                bc_losses,
                other_losses,
                entropies,
                returns,
                kls,
                last_lr,
                lr_mul,
            ) = self.train_epoch()
            total_time += sum_time
            frame = self.frame // self.num_agents

            # cleaning memory to optimize space
            self.dataset.update_values_dict(None)
            should_exit = False

            if self.global_rank == 0:
                self.diagnostics.epoch(self, current_epoch=epoch_num)
                # do we need scaled_time?
                scaled_time = self.num_agents * sum_time
                scaled_play_time = self.num_agents * play_time
                curr_frames = self.curr_frames * self.world_size if self.multi_gpu else self.curr_frames
                self.frame += curr_frames

                print_statistics(
                    self.print_stats,
                    curr_frames,
                    step_time,
                    scaled_play_time,
                    scaled_time,
                    epoch_num,
                    self.max_epochs,
                    frame,
                    self.max_frames,
                )

                self.write_statics(
                    total_time,
                    epoch_num,
                    step_time,
                    play_time,
                    update_time,
                    a_losses,
                    c_losses,
                    entropies,
                    bc_losses,
                    kls,
                    last_lr,
                    lr_mul,
                    frame,
                    scaled_time,
                    scaled_play_time,
                    curr_frames,
                )
                other_losses_sum = Counter({})
                for loss in other_losses:
                    other_losses_sum.update(Counter(loss))

                for k, v in other_losses_sum.items():
                    self.writer.add_scalar("losses/" + k, (v / len(other_losses)).item(), epoch_num)

                self.writer.add_scalar("losses/return", torch_ext.mean_list(returns).item(), epoch_num)

                if self.game_rewards.current_size > 0:
                    mean_rewards = self.game_rewards.get_mean()
                    mean_shaped_rewards = self.game_shaped_rewards.get_mean()
                    mean_lengths = self.game_lengths.get_mean()
                    self.mean_rewards = mean_rewards[0]

                    self.writer.add_scalar("Episode_Score/lengths", mean_lengths, epoch_num)
                    for i in range(self.value_size):
                        rewards_name = "" if self.value_size == 1 else "/{0}".format(i)
                        self.writer.add_scalar("Episode_Score/rewards" + rewards_name, mean_rewards[i], epoch_num)
                        self.writer.add_scalar(
                            "Episode_Score/shaped_rewards" + rewards_name, mean_shaped_rewards[i], epoch_num
                        )
                    if self.value_size > 1:
                        self.writer.add_scalar(
                            "Episode_Score/rewards/sum",
                            np.sum(mean_rewards * self._reward_weight.cpu().numpy()),
                            epoch_num,
                        )
                        self.writer.add_scalar(
                            "Episode_Score/shaped_rewards/sum",
                            np.sum(mean_shaped_rewards * self._reward_weight.cpu().numpy()),
                            epoch_num,
                        )

                    if self.has_self_play_config:
                        self.self_play_manager.update(self)

                    checkpoint_name = time.strftime("%Y%m%d%H%M%S", time.localtime()) + "_ep_" + str(epoch_num)

                    if self.save_freq > 0:
                        if epoch_num % self.save_freq == 0:
                            self.save(os.path.join(self.nn_dir, checkpoint_name))
                            self.save(os.path.join(self.nn_dir, self.config["name"] + "@last"))

                    if mean_rewards[0] > self.last_mean_rewards and epoch_num >= self.save_best_after:
                        print("saving next best rewards: ", mean_rewards)
                        self.last_mean_rewards = mean_rewards[0]
                        self.save(os.path.join(self.nn_dir, self.config["name"] + "@best"))

                        if "score_to_win" in self.config:
                            if self.last_mean_rewards > self.config["score_to_win"]:
                                print("Maximum reward achieved. Network won!")
                                self.save(os.path.join(self.nn_dir, checkpoint_name))
                                should_exit = True

                if epoch_num >= self.max_epochs and self.max_epochs != -1:
                    if self.game_rewards.current_size == 0:
                        print("WARNING: Max epochs reached before any env terminated at least once")
                        mean_rewards = -np.inf

                    self.save(
                        os.path.join(
                            self.nn_dir,
                            "last_"
                            + self.config["name"]
                            + "_ep_"
                            + str(epoch_num)
                            + "_rew_"
                            + str(mean_rewards).replace("[", "_").replace("]", "_"),
                        )
                    )
                    print("MAX EPOCHS NUM!")
                    should_exit = True

                if self.frame >= self.max_frames and self.max_frames != -1:
                    if self.game_rewards.current_size == 0:
                        print("WARNING: Max frames reached before any env terminated at least once")
                        mean_rewards = -np.inf

                    self.save(
                        os.path.join(
                            self.nn_dir,
                            "last_"
                            + self.config["name"]
                            + "_frame_"
                            + str(self.frame)
                            + "_rew_"
                            + str(mean_rewards).replace("[", "_").replace("]", "_"),
                        )
                    )
                    print("MAX FRAMES NUM!")
                    should_exit = True

            if self.multi_gpu:
                should_exit_t = torch.tensor(should_exit, device=self.device).float()
                dist.broadcast(should_exit_t, 0)
                should_exit = should_exit_t.float().item()
            if should_exit:
                return self.last_mean_rewards, epoch_num

    def save(self, fn):
        state = self.get_full_state_weights()
        loss_coef_state = self.loss_coef_scheduler.state_dict()
        if loss_coef_state:
            state["loss_coef_scheduler"] = loss_coef_state
        torch_ext.save_checkpoint(fn, state)

    def restore(self, fn, set_epoch=True):
        checkpoint = torch_ext.load_checkpoint(fn)
        self.set_full_state_weights(checkpoint, set_epoch=set_epoch)
        if "loss_coef_scheduler" in checkpoint:
            self.loss_coef_scheduler.load_state_dict(checkpoint["loss_coef_scheduler"])
        if self.actor_std:
            self.model.a2c_network.std.data[:] = self.actor_std

    def write_statics(
        self,
        total_time,
        epoch_num,
        step_time,
        play_time,
        update_time,
        a_losses,
        c_losses,
        entropies,
        bc_losses,
        kls,
        last_lr,
        lr_mul,
        frame,
        scaled_time,
        scaled_play_time,
        curr_frames,
    ):
        self.diagnostics.send_info(self.writer)
        self.writer.add_scalar("performance/step_inference_rl_update_fps", curr_frames / scaled_time, epoch_num)
        self.writer.add_scalar("performance/step_inference_fps", curr_frames / scaled_play_time, epoch_num)
        self.writer.add_scalar("performance/step_fps", curr_frames / step_time, epoch_num)
        self.writer.add_scalar("performance/rl_update_time", update_time, epoch_num)
        self.writer.add_scalar("performance/step_inference_time", play_time, epoch_num)
        self.writer.add_scalar("performance/step_time", step_time, epoch_num)
        self.writer.add_scalar("losses/a_loss", torch_ext.mean_list(a_losses).item(), epoch_num)
        self.writer.add_scalar("losses/c_loss", torch_ext.mean_list(c_losses).item(), epoch_num)
        self.writer.add_scalar("losses/bc_loss", torch_ext.mean_list(bc_losses).item(), epoch_num)
        self.writer.add_scalar("losses/entropy", torch_ext.mean_list(entropies).item(), epoch_num)
        self.writer.add_scalar("info/last_lr", last_lr * lr_mul, epoch_num)
        self.writer.add_scalar("info/lr_mul", lr_mul, epoch_num)
        self.writer.add_scalar("info/e_clip", self.e_clip * lr_mul, epoch_num)
        self.writer.add_scalar("info/kl", torch_ext.mean_list(kls).item(), epoch_num)
        self.writer.add_scalar("info/dagger_beta", self.dagger_beta, epoch_num)
        for coef_name, coef_val in self.loss_coef.items():
            self.writer.add_scalar(f"info/loss_coef/{coef_name}", coef_val, epoch_num)
        scheduler_stats = self.loss_coef_scheduler.get_stats()
        for loss_name, stats in scheduler_stats.items():
            for stat_name, stat_val in stats.items():
                if stat_val is not None:
                    self.writer.add_scalar(f"info/loss_coef_scheduler/{loss_name}/{stat_name}", stat_val, epoch_num)
        self.writer.add_scalar("info/epochs", epoch_num, epoch_num)
        self.algo_observer.after_print_stats(epoch_num, epoch_num, total_time)
