import torch
from rl_games.algos_torch import torch_ext
from rl_games.common import common_losses
from rl_games.algos_torch import model_builder

from chip.learning.batch_ppo_agent import BatchPpoAgent
from chip.learning.distributions import DiagGaussianDistribution


class bc_model_builder(model_builder.ModelBuilder):
    def __init__(self):
        super().__init__()

    def load(self, params, model_name):
        name = params[model_name]["name"]
        network = self.network_builder.load(params[model_name.replace("model", "network")])
        model = self.model_factory.create(name, network=network)
        return model


class BatchDaggerAgent(BatchPpoAgent):
    def __init__(self, base_name, params):
        super().__init__(base_name, params)
        self.oracle_model_num = sum(1 for key in params.keys() if "oracle_model" in str(key))
        self.oracle_model_list = []
        for j in range(self.oracle_model_num):
            builder = bc_model_builder()
            model_name = "oracle_model{}".format(j)
            oracle_network = builder.load(params, model_name)
            build_config = {
                "action_space": self.env_info["action_space"],
                "input_shape": self.obs_shape,
                "num_seqs": self.num_actors * self.num_agents,
                "value_size": self.env_info.get("value_size", 1),
                "normalize_value": self.normalize_value,
                "normalize_input": self.normalize_input,
            }
            oracle_model = oracle_network.build(build_config)
            oracle_model.to(self.ppo_device)
            oracle_model.eval()
            oracle_model_checkpoint = params["config"].get("oracle_model_checkpoint{}".format(j), "")
            if oracle_model_checkpoint != "":
                checkpoint = torch_ext.load_checkpoint(oracle_model_checkpoint)
                oracle_model.load_pretrained_model_state_dict(checkpoint["model"])
            self.oracle_model_list.append({"model": oracle_model, "label": params[model_name]["label"]})
        self.oracle_mat = torch.zeros((self.oracle_model_num, self.env_info["observation_space"]["label"].shape[0])).to(
            self.device
        )
        for j in range(self.oracle_model_num):
            for label in self.oracle_model_list[j]["label"]:
                self.oracle_mat[j, label] = 1
        self.oracle_ratio = 1.0
        self.oracle_index = torch.ones(self.vec_env.env.env.num_envs, device=self.ppo_device, dtype=bool)
        self.oracle_ratio_final_step = int(params["config"].get("bc_final_step", 2000))
        self.oracle_ratio_update_step = int(params["config"].get("bc_update_step", 1.0) / self.horizon_length)
        self.bc_coef = params["config"].get("bc_coef", 1.0)
        self.initial_params = {name: param.clone() for name, param in self.model.named_parameters()}
        if params["config"].get("load_oracle_for_decoder", False):
            oracle_model_checkpoint = params["config"].get("oracle_model_checkpoint0", "")
            if oracle_model_checkpoint != "":
                checkpoint = torch_ext.load_checkpoint(oracle_model_checkpoint)
                self.model.load_pretrained_model_state_dict_decoder_prioronly(checkpoint["model"])
        if params["config"].get("fix_decoder", False):
            for param in self.model.a2c_network.pi_net.decoder.parameters():
                param.requires_grad = False
        if params["config"].get("fix_prior", False):
            for param in self.model.a2c_network.pi_net.encoder.prior.parameters():
                param.requires_grad = False
        self.use_bc_rl = params["config"].get("use_bc_rl", False)
        self.bc_coef_decrease_step = params["config"].get("bc_coef_decrease_step", 5000)
        self.bc_coef_ratio = 1.0
        # self.initial_params = {name: param.clone() for name, param in self.model.named_parameters()}

    # only use to show if the oracle action is correct
    # def get_action_values(self, obs):
    #     processed_obs = self._preproc_obs(obs["obs"])
    #     self.model.eval()
    #     input_dict = {
    #         "is_train": False,
    #         "prev_actions": None,
    #         "obs": processed_obs,
    #         "rnn_states": self.rnn_states,
    #         "is_oracle": False,
    #         "no_value": True,
    #     }
    #     oracle_input_dict = {
    #         "is_train": False,
    #         "prev_actions": None,
    #         "obs": processed_obs,
    #         "rnn_states": self.rnn_states,
    #         "is_oracle": True,
    #         "no_value": True,
    #     }
    #     with torch.no_grad():
    #         res_dict = self.model(input_dict)
    #         if self.oracle_model_num == 1:
    #             oracle_action = self.oracle_model_list[0]["model"](oracle_input_dict).mode()
    #         else:
    #             oracle_action = torch.zeros_like(res_dict["actions"])
    #             labels = obs["obs"]["label"]
    #             oracle_masks = torch.matmul(labels.float(), self.oracle_mat.T).bool().T
    #             for j in range(self.oracle_model_num):
    #                 oracle_action[oracle_masks[j]] = self.oracle_model_list[j]["model"](oracle_input_dict).mode()[
    #                     oracle_masks[j]
    #                 ]
    #         if self.has_central_value:
    #             states = obs["states"]
    #             input_dict = {
    #                 "is_train": False,
    #                 "states": states,
    #             }
    #             value = self.get_central_value(input_dict)
    #             res_dict["values"] = value
    #         res_dict["actions"] = res_dict["argmax_actions"]
    #         res_dict["actions"][self.oracle_index] = oracle_action[self.oracle_index]
    #     return res_dict

    def calc_gradients(self, input_dict):
        value_preds_batch = input_dict["old_values"]
        old_action_log_probs_batch = input_dict["old_logp_actions"]
        advantage = input_dict["advantages"]
        return_batch = input_dict["returns"]
        actions_batch = input_dict["actions"]
        obs_batch = input_dict["obs"]
        obs_batch = self._preproc_obs(obs_batch)

        lr_mul = 1.0
        curr_e_clip = self.e_clip
        self.bc_coef_ratio = max(1.0 - float(self.epoch_num / self.bc_coef_decrease_step), 0.0)

        batch_dict = {
            "is_train": True,
            "prev_actions": actions_batch,
            "obs": obs_batch,
            "no_value": not self.use_bc_rl,
        }
        oracle_batch_dict = {
            "is_train": False,
            "prev_actions": actions_batch,
            "obs": obs_batch,
            "no_value": True,
            "is_oracle": True,
        }
        rnn_masks = None
        if self.is_rnn:
            rnn_masks = input_dict["rnn_masks"]
            batch_dict["rnn_states"] = input_dict["rnn_states"]
            batch_dict["seq_length"] = self.seq_length

            if self.zero_rnn_on_done:
                batch_dict["dones"] = input_dict["dones"]

        with torch.amp.autocast("cuda", enabled=self.mixed_precision, dtype=self.amp_dtype):
            res_dict = self.model(batch_dict)
            action_log_probs = res_dict["prev_neglogp"]
            values = res_dict["values"]
            with torch.no_grad():
                ratio = torch.exp(old_action_log_probs_batch - action_log_probs)
                clip_events = (torch.abs(ratio - 1.0) > curr_e_clip).float()
                if rnn_masks is not None:
                    if clip_events.dim() < rnn_masks.dim():
                        clip_events = clip_events.unsqueeze(-1)
                    clip_frac = (clip_events * rnn_masks).sum() / rnn_masks.numel()
                else:
                    clip_frac = clip_events.mean()
            if not self.use_bc_rl or self.bc_coef * self.bc_coef_ratio > 0:
                if self.oracle_model_num == 1:
                    oracle_action = self.oracle_model_list[0]["model"](oracle_batch_dict)
                else:
                    oracle_action_mu = torch.zeros_like(res_dict["action_dist"].mode())
                    oracle_action_logstd = torch.zeros_like(oracle_action_mu)
                    labels = oracle_batch_dict["obs"]["label"]
                    oracle_masks = torch.matmul(labels.float(), self.oracle_mat.T).bool().T
                    for j in range(self.oracle_model_num):
                        oracle_dist = self.oracle_model_list[j]["model"](oracle_batch_dict)
                        oracle_action_mu[oracle_masks[j]] = oracle_dist.mode()[oracle_masks[j]]
                        oracle_action_logstd[oracle_masks[j]] = oracle_dist.distribution.scale.log()[oracle_masks[j]]
                    oracle_action = DiagGaussianDistribution(oracle_action_mu, oracle_action_logstd)
                # bc_loss = ((res_dict["action_dist"].mode() - oracle_action.detach()).square()).sum(dim=-1)
                # bc_loss = res_dict["action_dist"].neg_log_prob(oracle_action.detach())
                bc_loss = res_dict["action_dist"].kl_divergence(oracle_action)
            else:
                bc_loss = torch.zeros_like(obs_batch["prop"][:, 0])
            entropy = res_dict["entropy"]
            loss_dict = res_dict["loss_dict"]
            loss_dict["clip_frac"] = clip_frac.detach()
            other_loss = torch.zeros(1, device=self.device)
            a_loss = torch.zeros(1, device=self.device)
            c_loss = torch.zeros(1, device=self.device)
            for loss_name, loss_coef in self.loss_coef.items():
                other_loss += loss_dict[loss_name] * loss_coef
            if self.use_bc_rl:
                a_loss = self.actor_loss_func(
                    old_action_log_probs_batch, action_log_probs, advantage, self.ppo, curr_e_clip
                )

                if self.has_value_loss:
                    c_loss = common_losses.critic_loss(
                        self.model, value_preds_batch, values, curr_e_clip, return_batch, self.clip_value
                    )
                else:
                    c_loss = torch.zeros_like(a_loss)
                losses, _ = torch_ext.apply_masks(
                    [a_loss.unsqueeze(1), c_loss, bc_loss.unsqueeze(1), entropy.unsqueeze(1)], rnn_masks
                )
                a_loss, c_loss, bc_loss, entropy = losses[0], losses[1], losses[2], losses[3]
                loss = (
                    bc_loss * self.bc_coef * self.bc_coef_ratio
                    + a_loss * self.actor_coef
                    + 0.5 * c_loss * self.critic_coef
                    - entropy * self.entropy_coef
                    + other_loss
                )
            else:
                losses, _ = torch_ext.apply_masks([bc_loss.unsqueeze(1), entropy.unsqueeze(1)], rnn_masks)
                bc_loss, entropy = losses[0], losses[1]
                loss = bc_loss * self.bc_coef - entropy * self.entropy_coef + other_loss

            if self.multi_gpu:
                self.optimizer.zero_grad()
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        self.trancate_gradients_and_step()
        loss_dict["bc_loss"] = bc_loss
        self.train_result = (a_loss, c_loss, entropy, None, self.last_lr, lr_mul, loss_dict)
        # for name, param in self.model.named_parameters():
        #     if not torch.equal(self.initial_params[name], param):
        #         print(f"参数 {name} 已更新")
        #     else:
        #         print(f"参数 {name} 未更新")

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
        last_lr,
        lr_mul,
        frame,
        scaled_time,
        scaled_play_time,
        curr_frames,
    ):
        self.writer.add_scalar("performance/step_inference_rl_update_fps", curr_frames / scaled_time, frame)
        self.writer.add_scalar("performance/step_inference_fps", curr_frames / scaled_play_time, frame)
        self.writer.add_scalar("performance/step_fps", curr_frames / step_time, frame)
        self.writer.add_scalar("performance/rl_update_time", update_time, frame)
        self.writer.add_scalar("performance/step_inference_time", play_time, frame)
        self.writer.add_scalar("performance/step_time", step_time, frame)
        self.writer.add_scalar("losses/a_loss", torch_ext.mean_list(a_losses).item(), frame)
        self.writer.add_scalar("losses/c_loss", torch_ext.mean_list(c_losses).item(), frame)

        self.writer.add_scalar("losses/entropy", torch_ext.mean_list(entropies).item(), frame)
        self.writer.add_scalar("info/last_lr", last_lr * lr_mul, frame)
        self.writer.add_scalar("info/lr_mul", lr_mul, frame)
        self.writer.add_scalar("info/e_clip", self.e_clip * lr_mul, frame)
        self.writer.add_scalar("info/epochs", epoch_num, frame)
        self.writer.add_scalar("info/oracle_ratio", self.oracle_ratio, frame)
        self.writer.add_scalar("info/bc_coef", self.bc_coef_ratio * self.bc_coef, frame)
        self.algo_observer.after_print_stats(frame, epoch_num, total_time)

    def train_epoch(self):
        if self.epoch_num % self.oracle_ratio_update_step == 0:
            self.oracle_ratio = max(0.0, 1.0 - self.epoch_num / self.oracle_ratio_final_step)
            random_num = torch.rand(self.vec_env.env.env.num_envs, device=self.ppo_device)
            self.oracle_index = random_num < self.oracle_ratio
        return super().train_epoch()
