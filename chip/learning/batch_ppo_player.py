import os
import time

import numpy as np
import torch
from rl_games.algos_torch import model_builder, torch_ext
from rl_games.algos_torch.players import BasePlayer
from rl_games.common.tr_helpers import unsqueeze_obs


def safe_load(filename):
    return torch_ext.safe_filesystem_op(torch.load, filename, weights_only=False)


torch_ext.safe_load = safe_load


class BatchPpoPlayer(BasePlayer):
    def __init__(self, params):
        super(BatchPpoPlayer, self).__init__(params)
        self.network = self.config["network"]

        self.action_space = self.env_info["action_space"]
        self.mask = [False]

        self.normalize_input = self.config["normalize_input"]
        self.normalize_value = self.config.get("normalize_value", False)

        obs_shape = self.obs_shape
        config = {
            "action_space": self.action_space,
            "input_shape": obs_shape,
            "num_seqs": self.num_agents,
            "value_size": self.env_info.get("value_size", 1),
            "normalize_value": self.normalize_value,
            "normalize_input": self.normalize_input,
        }
        if self.value_size > 1:
            self._reward_weight = self.env.reward_weight.to(self.device)
        self.model = self.network.build(config)
        pretrained_model_checkpoint = params["config"].get("pretrained_model_checkpoint", "")
        if pretrained_model_checkpoint != "":
            checkpoint = torch_ext.load_checkpoint(pretrained_model_checkpoint)
            self.model.load_pretrained_model_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()
        self.is_rnn = self.model.is_rnn()

    def run(self):
        n_games = self.games_num
        render = self.render_env
        n_game_life = self.n_game_life
        is_deterministic = self.is_deterministic
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        n_games = n_games * n_game_life
        games_played = 0
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None

        # op_agent = getattr(self.env, "create_agent", None)
        # if op_agent:
        #     agent_inited = True

        if has_masks_func:
            has_masks = self.env.has_action_mask()

        self.wait_for_checkpoint()

        need_init_rnn = self.is_rnn
        stop_requested = False
        for _ in range(n_games):
            if games_played >= n_games or stop_requested:
                break

            obses = self.env_reset()
            batch_size = 1
            batch_size = self.get_batch_size(obses, batch_size)

            if need_init_rnn:
                self.init_rnn()
                need_init_rnn = False

            cr = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            steps = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

            print_game_res = False

            for _ in range(self.max_steps):
                if has_masks:
                    masks = self.env.get_action_mask()
                    action = self.get_masked_action(obses, masks, is_deterministic)
                else:
                    action = self.get_action(obses, is_deterministic)

                obses, r, done, info = self.env_step(self.env, action)
                cr += r
                steps += 1

                self._post_step(info)
                if isinstance(info, dict):
                    stop_requested |= bool(info.get("tracking_eval_done", False))
                    stop_requested |= bool(info.get("eval_done", False))

                if render:
                    self.env.render(mode="human")
                    time.sleep(self.render_sleep)

                all_done_indices = done.nonzero(as_tuple=False)
                done_indices = all_done_indices[:: self.num_agents]
                done_count = len(done_indices)
                games_played += done_count

                if done_count > 0:
                    if self.is_rnn:
                        for s in self.states:
                            s[:, all_done_indices, :] = s[:, all_done_indices, :] * 0.0

                    cur_rewards = cr[done_indices].sum().item()
                    cur_steps = steps[done_indices].sum().item()

                    cr = cr * (1.0 - done.float())
                    steps = steps * (1.0 - done.float())
                    sum_rewards += cur_rewards
                    sum_steps += cur_steps

                    game_res = 0.0
                    if isinstance(info, dict):
                        if "battle_won" in info:
                            print_game_res = True
                            game_res = info.get("battle_won", 0.5)
                        if "scores" in info:
                            print_game_res = True
                            game_res = info.get("scores", 0.5)

                    if self.print_stats:
                        cur_rewards_done = cur_rewards / done_count
                        cur_steps_done = cur_steps / done_count
                        if print_game_res:
                            print(f"reward: {cur_rewards_done:.2f} steps: {cur_steps_done:.1f} w: {game_res}")
                        else:
                            print(f"reward: {cur_rewards_done:.2f} steps: {cur_steps_done:.1f}")

                    sum_game_res += game_res
                    if batch_size // self.num_agents == 1 or games_played >= n_games or stop_requested:
                        break

                if stop_requested:
                    break

        print(sum_rewards)
        if print_game_res:
            print(
                "av reward:",
                sum_rewards / games_played * n_game_life,
                "av steps:",
                sum_steps / games_played * n_game_life,
                "winrate:",
                sum_game_res / games_played * n_game_life,
            )
        else:
            print(
                "av reward:",
                sum_rewards / games_played * n_game_life,
                "av steps:",
                sum_steps / games_played * n_game_life,
            )

    def env_reset(self):
        obs, info = self.env.reset()
        return self.obs_to_torch(obs)

    def _post_step(self, info):
        return

    def env_step(self, env, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
        obs, rewards, dones, infos = env.step(actions)
        if hasattr(obs, "dtype") and obs.dtype == np.float64:
            obs = np.float32(obs)
        if self.value_size > 1:
            rewards = torch.sum(rewards * self._reward_weight, dim=-1)
        if self.is_tensor_obses:
            return self.obs_to_torch(obs), rewards.to(self.device), dones.to(self.device), infos
        else:
            if np.isscalar(dones):
                rewards = np.expand_dims(np.asarray(rewards), 0)
                dones = np.expand_dims(np.asarray(dones), 0)
            return self.obs_to_torch(obs), torch.from_numpy(rewards), torch.from_numpy(dones), infos

    def get_masked_action(self, obs, masks, is_deterministic=False):
        raise NotImplementedError

    def get_action(self, obs, is_deterministic=False):
        if not self.has_batch_dimension:
            obs = unsqueeze_obs(obs)
        obs = self._preproc_obs(obs)

        self.model.eval()
        input_dict = {"is_train": False, "prev_actions": None, "obs": obs, "rnn_states": self.states}
        with torch.no_grad():
            res_dict = self.model(input_dict)
        self.states = res_dict["rnn_states"]

        if is_deterministic:
            current_action = res_dict["argmax_actions"]
        else:
            current_action = res_dict["actions"]

        return current_action

    def restore(self, fn):
        checkpoint = torch_ext.load_checkpoint(fn)
        result = self.model.load_state_dict(checkpoint["model"], strict=False)
        print(f"Missing keys: {result.missing_keys}")
        print(f"Unexpected keys: {result.unexpected_keys}")
        if self.normalize_input and "running_mean_std" in checkpoint:
            self.model.running_mean_std.load_state_dict(checkpoint["running_mean_std"])

        env_state = checkpoint.get("env_state", None)
        if self.env is not None and env_state is not None:
            self.env.set_env_state(env_state)

        # export policy to onnx/jit
        if self.config["export"]:
            obs_dict = self.env_reset()
            export_model_dir = os.path.join(os.path.dirname(fn), "exported")
            from chip.utils.exporter import export_policy_as_onnx

            # export_policy_as_jit(
            #     self.model.a2c_network.pi_net, obs_dict, use_jit_trace=True, path=export_model_dir, filename="policy.pt"
            # )
            export_policy_as_onnx(
                self.model.a2c_network.pi_net, obs_dict, path=export_model_dir, filename="policy.onnx"
            )

    def reset(self):
        self.init_rnn()


class TeacherPlayer(BatchPpoPlayer):
    def __init__(self, params):
        super().__init__(params)

        if "behavior_cloning" in params and params["behavior_cloning"]["enabled"]:
            teacher_params = params["behavior_cloning"]["teachers"]
            builder = model_builder.ModelBuilder()
            teacher_network = builder.load(teacher_params)

            obs_shape = self.obs_shape
            teacher_build_config = {
                "action_space": self.action_space,
                "input_shape": obs_shape,
                "num_seqs": self.num_agents,
                "value_size": self.env_info.get("value_size", 1),
                "normalize_value": self.normalize_value,
                "normalize_input": self.normalize_input,
            }

            self.model = teacher_network.build(teacher_build_config)
            self.model.to(self.device)
            self.model.eval()

            if "checkpoint" in teacher_params:
                checkpoint = torch_ext.load_checkpoint(teacher_params["checkpoint"])
                self.model.load_state_dict(checkpoint["model"])

            self.is_rnn = self.model.is_rnn()

    def restore(self, fn):
        # Override to avoid loading student weights into teacher model
        if fn:
            try:
                checkpoint = torch_ext.load_checkpoint(fn)
                env_state = checkpoint.get("env_state", None)
                if self.env is not None and env_state is not None:
                    self.env.set_env_state(env_state)
            except Exception:
                pass
