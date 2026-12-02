from rl_games.common import env_configurations, vecenv


class RlGamesGpuEnv(vecenv.IVecEnv):
    def __init__(self, config_name, num_actors, **kwargs):
        self.env = env_configurations.configurations[config_name]["env_creator"](**kwargs)

    def reset(self):
        obs_dict = self.env.reset()
        return obs_dict

    def step(self, actions):
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        extras["time_outs"] = truncated
        return obs_dict, rew, terminated | truncated, extras

    def get_number_of_agents(self):
        return self.env.get_number_of_agents()

    def get_env_info(self):
        info = {}
        info["action_space"] = self.env.action_space
        info["observation_space"] = self.env.observation_space
        info["observation_storage_dtypes"] = getattr(self.env, "observation_storage_dtypes", {})
        info["value_size"] = getattr(self.env, "value_size", 1)
        info["reward_weight"] = getattr(self.env, "reward_weight", None)
        return info
