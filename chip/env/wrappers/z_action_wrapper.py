from collections import OrderedDict

import gym as old_gym
import gymnasium as gym


def convert_space_to_gymnasium(space):
    """Convert old gym space to gymnasium space."""
    if isinstance(space, gym.spaces.Space):
        return space  # Already a gymnasium space
    if isinstance(space, old_gym.spaces.Box):
        return gym.spaces.Box(low=space.low, high=space.high, shape=space.shape, dtype=space.dtype)
    if isinstance(space, old_gym.spaces.Discrete):
        return gym.spaces.Discrete(n=space.n)
    if isinstance(space, old_gym.spaces.Dict):
        return gym.spaces.Dict({k: convert_space_to_gymnasium(v) for k, v in space.spaces.items()})
    if isinstance(space, old_gym.spaces.Tuple):
        return gym.spaces.Tuple([convert_space_to_gymnasium(s) for s in space.spaces])
    raise ValueError(f"Unsupported space type: {type(space)}")


class ZActionWrapper(gym.ActionWrapper):
    def __init__(self, env, z_len, z_type):
        super(ZActionWrapper, self).__init__(env=env)
        origin_action_space = convert_space_to_gymnasium(self.env.action_space)
        act_space_keys = ["A_Z", "A_LLC"]
        if z_type == "Box":
            z_space = gym.spaces.Box(0, 0, shape=(z_len,))
        elif z_type == "Discrete":
            z_space = gym.spaces.Discrete(z_len)
        else:
            z_space = None

        if isinstance(origin_action_space, gym.spaces.Tuple):
            self.action_space = z_space
            self.action_space = gym.spaces.Tuple(
                gym.spaces.Dict(OrderedDict(zip(act_space_keys, [z_space, space]))) for space in origin_action_space
            )
        else:
            act_space_values = [z_space, origin_action_space]
            self.action_space = gym.spaces.Dict(OrderedDict(zip(act_space_keys, act_space_values)))

    def step(self, actions):
        if isinstance(actions, list) or isinstance(actions, tuple):
            return self.env.step(tuple([action["A_LLC"] for action in actions]))
        else:
            return self.env.step(actions["A_LLC"])

    def reset(self, **kwargs):
        return self.env.reset()
