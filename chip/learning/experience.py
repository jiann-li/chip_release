# Copyright (c) 2019 Denys88
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Copyright 2024 Tencent. See docs/licenses/ncp.txt for licensing details.
import gym
import gymnasium
import numpy as np
import torch
from rl_games.algos_torch.torch_ext import numpy_to_torch_dtype_dict

_ROLLOUT_STORAGE_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class ExperienceBuffer:
    """
    More generalized than replay buffers.
    Implemented for on-policy algos
    """

    def __init__(self, env_info, algo_info, device, aux_tensor_dict=None):
        self.env_info = env_info
        self.algo_info = algo_info
        self.device = device

        self.num_agents = env_info.get("agents", 1)
        self.action_space = env_info["action_space"]

        self.num_actors = algo_info["num_actors"]
        self.horizon_length = algo_info["horizon_length"]
        self.has_central_value = algo_info["has_central_value"]
        self.use_action_masks = algo_info.get("use_action_masks", False)
        self.is_discrete = False
        self.is_multi_discrete = False
        self.is_continuous = False
        self.obs_base_shape = (self.horizon_length, self.num_agents * self.num_actors)
        self.state_base_shape = (self.horizon_length, self.num_actors)
        self.tensor_dict = {}
        self._init_from_env_info(self.env_info)

        self.aux_tensor_dict = aux_tensor_dict
        if self.aux_tensor_dict is not None:
            self._init_from_aux_dict(self.aux_tensor_dict)

    def _init_from_env_info(self, env_info):
        obs_base_shape = self.obs_base_shape
        state_base_shape = self.state_base_shape

        self.tensor_dict["obses"] = self._create_tensor_from_space(
            env_info["observation_space"],
            obs_base_shape,
            dtype_overrides=env_info.get("observation_storage_dtypes"),
        )
        if self.has_central_value:
            self.tensor_dict["states"] = self._create_tensor_from_space(env_info["state_space"], state_base_shape)

        val_space = gym.spaces.Box(low=0, high=1, shape=(env_info.get("value_size", 1),))
        self.tensor_dict["rewards"] = self._create_tensor_from_space(val_space, obs_base_shape)
        self.tensor_dict["values"] = self._create_tensor_from_space(val_space, obs_base_shape)
        self.tensor_dict["neglogpacs"] = self._create_tensor_from_space(
            gym.spaces.Box(low=0, high=1, shape=(), dtype=np.float32), obs_base_shape
        )
        self.tensor_dict["dones"] = self._create_tensor_from_space(
            gym.spaces.Box(low=0, high=1, shape=(), dtype=np.uint8), obs_base_shape
        )
        self.tensor_dict["actions"] = self._create_tensor_from_space(self.action_space, obs_base_shape)
        self.tensor_dict["dist_params"] = self._create_dist_params_tensor_from_space(self.action_space, obs_base_shape)
        if self.use_action_masks:
            raise NotImplementedError

    def _create_dist_params_tensor_from_space(self, act_space, base_shape):
        if isinstance(act_space, (gym.spaces.Box, gymnasium.spaces.Box)):
            dist_params = {}
            dist_params["loc"] = self._create_tensor_from_space(act_space, base_shape)
            dist_params["scale"] = self._create_tensor_from_space(act_space, base_shape)
            return dist_params
        elif isinstance(act_space, (gym.spaces.Discrete, gymnasium.spaces.Discrete)):
            raise ValueError("Unsupported action space type")
        elif isinstance(act_space, (gym.spaces.Dict, gymnasium.spaces.Dict)):
            t_dict = {}
            for k, v in act_space.spaces.items():
                t_dict[k] = self._create_tensor_from_space(v, base_shape)
            return t_dict
        else:
            raise ValueError("Unsupported action space type")

    def _init_from_aux_dict(self, tensor_dict):
        obs_base_shape = self.obs_base_shape
        for k, v in tensor_dict.items():
            self.tensor_dict[k] = self._create_tensor_from_space(
                gym.spaces.Box(low=0, high=1, shape=(v), dtype=np.float32), obs_base_shape
            )

    def _create_tensor_from_space(self, space, base_shape, dtype_overrides=None):
        if isinstance(space, (gym.spaces.Box, gymnasium.spaces.Box)):
            if dtype_overrides is None:
                dtype = numpy_to_torch_dtype_dict[space.dtype]
            else:
                try:
                    dtype = _ROLLOUT_STORAGE_DTYPES[dtype_overrides]
                except KeyError as exc:
                    supported = ", ".join(sorted(_ROLLOUT_STORAGE_DTYPES))
                    raise ValueError(
                        f"Unsupported rollout storage dtype {dtype_overrides!r}; expected one of: {supported}."
                    ) from exc
            return torch.zeros(base_shape + space.shape, dtype=dtype, device=self.device)
        if isinstance(space, (gym.spaces.Discrete, gymnasium.spaces.Discrete)):
            if dtype_overrides is not None:
                raise ValueError("Rollout storage dtype overrides are only supported for Box observation spaces.")
            dtype = numpy_to_torch_dtype_dict[space.dtype]
            return torch.zeros(base_shape, dtype=dtype, device=self.device)
        if isinstance(space, (gym.spaces.Tuple, gymnasium.spaces.Tuple)):
            """
            assuming that tuple is only Discrete tuple
            """
            if dtype_overrides is not None:
                raise ValueError("Rollout storage dtype overrides are only supported for Box observation spaces.")
            dtype = numpy_to_torch_dtype_dict[space.dtype]
            tuple_len = len(space)
            return torch.zeros(base_shape + (tuple_len,), dtype=dtype, device=self.device)
        if isinstance(space, (gym.spaces.Dict, gymnasium.spaces.Dict)):
            dtype_overrides = dtype_overrides or {}
            unknown_keys = set(dtype_overrides) - set(space.spaces)
            if unknown_keys:
                raise ValueError(f"Rollout storage dtype overrides reference unknown observations: {unknown_keys}.")
            t_dict = {}
            for k, v in space.spaces.items():
                t_dict[k] = self._create_tensor_from_space(v, base_shape, dtype_overrides=dtype_overrides.get(k))
            return t_dict

    def update_data(self, name, index, val):
        if isinstance(val, dict):
            for k, v in val.items():
                self.tensor_dict[name][k][index, :] = v
                if torch.isnan(v).any():
                    raise ValueError("found NaN in data {}, key {}".format(name, k))
        else:
            self.tensor_dict[name][index, :] = val
            if torch.isnan(val).any():
                raise ValueError("found NaN in data {}".format(name))

    def update_data_rnn(self, name, indices, play_mask, val):
        if type(val) is dict:
            for k, v in val:
                self.tensor_dict[name][k][indices, play_mask] = v
        else:
            self.tensor_dict[name][indices, play_mask] = val

    def get_transformed(self, transform_op):
        res_dict = {}
        for k, v in self.tensor_dict.items():
            if type(v) is dict:
                transformed_dict = {}
                for kd, vd in v.items():
                    transformed_dict[kd] = transform_op(vd)
                res_dict[k] = transformed_dict
            else:
                res_dict[k] = transform_op(v)

        return res_dict

    def get_transformed_list(self, transform_op, tensor_list):
        res_dict = {}
        for k in tensor_list:
            v = self.tensor_dict.get(k)
            if v is None:
                continue
            if type(v) is dict:
                transformed_dict = {}
                for kd, vd in v.items():
                    transformed_dict[kd] = transform_op(vd)
                res_dict[k] = transformed_dict
            else:
                res_dict[k] = transform_op(v)

        return res_dict
