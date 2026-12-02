import math

import hydra
import torch
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.common import pack_sequence_as_structure_like_gym_space
from chip.learning.distributions import DiagGaussianDistribution


class VQPriorUpperLevelBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = VQPriorUpperLevelBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            self.value_size = kwargs.get("value_size", 1)
            action_dim = kwargs.get("action_space")["A_LLC"].shape[0]
            self.action_space = kwargs.get("action_space")
            self.min_action_logstd = math.log(params["min_action_std"]) if "min_action_std" in params else None

            self.sample = params.get("sample", False)
            self.temperature = params.get("temperature", 1.0)
            self.freezed_params = params.get("freezed_params", [])
            self.init_pretrained_weights = params.get("init_pretrained_weights", False)
            self.training_partial_params = params.get("training_partial_params", False)

            self.pi_net = hydra.utils.instantiate(
                params["pi_net"], freezed_params=self.freezed_params, action_dim=action_dim
            )
            self.value_net = hydra.utils.instantiate(params["value_net"])

            actor_std = kwargs.get("actor_std") if kwargs.get("actor_std") else 1.0
            self.std = Parameter(torch.ones(action_dim) * actor_std, requires_grad=True)
            self.has_rnn = False
            self.freeze_params()

        def is_rnn(self):
            return self.has_rnn

        def forward(self, obs_dict):
            is_train = obs_dict.get("is_train", True)
            no_value = obs_dict.get("no_value", False)
            obs = obs_dict["obs"]

            mus, z_dist, loss_dict = self.pi_net(
                obs, sample=self.sample, temperature=self.temperature if not is_train else 1.0
            )
            log_std = torch.clip(torch.log(self.std), min=self.min_action_logstd)
            llc_dist = DiagGaussianDistribution(mus, log_std)
            action_dist = pack_sequence_as_structure_like_gym_space(self.action_space, [z_dist, llc_dist])
            if no_value:
                value = torch.zeros((next(iter(obs.values())).size(0), 1), device=next(iter(obs.values())).device)
            else:
                value = self.value_net(obs)
            states = None

            return action_dist, value, states, loss_dict

        def reset(self):
            pass

        def freeze_params(self):
            freezed_params = []
            for name, param in self.named_parameters():
                if any(freezed_key in name for freezed_key in self.freezed_params):
                    param.requires_grad = False
                    freezed_params.append(name)
            if freezed_params != []:
                print("Freeze params: ", freezed_params)
