import math

import hydra
import torch
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.distributions import DiagGaussianDistribution


class TrackingNetworkBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = TrackingNetworkBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            self.value_size = kwargs.get("value_size", 1)
            action_dim = kwargs.get("action_space").shape[0]

            self.pi_net = hydra.utils.instantiate(params["pi_net"])
            self.value_net = hydra.utils.instantiate(params["value_net"])

            self.min_action_logstd = math.log(params["min_action_std"]) if "min_action_std" in params else None
            # actor_std = kwargs.get("actor_std") if kwargs.get("actor_std") else 1.0
            actor_log_std = params["space"]["continuous"]["sigma_init"]["val"]
            fixed_sigma = params["space"]["continuous"]["fixed_sigma"]

            self.std = Parameter(torch.ones(action_dim) * math.exp(actor_log_std), requires_grad=not fixed_sigma)
            self.has_rnn = False

        def is_rnn(self):
            return self.has_rnn

        def forward(self, obs_dict):
            is_oracle = obs_dict.get("is_oracle", False)
            no_value = obs_dict.get("no_value", False)
            obs = obs_dict["obs"]
            mus = self.pi_net(obs)
            log_std = torch.clip(torch.log(self.std), min=self.min_action_logstd)
            action_dist = DiagGaussianDistribution(mus, log_std)
            if is_oracle:
                return (action_dist, None, None) + (None,)
            if no_value:
                value = torch.zeros_like(next(iter(obs.values()))[:, 0].unsqueeze(1))
            else:
                value = self.value_net(obs)
            states = None

            loss_dict = {}

            return action_dist, value, states, loss_dict

        def reset(self):
            pass
