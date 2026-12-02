import torch
import torch.nn as nn
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.common import pack_sequence_as_structure_like_gym_space
from chip.learning.distributions import CategoricalDistribution, DiagGaussianDistribution
from chip.learning.nn.mlp import MLP
from chip.learning.nn.normalizer import EmpiricalNormalization


class VqHighLevelBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = VqHighLevelBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            ob_space = kwargs.get("input_shape")

            prop_dim = ob_space["prop"][0]
            priv_dim = ob_space["priv"][0]
            command_dim = ob_space["command"][0]

            z_len = params["z_len"]
            num_embeddings = params.get("num_embeddings")

            self.value_size = kwargs.get("value_size", 1)
            action_space = kwargs.get("action_space")
            hidden_dim = params.get("hidden_dim")
            activation = params.get("activation")
            init_noise_std = params.get("init_noise_std")

            self.pi_net = PiNet(
                prop_dim,
                command_dim,
                z_len,
                num_embeddings,
                action_space,
                hidden_dim,
                activation,
                init_noise_std,
            )
            self.value_net = ValueNet(priv_dim + command_dim, self.value_size, hidden_dim, activation)
            self.has_rnn = False

        def forward(self, obs_dict):
            # is_train = obs_dict.get("is_train", True)
            prev_actions = obs_dict["prev_actions"]
            pi_output = self.pi_net(obs_dict["obs"], prev_actions=prev_actions)
            action_dist = pi_output["action_dist"]
            critic_obs = torch.cat([obs_dict["obs"]["priv"], obs_dict["obs"]["command"]], dim=-1)
            value = self.value_net(critic_obs)
            states = obs_dict.get("rnn_states", None)

            # if is_train:
            #     rms_loss = None
            # else:
            #     rms_loss = None
            loss_dict = {}
            output = (action_dist, value, states) + (loss_dict,)

            return output

        def reset(self):
            pass


class ValueNet(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        activation,
    ):
        super(ValueNet, self).__init__()

        self.critic = MLP(
            input_dim,
            output_dim,
            hidden_dim,
            activation,
        )
        self.privileged_obs_normalizer = EmpiricalNormalization(shape=input_dim)

    def forward(self, obs):
        value = self.critic(self.privileged_obs_normalizer(obs))
        return value


class PiNet(nn.Module):
    def __init__(
        self,
        prop_dim,
        command_dim,
        z_len,
        num_embeddings,
        action_space,
        hidden_dim,
        activation,
        init_noise_std,
    ):
        super(PiNet, self).__init__()
        self.action_space = action_space

        self.high_level = MLP(
            prop_dim + command_dim,
            num_embeddings,
            hidden_dim,
            activation,
        )
        self.z_len = z_len
        self.num_embeddings = num_embeddings
        self.embeddings = nn.Embedding(num_embeddings, z_len)
        self.embeddings.weight.data.normal_(0, 0.1)
        num_actions = action_space["A_LLC"].shape[0]
        self.decoder = MLP(
            prop_dim + z_len,
            num_actions,
            hidden_dim,
            activation,
        )
        self.prop_normalizer = EmpiricalNormalization(shape=prop_dim, enable_update=False)
        self.command_normalizer = EmpiricalNormalization(shape=command_dim)
        self.std = Parameter(torch.ones(num_actions) * init_noise_std, requires_grad=True)

    def forward(self, obs_dict, prev_actions=None):
        prop = self.prop_normalizer(obs_dict["prop"])
        command = self.command_normalizer(obs_dict["command"])

        high_level_obs = torch.cat([prop, command], dim=-1)
        z = self.high_level(high_level_obs)
        z_dist = CategoricalDistribution(z)
        if prev_actions is None:
            encoding_indices = z_dist.selected_action
        else:
            encoding_indices = prev_actions["A_Z"]
        quantized = self.quantize(encoding_indices)
        decoder_obs = torch.cat([prop, quantized], dim=-1)
        actions_mean = self.decoder(decoder_obs)
        llc_dist = DiagGaussianDistribution(actions_mean, torch.log(self.std))
        action_dist = pack_sequence_as_structure_like_gym_space(self.action_space, [z_dist, llc_dist])

        return {
            "action_dist": action_dist if not torch.jit.is_tracing() else torch.zeros_like(actions_mean),
            "actions": actions_mean,
        }

    def quantize(self, encoding_indices):
        return self.embeddings(encoding_indices)
