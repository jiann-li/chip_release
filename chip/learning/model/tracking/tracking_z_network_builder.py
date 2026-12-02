import math

import torch
import torch.nn as nn
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.distributions import DiagGaussianDistribution


class TrackingZBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = TrackingZBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            ob_space = kwargs.get("input_shape")

            prop_dim = ob_space["prop"][0]
            priv_dim = ob_space["priv"][0]
            future_dim = ob_space["future"][0]

            self.value_size = kwargs.get("value_size", 1)
            z_len = params["z_len"]
            num_embeddings = params["num_embeddings"]

            action_dim = kwargs.get("action_space").shape[0]
            critic_hidden_dims = params["critic_hidden_dims"]

            encoder_hidden_layer_num = params["encoder_hidden_layer_num"]
            encoder_hidden_layer_size = params["encoder_hidden_layer_size"]
            decoder_hidden_layer_num = params["decoder_hidden_layer_num"]
            decoder_hidden_layer_size = params["decoder_hidden_layer_size"]

            self.pi_net = TrackingNet(
                prop_dim,
                future_dim,
                z_len,
                num_embeddings,
                action_dim,
                encoder_hidden_layer_num,
                encoder_hidden_layer_size,
                decoder_hidden_layer_num,
                decoder_hidden_layer_size,
            )
            self.value_net = ValueNet(priv_dim, future_dim, critic_hidden_dims)
            self.has_rnn = False

        def is_rnn(self):
            return self.has_rnn

        def forward(self, obs_dict):
            is_train = obs_dict.get("is_train", True)
            prop = obs_dict["obs"]["prop"]
            priv = obs_dict["obs"]["priv"]
            future = obs_dict["obs"]["future"]

            action_dist, quantized, encoder_z, encodings = self.pi_net(prop, future)
            value = self.value_net(priv, future)
            states = None

            if is_train:
                e_latent_loss = torch.mean((quantized.detach() - encoder_z) ** 2, dim=(0, 1))
                q_latent_loss = torch.mean((quantized - encoder_z.detach()) ** 2, dim=(0, 1))
                avg_probs = torch.mean(encodings.float(), 0)
                perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
            else:
                e_latent_loss = None
                q_latent_loss = None
                perplexity = None
            loss_dict = {
                "e_latent_loss": e_latent_loss,
                "q_latent_loss": q_latent_loss,
                "perplexity": perplexity,
            }
            output = (action_dist, value, states) + (loss_dict,)

            return output

        def reset(self):
            pass


class ValueNet(nn.Module):
    def __init__(self, pri_obs_dim, future_dim, critic_hidden_dims):
        super(ValueNet, self).__init__()
        # Value function
        activation = nn.ELU()
        mlp_input_dim_c = pri_obs_dim + future_dim
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer in range(len(critic_hidden_dims)):
            if layer == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer], critic_hidden_dims[layer + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

    def forward(self, obs, future):
        embed = torch.hstack([obs, future])
        return self.critic(embed)


class TrackingNet(nn.Module):
    def __init__(
        self,
        obs_dim,
        future_dim,
        z_len,
        num_embeddings,
        num_actions,
        encoder_hidden_layer_num,
        encoder_hidden_layer_size,
        decoder_hidden_layer_num,
        decoder_hidden_layer_size,
        init_noise_std=1.0,
    ):
        super(TrackingNet, self).__init__()

        # Policy
        self.encoder = Encoder(
            input_size=obs_dim,
            condition_size=future_dim,
            output_size=z_len,
            encoder_hidden_layer_num=encoder_hidden_layer_num,
            encoder_hidden_layer_size=encoder_hidden_layer_size,
        )

        self.embeddings = nn.Embedding(num_embeddings, z_len)
        # self.embeddings.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)
        self.embeddings.weight.data.normal_(0, 0.1)
        self.num_embeddings = num_embeddings

        self.decoder = SimpleDecoder(
            obs_size=obs_dim,
            targets_size=z_len,
            num_actions=num_actions,
            hidden_layer_num=decoder_hidden_layer_num,
            hidden_layer_size=decoder_hidden_layer_size,
            init_noise_std=init_noise_std,
        )

    def forward(self, observation, target):
        encoder_z = self.encoder(observation, target)
        encoding_indices = self.get_code_indices(encoder_z)
        quantized = self.quantize(encoding_indices)
        z_curr = encoder_z + (quantized - encoder_z).detach()

        llc_dist = self.decoder(observation, z_curr)
        return llc_dist, quantized, encoder_z, torch.nn.functional.one_hot(encoding_indices, self.num_embeddings)

    def get_code_indices(self, flat_x):
        distances = (
            torch.sum(flat_x**2, dim=1, keepdim=True)
            + torch.sum(self.embeddings.weight**2, dim=1)
            - 2.0 * torch.matmul(flat_x, self.embeddings.weight.t())
        )
        encoding_indices = torch.argmin(distances, dim=1)
        return encoding_indices

    def quantize(self, encoding_indices):
        return self.embeddings(encoding_indices)


class Encoder(nn.Module):
    def __init__(
        self, input_size, condition_size, output_size, encoder_hidden_layer_num, encoder_hidden_layer_size
    ) -> None:
        super(Encoder, self).__init__()
        self.activation = nn.ELU()
        self.hidden_size = encoder_hidden_layer_size
        self.fc_layers = []
        self.fc_layers.append(nn.Linear(input_size + condition_size, self.hidden_size))
        for i in range(encoder_hidden_layer_num):
            self.fc_layers.append(nn.Linear(input_size + self.hidden_size, self.hidden_size))
        self.fc_layers = nn.ModuleList(self.fc_layers)
        self.out_z = nn.Linear(input_size + self.hidden_size, output_size)

    def forward(self, x, c):
        res = c
        i = 0
        for layer in self.fc_layers:
            if res is not None:
                res = layer(torch.cat([x, res], dim=-1))
            else:
                res = layer(x)
            # if c is not None:
            #     print(i,res[0,:10])
            res = self.activation(res)
            i += 1

        latent = torch.cat([x, res], dim=-1)
        z = self.out_z(latent)
        return z


class SimpleDecoder(nn.Module):
    def __init__(self, obs_size, targets_size, num_actions, init_noise_std, **kargs):
        super(SimpleDecoder, self).__init__()

        layers = []
        for i in range(kargs["hidden_layer_num"]):
            if i == 0:
                layers.append(nn.Linear(obs_size + targets_size, kargs["hidden_layer_size"]))
            else:
                layers.append(nn.Linear(kargs["hidden_layer_size"], kargs["hidden_layer_size"]))
            layers.append(nn.ELU())
        layers.append(nn.Linear(kargs["hidden_layer_size"], num_actions))

        self.mlp = nn.Sequential(*layers)
        log_std = math.log(init_noise_std)
        self.log_std = Parameter(torch.ones(num_actions) * log_std, requires_grad=True)

    def forward(self, obs, latent):
        action = self.mlp(torch.cat([obs, latent], dim=-1))
        action_dist = DiagGaussianDistribution(action, self.log_std)
        return action_dist
