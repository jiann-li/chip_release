import math

import torch
import torch.nn as nn
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.distributions import DiagGaussianDistribution


class TrackingVAEBuilder(network_builder.A2CBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = TrackingVAEBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            ob_space = kwargs.get("input_shape")
            self.value_size = kwargs.get("value_size", 1)
            action_dim = kwargs.get("action_space").shape[0]
            critic_hidden_dims = params["critic_hidden_dims"]
            self.min_action_logstd = math.log(params["min_action_std"]) if "min_action_std" in params else None
            num_z = params["num_z"]
            encoder_fix_var = params["encoder_fix_var"]
            encoder_hidden_layer_num = params["encoder_hidden_layer_num"]
            encoder_hidden_layer_size = params["encoder_hidden_layer_size"]
            decoder_hidden_layer_num = params["decoder_hidden_layer_num"]
            decoder_hidden_layer_size = params["decoder_hidden_layer_size"]
            actor_std = kwargs.get("actor_std") if kwargs.get("actor_std") else 1.0
            self.std = Parameter(torch.ones(action_dim) * actor_std, requires_grad=True)

            self.pi_net = TrackingNet(
                ob_space,
                params["actor_prop_keys"],
                params["actor_future_keys"],
                num_z,
                action_dim,
                encoder_fix_var,
                encoder_hidden_layer_num,
                encoder_hidden_layer_size,
                decoder_hidden_layer_num,
                decoder_hidden_layer_size,
            )
            kl_coef = params["kl_coef"]
            prior_coef = params["prior_coef"]
            self.beta_scheduler = scheduler(0, 8, kl_coef, kl_coef * 10, 8000)
            self.prior_scheduler = scheduler(0, 8, prior_coef, prior_coef * 10, 8000)
            self.value_net = ValueNet(ob_space, self.value_size, params["critic_obs_keys"], critic_hidden_dims)
            self.has_rnn = False

        def is_rnn(self):
            return self.has_rnn

        def forward(self, obs_dict):
            is_train = obs_dict.get("is_train", True)
            is_oracle = obs_dict.get("is_oracle", False)
            no_value = obs_dict.get("no_value", False)
            obs = obs_dict["obs"]
            output_dict = self.pi_net(obs)
            log_std = torch.clip(torch.log(self.std), min=self.min_action_logstd)
            action_dist = DiagGaussianDistribution(output_dict["actions"], log_std)
            if is_oracle:
                return (action_dist, None, None) + (None,)
            # action_dist, info = self.pi_net(torch.cat([prop, future], dim=-1))
            if no_value:
                value = torch.zeros_like(obs["prop"][:, 0].unsqueeze(1))
            else:
                value = self.value_net(obs)
            states = None

            if is_train:
                kl_loss = self.pi_net.encoder.kl_loss(output_dict["mu_prior"], output_dict["mu_post"])
                raw_kl_loss = torch.mean(torch.sum(kl_loss, dim=-1))
                kl_coef_now = self.beta_scheduler.value
                kl_loss = kl_coef_now * raw_kl_loss

                # vae_prior_loss
                raw_prior_loss = output_dict["mu_prior"].pow(2).mean()
                prior_coef_now = self.prior_scheduler.value
                prior_loss = prior_coef_now * raw_prior_loss

                self.beta_scheduler.step()
                self.prior_scheduler.step()
            else:
                kl_loss = None
                prior_loss = None
                raw_kl_loss = None
                raw_prior_loss = None

            loss_dict = {
                "prior_loss": prior_loss,
                "kl_loss": kl_loss,
                "raw_kl_loss": raw_kl_loss,
                "raw_prior_loss": raw_prior_loss,
            }

            output = (action_dist, value, states) + (loss_dict,)

            return output

        def reset(self):
            pass


class ValueNet(nn.Module):
    def __init__(self, obs_space, value_size, obs_keys, critic_hidden_dims):
        super(ValueNet, self).__init__()
        # Value function
        activation = nn.ELU()
        self.obs_keys = obs_keys
        mlp_input_dim_c = sum(obs_space[key][0] for key in obs_keys)
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer in range(len(critic_hidden_dims)):
            if layer == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer], value_size))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer], critic_hidden_dims[layer + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

    def forward(self, obs_dict):
        obs = torch.cat([obs_dict[key] for key in self.obs_keys], dim=-1)
        return self.critic(obs)


class TrackingNet(nn.Module):
    def __init__(
        self,
        obs_space,
        prop_keys,
        future_keys,
        num_z,
        num_actions,
        encoder_fix_var,
        encoder_hidden_layer_num,
        encoder_hidden_layer_size,
        decoder_hidden_layer_num,
        decoder_hidden_layer_size,
    ):
        super(TrackingNet, self).__init__()
        num_actor_obs = sum(obs_space[key][0] for key in prop_keys)
        num_target_obs = sum(obs_space[key][0] for key in future_keys)
        self.prop_keys = prop_keys
        self.future_keys = future_keys
        # Policy
        self.encoder = SimpleLearnablePriorEncoder(
            input_size=num_actor_obs,
            condition_size=num_target_obs,
            output_size=num_z,
            fix_var=encoder_fix_var,
            encoder_hidden_layer_num=encoder_hidden_layer_num,
            encoder_hidden_layer_size=encoder_hidden_layer_size,
        )
        self.decoder = SimpleDecoder(
            obs_size=num_actor_obs,
            targets_size=num_z,
            num_actions=num_actions,
            hidden_layer_num=decoder_hidden_layer_num,
            hidden_layer_size=decoder_hidden_layer_size,
        )
        self.num_actor_obs = num_actor_obs

    def forward(self, obs_dict):
        observation = torch.cat([obs_dict[key] for key in self.prop_keys], dim=-1)
        target = torch.cat([obs_dict[key] for key in self.future_keys], dim=-1)
        latent_code, mu_post, mu_prior = self.encoder(observation, target)
        actions = self.decoder(observation, latent_code)
        return {
            "actions": actions,
            "mu_prior": mu_prior,
            "mu_post": mu_post,
        }


class SimpleLearnablePriorEncoder(nn.Module):
    def __init__(self, input_size, condition_size, output_size, fix_var=None, **kargs) -> None:
        super(SimpleLearnablePriorEncoder, self).__init__()
        self.prior = Encoder(
            input_size=input_size,
            condition_size=0,
            output_size=output_size,
            var=fix_var,
            hidden_layer_num=kargs["encoder_hidden_layer_num"],
            hidden_layer_size=kargs["encoder_hidden_layer_size"],
        )

        self.post = Encoder(
            input_size=input_size,
            condition_size=condition_size,
            output_size=output_size,
            var=fix_var,
            hidden_layer_num=kargs["encoder_hidden_layer_num"],
            hidden_layer_size=kargs["encoder_hidden_layer_size"],
        )
        self.var = fix_var

    def kl_loss(self, mu_prior, mu_post):
        return 0.5 * (mu_prior - mu_post) ** 2 / (self.var**2)

    def encode_prior(self, observation):
        return self.prior.prior_forward(observation)

    def encode_post(self, observation, target):
        return self.post.post_forward(observation, target)

    def forward(self, observation, target):
        _, mu_prior, logvar_prior = self.encode_prior(observation)
        latent_code, mu_post, logvar_post = self.encode_post(observation, target)
        return latent_code + mu_prior, mu_prior + mu_post, mu_prior


class Encoder(nn.Module):
    def __init__(self, input_size, condition_size, output_size, var, **params) -> None:
        super(Encoder, self).__init__()
        self.activation = nn.ELU()
        self.hidden_size = params["hidden_layer_size"]
        self.fc_layers = []
        self.fc_layers.append(nn.Linear(input_size + condition_size, self.hidden_size))
        for i in range(params["hidden_layer_num"]):
            self.fc_layers.append(nn.Linear(input_size + self.hidden_size, self.hidden_size))
        self.fc_layers = nn.ModuleList(self.fc_layers)
        self.mu = nn.Linear(input_size + self.hidden_size, output_size)
        self.logvar = nn.Linear(input_size + self.hidden_size, output_size)
        self.var = var
        if self.var is not None:
            self.log_var = math.log(var) * 2

    def prior_encode(self, x):
        i = 0
        res = None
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
        mu = self.mu(latent)
        if self.var is not None:
            logvar = torch.ones_like(mu) * self.log_var
        else:
            logvar = self.logvar(latent)
        return mu, logvar

    def post_encode(self, x, c):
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
        mu = self.mu(latent)
        if self.var is not None:
            logvar = torch.ones_like(mu) * self.log_var
        else:
            logvar = self.logvar(latent)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        exp = torch.randn_like(std)
        return mu + exp * std

    def prior_forward(self, x):
        mu, logvar = self.prior_encode(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def post_forward(self, x, c):
        mu, logvar = self.post_encode(x, c)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


class SimpleDecoder(nn.Module):
    def __init__(self, obs_size, targets_size, num_actions, **kargs):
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

    def forward(self, obs, latent):
        action = self.mlp(torch.cat([obs, latent], dim=-1))
        return action


class scheduler(nn.Module):
    """
    a custom scheduler
    """

    def __init__(self, begin_point, end_point, begin_value, end_value, skip=1):
        super(scheduler, self).__init__()
        self.begin_point = begin_point
        self.end_point = end_point
        self.begin_value = begin_value
        self.end_value = end_value
        self.skip = skip
        self.cnt = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.skip_cnt = 1
        self.value = begin_value

    def step(self):
        self.skip_cnt += 1
        if self.skip_cnt == self.skip:
            self.skip_cnt = 0
            self.cnt += 1
            if self.cnt > self.end_point:
                self.value = self.end_value
            else:
                t = self.cnt / (self.end_point - self.begin_point)
                self.value = self.begin_value * (1 - t) + self.end_value * t
