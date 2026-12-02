import torch
from hydra.utils import instantiate
from torch import Tensor, nn

from . import model_utils
from .common import NormObsBase


def build_mlp(config, num_in: int, num_out: int | None = None):
    indim = num_in
    layers = []
    for i, layer in enumerate(config.layers):
        layers.append(nn.Linear(indim, layer.units))
        if layer.use_layer_norm and i == 0:
            layers.append(nn.LayerNorm(layer.units))
        layers.append(model_utils.get_activation_func(layer.activation))
        indim = layer.units

    if num_out is not None:
        layers.append(nn.Linear(indim, num_out))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    def __init__(self, config, num_in: int, num_out: int | None = None):
        super().__init__()
        self.config = config
        self.num_out = num_out if num_out is not None else config.layers[-1].units
        self.mlp = build_mlp(self.config, num_in, num_out)

    def forward(self, x, *args, **kwargs):
        return self.mlp(x)


class MLP_WithNorm(NormObsBase):
    def __init__(self, config, num_in: int, num_out: int | None = None):
        real_num_out = num_out if num_out is not None else config.layers[-1].units
        super().__init__(config, num_in, real_num_out)
        self.num_out = real_num_out
        self.mlp = build_mlp(self.config, num_in, num_out)

    def forward(self, x, return_norm_obs=False):
        obs = super().forward(x)
        outs: Tensor = self.mlp(obs)

        if return_norm_obs:
            return {"outs": outs, f"norm_{self.config.obs_key}": obs}
        else:
            return outs


class MultiHeadedMLP(nn.Module):
    def __init__(self, config, num_out: int | None = None):
        super().__init__()
        self.config = config

        input_models = {}
        self.feature_size = 0
        for key, input_cfg in self.config.input_models.items():
            model = instantiate(input_cfg)
            input_models[key] = model
            self.feature_size += model.num_out
        self.input_models = nn.ModuleDict(input_models)

        self.trunk: MLP = instantiate(self.config.trunk, num_in=self.feature_size, num_out=num_out)
        self.num_out = self.trunk.num_out

    def forward(self, input_dict, return_norm_obs=False, **kwargs):
        if return_norm_obs:
            norm_obs = {}
        outs = []

        for key, model in self.input_models.items():
            out = model(input_dict[model.config.obs_key], return_norm_obs=return_norm_obs)
            if return_norm_obs:
                out, norm_obs[f"norm_{model.config.obs_key}"] = (
                    out["outs"],
                    out[f"norm_{model.config.obs_key}"],
                )
            outs.append(out)

        outs = torch.cat(outs, dim=-1)

        outs: Tensor = self.trunk(outs)

        if return_norm_obs:
            ret_dict = {**{"outs": outs}, **norm_obs}
            return ret_dict
        else:
            return outs
