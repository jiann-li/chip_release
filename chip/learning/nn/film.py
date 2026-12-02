import torch
import torch.nn as nn
from hydra.utils import instantiate

from . import model_utils


class FiLM(nn.Module):
    """FiLM-modulated MLP backbone with multi-input support.

    Uses 'input_models' for main pathway features (concatenated) and
    'conditioning_models' for FiLM modulation signal (concatenated).

    Similar to MultiHeadedMLP but with FiLM conditioning instead of simple concat.
    """

    def __init__(
        self,
        input_models: dict,
        conditioning_models: dict,
        trunk: dict,
        num_out: int = None,
        use_layer_norm: bool = False,
        **kwargs,
    ):
        super().__init__()

        # 1. Build input models (main pathway features)
        self._input_models = nn.ModuleDict()
        self.input_dim = 0
        for key, input_cfg in input_models.items():
            model = instantiate(input_cfg)
            self._input_models[key] = model
            self.input_dim += model.num_out

        # 2. Build conditioning models (FiLM modulation features)
        self._conditioning_models = nn.ModuleDict()
        self.conditioning_dim = 0
        for key, cond_cfg in conditioning_models.items():
            model = instantiate(cond_cfg)
            self._conditioning_models[key] = model
            self.conditioning_dim += model.num_out

        # 3. Build trunk with FiLM layers
        self.use_layer_norm = use_layer_norm
        self.num_out = num_out if num_out is not None else trunk.get("num_out", trunk.layers[-1].units)

        # Parse trunk config to build FiLM-modulated layers
        self.layers = nn.ModuleList()
        self.film_generators = nn.ModuleList()
        if self.use_layer_norm:
            self.layer_norms = nn.ModuleList()
        self.activations = nn.ModuleList()

        in_dim = self.input_dim
        layer_configs = trunk.layers

        for i, layer_cfg in enumerate(layer_configs):
            out_dim = layer_cfg.units
            self.layers.append(nn.Linear(in_dim, out_dim))
            self.film_generators.append(nn.Linear(self.conditioning_dim, out_dim * 2))

            if self.use_layer_norm:
                self.layer_norms.append(nn.LayerNorm(out_dim))

            self.activations.append(model_utils.get_activation_func(layer_cfg.activation))
            in_dim = out_dim

        # Final output layer (no FiLM, no activation)
        self.output_layer = nn.Linear(in_dim, self.num_out)

    def forward(self, input_dict, return_norm_obs=False, **kwargs):
        norm_obs = {} if return_norm_obs else None

        # 1. Process input models (main features)
        input_features = []
        for key, model in self._input_models.items():
            obs_key = getattr(model.config, "obs_key", key) if hasattr(model, "config") else key
            out = model(input_dict[obs_key], return_norm_obs=return_norm_obs)
            if return_norm_obs and isinstance(out, dict):
                norm_obs[f"norm_{obs_key}"] = out.get(f"norm_{obs_key}")
                out = out["outs"]
            input_features.append(out)

        h = torch.cat(input_features, dim=-1)

        # 2. Process conditioning models (FiLM modulation)
        cond_features = []
        for key, model in self._conditioning_models.items():
            obs_key = getattr(model.config, "obs_key", key) if hasattr(model, "config") else key
            out = model(input_dict[obs_key], return_norm_obs=return_norm_obs)
            if return_norm_obs and isinstance(out, dict):
                norm_obs[f"norm_{obs_key}"] = out.get(f"norm_{obs_key}")
                out = out["outs"]
            cond_features.append(out)

        z = torch.cat(cond_features, dim=-1)

        # 3. Forward through FiLM-modulated layers
        for i in range(len(self.layers)):
            h = self.layers[i](h)

            if self.use_layer_norm:
                h = self.layer_norms[i](h)

            # FiLM modulation
            gamma_beta = self.film_generators[i](z)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            h = gamma * h + beta

            h = self.activations[i](h)

        # Output layer
        h = self.output_layer(h)

        if return_norm_obs:
            return {**{"outs": h}, **norm_obs}
        return h
