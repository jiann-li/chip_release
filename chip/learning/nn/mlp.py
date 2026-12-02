import torch
import torch.nn as nn

from chip.learning.nn.activations import resolve_nn_activation
from chip.learning.nn.normalizer import EmpiricalNormalization


class Identity(torch.nn.Identity):
    pass


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = None,
        hidden_dims: tuple = (256, 128),
        activation: str = "elu",
        output_activation: str = "identity",
        last_activation: str = None,
        dropout: float = 0.0,
        normalize: bool = False,
    ):
        super().__init__()
        self.normalize = normalize
        activation = resolve_nn_activation(activation)
        output_activation = resolve_nn_activation(output_activation)

        # model
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(activation)
        for layer_index in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[layer_index], hidden_dims[layer_index + 1]))
            layers.append(activation)
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
        if last_activation is not None:
            layers[-1] = resolve_nn_activation(last_activation)
        if output_dim is not None:
            layers.append(nn.Linear(hidden_dims[-1], output_dim))
            layers.append(output_activation)
        self.model = nn.Sequential(*layers)

        if self.normalize:
            self.normalizer = EmpiricalNormalization(shape=input_dim)

    @staticmethod
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self, tensor: torch.Tensor):
        if self.normalize:
            tensor = self.normalizer(tensor)
        return self.model(tensor)

    def __getitem__(self, idx):
        return self.model[idx]


class MLPDict(MLP):
    def __init__(
        self,
        input_space: dict[str, int],
        output_dim: int = None,
        hidden_dims: tuple = (256, 128),
        activation: str = "elu",
        output_activation: str = "identity",
        last_activation: str = None,
        dropout: float = 0.0,
        normalize: bool = True,
    ):
        self.input_space = input_space

        input_dim = sum(v[0] for v in input_space.values())
        super().__init__(
            input_dim, output_dim, hidden_dims, activation, output_activation, last_activation, dropout, normalize
        )

    def forward(self, tensor_dict: dict[str, torch.Tensor]):
        tensor = torch.cat([tensor_dict[k] for k in self.input_space], dim=-1)
        return self.model(tensor)
