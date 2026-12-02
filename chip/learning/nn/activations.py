import torch


def resolve_nn_activation(type_name: str) -> torch.nn.Module:
    type_name = type_name.lower()

    if type_name == "elu":
        return torch.nn.ELU()
    elif type_name == "selu":
        return torch.nn.SELU()
    elif type_name == "relu":
        return torch.nn.ReLU()
    elif type_name == "crelu":
        return torch.nn.CELU()
    elif type_name == "lrelu":
        return torch.nn.LeakyReLU()
    elif type_name == "tanh":
        return torch.nn.Tanh()
    elif type_name == "sigmoid":
        return torch.nn.Sigmoid()
    elif type_name == "identity":
        return torch.nn.Identity()
    else:
        raise ValueError(f"Invalid activation function '{type_name}'.")
