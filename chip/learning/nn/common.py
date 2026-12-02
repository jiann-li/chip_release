from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# --- Operation Modules for JIT Scripting ---


class Permute(nn.Module):
    def __init__(self, new_order: List[int]):
        super().__init__()
        self.new_order = new_order

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.new_order)


class Reshape(nn.Module):
    def __init__(self, new_shape: List[int]):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(*self.new_shape)


class Squeeze(nn.Module):
    def __init__(self, squeeze_dim: int):
        super().__init__()
        self.squeeze_dim = squeeze_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(dim=self.squeeze_dim)


class Unsqueeze(nn.Module):
    def __init__(self, unsqueeze_dim: int):
        super().__init__()
        self.unsqueeze_dim = unsqueeze_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(dim=self.unsqueeze_dim)


class ConcatObs(nn.Module):
    def __init__(self, obs_key: str):
        super().__init__()
        self.obs_key = obs_key

    def forward(self, x: torch.Tensor, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        to_add_obs = input_dict[self.obs_key]
        if to_add_obs.dim() != x.dim():
            to_add_obs = to_add_obs.unsqueeze(1).expand(
                to_add_obs.shape[0],
                x.shape[1],
                to_add_obs.shape[-1],
            )
        return torch.cat([x, to_add_obs], dim=-1)


class MaskMultiply(nn.Module):
    def __init__(self, mask_key: str):
        super().__init__()
        self.mask_key = mask_key

    def forward(self, x: torch.Tensor, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = input_dict[self.mask_key]
        extra_needed_dims = x.dim() - mask.dim()
        mask_expanded = mask.view(*mask.shape, *((1,) * extra_needed_dims))
        return x * mask_expanded


class Select(nn.Module):
    def __init__(self, indices: int):
        super().__init__()
        self.indices = indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.indices]


class Slice(nn.Module):
    def __init__(self, start: int, end: int, step: int):
        super().__init__()
        self.start = start
        self.end = end
        self.step = step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.start : self.end : self.step]


class Encode(nn.Module):
    def __init__(self, obs_key: str, model: nn.Module):
        super().__init__()
        self.obs_key = obs_key
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ProbMask(nn.Module):
    def __init__(self, prob: float, cond_key: str | None = None):
        super().__init__()
        self.prob = prob
        self.cond_key = cond_key

    def forward(self, base_mask: torch.Tensor, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not torch.jit.is_scripting():
            if self.cond_key is not None and self.cond_key in input_dict:
                cond_mask = input_dict[self.cond_key]
                is_cond_masked = cond_mask == 0
            else:
                is_cond_masked = torch.zeros_like(base_mask, dtype=torch.bool)

            rand_mask = torch.rand_like(base_mask.float()) > self.prob
            final_mask = torch.where(is_cond_masked, torch.zeros_like(rand_mask), rand_mask)
            return final_mask
        return base_mask


# --- End Operation Modules ---


def get_params(obj) -> list[nn.Parameter]:
    """
    Gets list of params from either a list of params
    (where nothing happens) or a list of param groups
    """
    as_list = list(obj)
    if isinstance(as_list[0], Tensor):
        return as_list
    else:
        params = []
        for group in as_list:
            params = params + list(group["params"])
        return params


def weight_init(m, orthogonal=False):
    if isinstance(m, nn.Linear):
        if orthogonal:
            nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
    elif hasattr(m, "reset_parameters"):
        m.reset_parameters()


class NormObsBase(nn.Module):
    def __init__(self, config, num_in: int, num_out: int):
        super().__init__()
        self.config = config
        self.num_in = num_in
        self.num_out = num_out
        self.build_norm()

    def build_norm(self):
        if self.config.normalize_obs:
            self.running_obs_norm = RunningMeanStd(
                shape=(self.num_in,),
                device="cpu",
                clamp_value=self.config.get("norm_clamp_value"),
            )

    def forward(self, obs, *args, **kwargs):
        if torch.isnan(obs).any():
            raise ValueError("NaN in obs")
        if self.config.normalize_obs:
            # Only update obs during training
            if self.training:
                self.running_obs_norm.update(obs)
            obs = self.running_obs_norm.normalize(obs)
        if torch.isnan(obs).any():
            raise ValueError("NaN in obs")
        return obs


class Flatten(NormObsBase):
    def __init__(self, config, num_in: int, num_out: int):
        super().__init__(config, num_in, num_out)
        self.flatten = nn.Flatten()

    def forward(self, x, *args, **kwargs):
        obs = self.flatten(x)
        obs = super().forward(obs)

        if "return_norm_obs" in kwargs and kwargs["return_norm_obs"]:
            ret_dict = {"outs": obs, f"norm_{self.config.obs_key}": obs}
            return ret_dict

        return obs


class Embedding(NormObsBase):
    def __init__(self, config, num_in: int, num_out: int):
        super().__init__(config, num_in, num_out)
        self.embedding = nn.Embedding(self.num_in, self.num_out)

        if self.config.random_embedding.use_random_embeddings:
            self.random_embedding_vectors = torch.rand(
                (self.config.random_embedding.num_random_embeddings, self.num_out)
            )

    def _apply(self, fn):
        super()._apply(fn)
        if self.config.random_embedding.use_random_embeddings:
            self.random_embedding_vectors = fn(self.random_embedding_vectors)
        return self

    def forward(self, x, *args, **kwargs):
        obs = super().forward(x)

        if self.config.random_embedding.use_random_embeddings:
            embedding = self.embedding(obs * 0)  # CT hack: ensure indices within range
            embedding = self.random_embedding_vectors[
                torch.fmod(obs.view(-1), self.config.random_embedding.num_random_embeddings)
            ].reshape(embedding.shape)
        else:
            embedding = self.embedding(obs)

        if self.config.normalized_embedding:
            embedding = F.normalize(embedding, dim=-1)
        else:
            embedding = embedding

        return embedding


class RunningMeanStd(nn.Module):
    def __init__(
        self,
        epsilon: int = 1e-5,
        shape: tuple[int, ...] = (),
        device="cuda:0",
        clamp_value: float | None = None,
    ):
        """
        Calulates the running mean and std of a data stream
        https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
        :param epsilon: helps with arithmetic issues
        :param shape: the shape of the data stream's output
        """
        super().__init__()
        self.epsilon = epsilon
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64, device=device))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64, device=device))
        # self.count = epsilon
        self.register_buffer("count", torch.ones((), dtype=torch.long, device=device))
        self.clamp_value = clamp_value

    @torch.no_grad()
    def update(self, arr: torch.tensor) -> None:
        batch_mean = torch.mean(arr, dim=0)
        batch_var = torch.var(arr, dim=0, unbiased=False)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    @torch.no_grad()
    def update_from_moments(self, batch_mean: torch.tensor, batch_var: torch.tensor, batch_count: int) -> None:
        delta = batch_mean - self.mean
        new_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / new_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + torch.square(delta) * self.count * batch_count / (self.count + batch_count)
        new_var = m_2 / (self.count + batch_count)

        self.mean[:] = new_mean
        self.var[:] = new_var
        self.count.fill_(new_count)

    def maybe_clamp(self, x: Tensor):
        if self.clamp_value is None:
            return x
        else:
            return torch.clamp(x, -self.clamp_value, self.clamp_value)

    def normalize(self, arr: torch.tensor, un_norm=False) -> torch.tensor:
        if not un_norm:
            result = (arr - self.mean.float()) / torch.sqrt(self.var.float() + self.epsilon)
            result = self.maybe_clamp(result)
        else:
            result = arr * torch.sqrt(self.var.float() + self.epsilon) + self.mean.float()

        return result


class Projection(NormObsBase):
    def __init__(self, config, num_in: int, num_out: int):
        super().__init__(config, num_in, num_out)
        self.projection = nn.Linear(self.num_in, self.num_out)

    def forward(self, x, *args, **kwargs):
        obs = super().forward(x)
        obs = self.projection(obs)
        return obs
