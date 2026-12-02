import math

import torch

import chip.env.tasks.utils.math as math_utils


def uniform_noise(data: torch.Tensor, n_min, n_max) -> torch.Tensor:
    return data + math_utils.sample_uniform(n_min, n_max, data.shape, data.device)


def gaussian_noise(data: torch.Tensor, std: float | torch.Tensor) -> torch.Tensor:
    """Add Gaussian noise to tensor.

    Args:
        data: Input tensor.
        std: Standard deviation of the noise. Can be a scalar or tensor.

    Returns:
        Tensor with Gaussian noise added.
    """
    return data + torch.randn_like(data) * std


class OUNoise:
    def __init__(self, value, theta, sigma, dt):
        self._theta = theta
        self._sigma = sigma
        self._dt = dt
        self._sqrt_dt = math.sqrt(self._dt)

        self.noise = torch.zeros_like(value)

    def reset(self, env_ids):
        self.noise[env_ids] = 0

    def sample(self):
        self.noise += -self._theta * self.noise * self._dt + self._sigma * self._sqrt_dt * torch.randn_like(self.noise)
        return self.noise
