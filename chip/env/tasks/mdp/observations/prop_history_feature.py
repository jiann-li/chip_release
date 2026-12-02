"""Proprioception history observation features.

This module provides observation features that maintain a history of proprioceptive
states and return either sparse key frames or a dense recent history window.
"""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations.base_feature import (
    ObservationFeature,
    ObservationFeatureCfg,
)


@configclass
class PropKeyframesFeatureCfg(ObservationFeatureCfg):
    """Configuration for proprioception keyframe history feature.

    Maintains a buffer of past proprioceptive states and returns selected frames.
    Requires env.current_prop_state to be updated before observation computation.
    """

    name: str = "prop_keyframes"
    """Name of the feature."""

    key_frames: list[int] = [0]
    """List of history indices to include in observation. 0 is current frame, 1 is previous, etc."""

    num_prop_state: int | None = None
    """Dimension of the proprioceptive state. If None, uses env.cfg.num_prop_state."""

    dropout_prob: float = 0.0
    """Probability of dropping (zeroing out) a history frame during training."""

    def get_dim(self) -> int:
        """Get feature dimension: num_key_frames * num_prop_state."""
        if self.num_prop_state is not None:
            return len(self.key_frames) * self.num_prop_state
        raise ValueError("num_prop_state must be specified in config to get dimension.")


class PropKeyframesFeature(ObservationFeature):
    """Proprioception keyframe history feature.

    Maintains a ring buffer (or shifting buffer) of proprioceptive states.
    Reads `env.current_prop_state` at each step.
    """

    def __init__(self, cfg: PropKeyframesFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: PropKeyframesFeatureCfg = cfg

        # Determine state dimension
        if self.cfg.num_prop_state is not None:
            self._state_dim = self.cfg.num_prop_state
        elif hasattr(self.env.cfg, "num_prop_state"):
            self._state_dim = self.env.cfg.num_prop_state
        else:
            raise ValueError("num_prop_state not found in feature config or env config.")

        # Determine buffer size needed
        self._max_history = max(self.cfg.key_frames) + 1

        # Initialize history buffer
        # Shape: (num_envs, max_history, state_dim)
        self._history_buf = torch.zeros(
            self.num_envs,
            self._max_history,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def get_dim(self) -> int:
        return len(self.cfg.key_frames) * self._state_dim

    def _compute_feature(self) -> torch.Tensor:
        """Update history buffer and return key frames."""
        # Get current prop state from env
        # Assumes env has 'current_prop_state' updated in _get_observations BEFORE this is called.
        if not hasattr(self.env, "current_prop_state"):
            raise ValueError("env.current_prop_state not found. Ensure it is set before observation computation.")
        else:
            current_prop = self.env.current_prop_state

        # Update buffer: shift right and insert new at 0
        # This implementation shifts every step. For very large buffers, ring buffer is better,
        # but for small history (e.g. 50-100 frames), shifting is fast on GPU.
        self._history_buf = torch.cat([current_prop.unsqueeze(1), self._history_buf[:, :-1]], dim=1)

        # Select key frames
        # key_frames is list of indices [t, t-k1, t-k2...] where 0 is current.
        # history_buf[0] is current.
        # selected_frames: (num_envs, num_frames, state_dim)
        selected_frames = self._history_buf[:, self.cfg.key_frames]

        # Apply dropout during training
        if self.cfg.dropout_prob > 0.0:
            num_frames = len(self.cfg.key_frames)
            # Independent dropout for each frame: (num_envs, num_frames)
            keep_prob = 1.0 - self.cfg.dropout_prob
            dropout_mask = torch.bernoulli(torch.full((self.num_envs, num_frames), keep_prob, device=self.device))

            # Expand mask to state dim: (num_envs, num_frames, state_dim)
            dropout_mask = dropout_mask.unsqueeze(-1)

            selected_frames = selected_frames * dropout_mask

        # Flatten: (num_envs, num_frames * state_dim)
        return selected_frames.reshape(self.num_envs, -1)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset history buffer for specified envs."""
        self._history_buf[env_ids] = 0.0


@configclass
class PropHistoryFeatureCfg(ObservationFeatureCfg):
    """Configuration for dense proprioception history feature.

    Maintains a buffer of past proprioceptive states and returns the most recent
    `history_length` frames in chronological order:
    `[prop_{t-L+1}, ..., prop_t]`.
    """

    name: str = "prop_hist"
    """Name of the feature."""

    history_length: int = 1
    """Number of most recent proprioceptive frames to return."""

    num_prop_state: int | None = None
    """Dimension of the proprioceptive state. If None, uses env.cfg.num_prop_state."""

    def get_dim(self) -> int:
        """Get feature dimension: history_length * num_prop_state."""
        if self.history_length <= 0:
            raise ValueError("history_length must be positive.")
        if self.num_prop_state is not None:
            return self.history_length * self.num_prop_state
        raise ValueError("num_prop_state must be specified in config to get dimension.")


class PropHistoryFeature(ObservationFeature):
    """Dense proprioception history feature.

    Maintains a shifting buffer of proprioceptive states and returns the most
    recent `history_length` frames in chronological order.
    """

    def __init__(self, cfg: PropHistoryFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: PropHistoryFeatureCfg = cfg

        if self.cfg.history_length <= 0:
            raise ValueError("history_length must be positive.")

        if self.cfg.num_prop_state is not None:
            self._state_dim = self.cfg.num_prop_state
        elif hasattr(self.env.cfg, "num_prop_state"):
            self._state_dim = self.env.cfg.num_prop_state
        else:
            raise ValueError("num_prop_state not found in feature config or env config.")

        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.history_length,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def get_dim(self) -> int:
        return self.cfg.history_length * self._state_dim

    def _compute_feature(self) -> torch.Tensor:
        """Update history buffer and return dense recent history.

        Returns a flattened tensor corresponding to
        `[prop_{t-L+1}, ..., prop_t]`.
        """
        if not hasattr(self.env, "current_prop_state"):
            raise ValueError("env.current_prop_state not found. Ensure it is set before observation computation.")

        current_prop = self.env.current_prop_state

        self._history_buf = torch.cat([current_prop.unsqueeze(1), self._history_buf[:, :-1]], dim=1)

        # Internal buffer is newest-first; reverse to chronological order.
        dense_history = torch.flip(self._history_buf, dims=[1])

        return dense_history.reshape(self.num_envs, -1)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset history buffer for specified envs."""
        self._history_buf[env_ids] = 0.0
