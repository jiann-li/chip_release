"""Observation Manager for composing observation features.

This module provides the ObservationManager class that manages multiple
observation features and computes them on demand.
"""

from dataclasses import field
from enum import Enum

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations.base_feature import ObservationFeature, ObservationFeatureCfg


class MaskingStrategy(Enum):
    """Masking strategy for observation features."""

    NONE = "none"
    """No random masking (only validity masks)."""

    INDEPENDENT = "independent"
    """Each feature is masked independently with its own mask_prob."""

    CARDINALITY_UNIFORM = "cardinality_uniform"
    """Sample number of features to mask uniformly, then select which ones."""


@configclass
class ObservationManagerCfg:
    """Configuration for ObservationManager."""

    features: list[ObservationFeatureCfg] = field(default_factory=list)
    """List of feature configurations."""

    masking_strategy: MaskingStrategy = MaskingStrategy.INDEPENDENT
    """Strategy for masking features."""

    mask_prob: float = 0.0
    """Global mask probability (used by some strategies)."""

    max_masked_features: int = -1
    """Maximum number of features to mask (-1 for unlimited, used by cardinality strategies)."""


class ObservationManager:
    """Manages observation features for any task.

    This class provides a generic way to compose multiple observation features
    and compute them on demand. Features are created lazily when initialize() is
    called, allowing the manager to be created before all dependencies (like
    motion commands) are available.

    Example:
        >>> cfg = ObservationManagerCfg(
        ...     features=[
        ...         LocalLinearVelocityFeatureCfg(name="velocity"),
        ...         WaypointsFeatureCfg(name="waypoints", num_waypoints=5),
        ...     ]
        ... )
        >>> manager = ObservationManager(cfg, env)
        >>> # Later, after motion commands are set up:
        >>> manager.initialize()
        >>> observations = manager.compute()
        >>> # observations = {"velocity": tensor(...), "velocity_mask": tensor(...), ...}
    """

    def __init__(self, cfg: ObservationManagerCfg, env: DirectRLEnv, owner_task=None):
        """Initialize the observation manager (stores config, does not create features).

        Features are created lazily when initialize() is called, allowing the
        manager to be instantiated before motion commands exist.

        Args:
            cfg: Configuration for the observation manager
            env: Reference to the environment
            owner_task: Optional reference to the task that owns this manager.
                        Features can use this to access task-specific data.
        """
        self.cfg = cfg
        self.env = env
        self.owner_task = owner_task
        self.features: dict[str, ObservationFeature] = {}
        self._initialized = False

        # Compute total dimension from config (doesn't require feature instances)
        self._total_dim = sum(feature_cfg.get_numel() for feature_cfg in cfg.features if feature_cfg.enabled)

        print(f"[ObservationManager] Created with {len(cfg.features)} feature configs")
        print(f"[ObservationManager] Total dimension: {self._total_dim}")

    def initialize(self):
        """Create feature instances from configuration.

        This should be called after all dependencies (e.g., motion commands)
        are available in the environment.
        """
        if self._initialized:
            return

        # Create features from configuration
        for feature_cfg in self.cfg.features:
            if feature_cfg.enabled:
                feature = self._create_feature(feature_cfg)
                if feature is not None:
                    self.features[feature_cfg.name] = feature

        self._initialized = True

        # Log initialization
        print(f"[ObservationManager] Initialized {len(self.features)} features:")
        for name, feature in self.features.items():
            print(f"  - {name}: shape={feature.get_dim()}")

    def compute(self) -> dict[str, torch.Tensor]:
        """Compute all enabled features.

        Returns:
            dict[str, torch.Tensor]: Mapping from feature name to feature tensor.
                Also includes "{name}_mask" for each feature.

        Raises:
            RuntimeError: If initialize() has not been called.
        """
        if not self._initialized:
            raise RuntimeError(
                "ObservationManager.compute() called before initialize(). "
                "Call initialize() after motion commands are set up."
            )

        # Compute raw features and collect validity masks
        raw_features = {}
        validity_masks = {}
        for name, feature in self.features.items():
            raw_features[name] = feature.compute()  # This updates feature.validity_mask
            # Get validity mask (1 = data valid, 0 = data invalid)
            validity_masks[name] = feature.validity_mask.clone()

        # Generate random masks based on strategy
        random_masks = self._generate_random_masks(list(self.features.keys()))

        # Combine validity and random masks, apply to features
        result = {}
        for name, feature in self.features.items():
            # Final mask = validity_mask * random_mask
            final_mask = validity_masks[name] * random_masks[name]
            feature.mask = final_mask

            # Broadcast the per-environment mask across vector or image feature dimensions.
            raw_feature = raw_features[name]
            mask_shape = (self.env.num_envs,) + (1,) * (raw_feature.ndim - 1)
            result[name] = raw_feature * final_mask.reshape(mask_shape)
            result[f"{name}_mask"] = final_mask

        return result

    def _generate_random_masks(self, feature_names: list[str]) -> dict[str, torch.Tensor]:
        """Generate random masks for features based on masking strategy.

        Args:
            feature_names: List of feature names to generate masks for

        Returns:
            dict[str, torch.Tensor]: Mapping from feature name to random mask (num_envs, 1)
        """
        num_envs = self.env.num_envs
        device = self.env.device
        num_features = len(feature_names)

        # Initialize all masks to 1 (unmasked)
        masks = {name: torch.ones(num_envs, 1, device=device, dtype=torch.bool) for name in feature_names}

        if self.cfg.masking_strategy == MaskingStrategy.NONE:
            # No random masking
            return masks

        elif self.cfg.masking_strategy == MaskingStrategy.INDEPENDENT:
            # Each feature masked independently with its own mask_prob
            for name in feature_names:
                feature_cfg = self.features[name].cfg
                if feature_cfg.mask_prob > 0.0:
                    probs = torch.ones(num_envs, 1, device=device) * (1.0 - feature_cfg.mask_prob)
                    masks[name] = torch.bernoulli(probs).bool()
            return masks

        elif self.cfg.masking_strategy == MaskingStrategy.CARDINALITY_UNIFORM:
            # Sample number of features to mask uniformly from [0, max_masked]
            max_masked = self.cfg.max_masked_features
            if max_masked < 0:
                max_masked = num_features
            max_masked = min(max_masked, num_features)

            # For each env, sample how many features to mask
            # k ~ Uniform(0, max_masked)
            k = torch.randint(0, max_masked + 1, (num_envs,), device=device)

            # For each env, randomly select k features to mask
            # Generate random scores for each feature, mask top-k
            scores = torch.rand(num_envs, num_features, device=device)

            # Get indices that would sort scores in descending order
            _, sorted_indices = torch.sort(scores, dim=1, descending=True)

            # Create mask: feature is masked if its rank < k
            ranks = torch.zeros_like(sorted_indices)
            ranks.scatter_(1, sorted_indices, torch.arange(num_features, device=device).expand(num_envs, -1))

            # mask_matrix[i, j] = 1 if feature j should be UNMASKED in env i
            mask_matrix = ranks >= k.unsqueeze(1)

            # Convert to dict
            for idx, name in enumerate(feature_names):
                masks[name] = mask_matrix[:, idx : idx + 1]

            return masks

        else:
            return masks

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset features for specified environments.

        This resets any internal state (e.g., history buffers) in features
        that maintain state across timesteps.

        Args:
            env_ids: Environment indices to reset
        """
        if not self._initialized:
            return

        for feature in self.features.values():
            feature.reset(env_ids)

    def get_total_dim(self) -> int:
        """Get the total dimension of all features combined.

        Returns:
            int: Total feature dimension
        """
        return self._total_dim

    def get_feature(self, name: str) -> ObservationFeature | None:
        """Get a specific feature instance by name.

        Args:
            name: Name of the feature

        Returns:
            ObservationFeature: Feature instance, or None if not found
        """
        return self.features.get(name)

    def get_feature_tensor(self, name: str) -> torch.Tensor | None:
        """Get a specific feature tensor by name.

        Args:
            name: Name of the feature

        Returns:
            torch.Tensor: Feature tensor, or None if not found
        """
        feature = self.features.get(name)
        if feature is not None:
            return feature.compute()
        return None

    def set_debug_vis(self, enabled: bool):
        """Set debug visualization state for all features.

        Args:
            enabled: Whether to enable debug visualization
        """
        for feature in self.features.values():
            feature.set_debug_vis(enabled)

    def visualize(self):
        """Visualize all features."""
        for feature in self.features.values():
            feature.visualize()

    def _create_feature(self, cfg: ObservationFeatureCfg) -> ObservationFeature | None:
        """Factory method to create a feature instance from its config.

        Args:
            cfg: Feature configuration

        Returns:
            ObservationFeature: Feature instance, or None if type not recognized
        """
        from chip.env.tasks.mdp.observations import (
            AggregateMotionObjectTargetLocationFeature,
            AggregateMotionObjectTargetLocationFeatureCfg,
            AggregateObjectBPSFeature,
            AggregateObjectBPSFeatureCfg,
            AggregateObjectIGFeature,
            AggregateObjectIGFeatureCfg,
            AggregateObjectStateFeature,
            AggregateObjectStateFeatureCfg,
            AggregateObjectTargetLocationFeature,
            AggregateObjectTargetLocationFeatureCfg,
            AggregateStrideObjectFutureFeature,
            AggregateStrideObjectFutureFeatureCfg,
            AggregateStrideObjectStateFeature,
            AggregateStrideObjectStateFeatureCfg,
            DepthMapFeature,
            DepthMapFeatureCfg,
            MotionClipTextEmbeddingFeature,
            MotionClipTextEmbeddingFeatureCfg,
            MotionHeightmapFeature,
            MotionHeightmapFeatureCfg,
            MotionObjectTargetLocationFeature,
            MotionObjectTargetLocationFeatureCfg,
            MotionObjectWaypointsFeature,
            MotionObjectWaypointsFeatureCfg,
            MotionTargetLocationFeature,
            MotionTargetLocationFeatureCfg,
            MotionVelocityFeature,
            MotionVelocityFeatureCfg,
            MotionWaypointsFeature,
            MotionWaypointsFeatureCfg,
            ObjectBPSFeature,
            ObjectBPSFeatureCfg,
            ObjectIGFeature,
            ObjectIGFeatureCfg,
            ObjectStateEstimatedFeature,
            ObjectStateEstimatedFeatureCfg,
            ObjectStateFeature,
            ObjectStateFeatureCfg,
            PropHistoryFeature,
            PropHistoryFeatureCfg,
            PropKeyframesFeature,
            PropKeyframesFeatureCfg,
            RuntimeClipTextEmbeddingFeature,
            RuntimeClipTextEmbeddingFeatureCfg,
            SceneHeightmapFeature,
            SceneHeightmapFeatureCfg,
            StrideFutureFeature,
            StrideFutureFeatureCfg,
            StrideObjectFutureFeature,
            StrideObjectFutureFeatureCfg,
            StrideObjectStateFeature,
            StrideObjectStateFeatureCfg,
            StridePropFeature,
            StridePropFeatureCfg,
            TargetLocationFeature,
            TargetLocationFeatureCfg,
            TaskVelocityCommandFeature,
            TaskVelocityCommandFeatureCfg,
        )

        # Feature type mapping
        FEATURE_MAP = {
            # Proprioception-based features
            PropKeyframesFeatureCfg: PropKeyframesFeature,
            PropHistoryFeatureCfg: PropHistoryFeature,
            # Sensor-based features
            DepthMapFeatureCfg: DepthMapFeature,
            # Motion-based features (require env.command)
            MotionClipTextEmbeddingFeatureCfg: MotionClipTextEmbeddingFeature,
            RuntimeClipTextEmbeddingFeatureCfg: RuntimeClipTextEmbeddingFeature,
            MotionVelocityFeatureCfg: MotionVelocityFeature,
            # Task-based velocity command (from task buffers)
            TaskVelocityCommandFeatureCfg: TaskVelocityCommandFeature,
            MotionWaypointsFeatureCfg: MotionWaypointsFeature,
            MotionObjectWaypointsFeatureCfg: MotionObjectWaypointsFeature,
            MotionTargetLocationFeatureCfg: MotionTargetLocationFeature,
            MotionObjectTargetLocationFeatureCfg: MotionObjectTargetLocationFeature,
            AggregateMotionObjectTargetLocationFeatureCfg: AggregateMotionObjectTargetLocationFeature,
            MotionHeightmapFeatureCfg: MotionHeightmapFeature,
            # Scene/Task-based features (no motion command required)
            SceneHeightmapFeatureCfg: SceneHeightmapFeature,
            TargetLocationFeatureCfg: TargetLocationFeature,
            # Object-based features (require env.scene_manager)
            AggregateObjectStateFeatureCfg: AggregateObjectStateFeature,
            AggregateObjectIGFeatureCfg: AggregateObjectIGFeature,
            AggregateObjectBPSFeatureCfg: AggregateObjectBPSFeature,
            AggregateObjectTargetLocationFeatureCfg: AggregateObjectTargetLocationFeature,
            ObjectStateFeatureCfg: ObjectStateFeature,
            ObjectStateEstimatedFeatureCfg: ObjectStateEstimatedFeature,
            ObjectIGFeatureCfg: ObjectIGFeature,
            ObjectBPSFeatureCfg: ObjectBPSFeature,
            # Stride-based features (updated every N steps)
            StrideFutureFeatureCfg: StrideFutureFeature,
            StridePropFeatureCfg: StridePropFeature,
            StrideObjectStateFeatureCfg: StrideObjectStateFeature,
            StrideObjectFutureFeatureCfg: StrideObjectFutureFeature,
            AggregateStrideObjectStateFeatureCfg: AggregateStrideObjectStateFeature,
            AggregateStrideObjectFutureFeatureCfg: AggregateStrideObjectFutureFeature,
        }

        feature_class = FEATURE_MAP.get(type(cfg))
        if feature_class is not None:
            return feature_class(cfg, self.env, owner_task=self.owner_task)
        else:
            print(f"[WARNING] Unknown feature config type: {type(cfg)}")
            return None
