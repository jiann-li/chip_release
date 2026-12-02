"""Observation features module.

This module provides a generic ObservationManager and reusable observation features
that can be used across different tasks. Features access the environment directly
without tight coupling to specific command systems.

Naming conventions:
- Motion*: Features that require motion commands (env.command)
- Scene*: Features that use scene_manager
- Task*: Features that use task-specific buffers
"""

from chip.env.tasks.mdp.observations.base_feature import (
    ROTATION_DIMS,
    ObservationFeature,
    ObservationFeatureCfg,
)
from chip.env.tasks.mdp.observations.clip_features import (
    MotionClipTextEmbeddingFeature,
    MotionClipTextEmbeddingFeatureCfg,
    RuntimeClipTextCfg,
    RuntimeClipTextEmbeddingFeature,
    RuntimeClipTextEmbeddingFeatureCfg,
)
from chip.env.tasks.mdp.observations.depth_features import DepthMapFeature, DepthMapFeatureCfg
from chip.env.tasks.mdp.observations.object_features import (
    AggregateObjectBPSFeature,
    AggregateObjectBPSFeatureCfg,
    AggregateObjectIGFeature,
    AggregateObjectIGFeatureCfg,
    AggregateObjectStateFeature,
    AggregateObjectStateFeatureCfg,
    AggregateObjectTargetLocationFeature,
    AggregateObjectTargetLocationFeatureCfg,
    ObjectBPSFeature,
    ObjectBPSFeatureCfg,
    ObjectIGFeature,
    ObjectIGFeatureCfg,
    ObjectStateEstimatedFeature,
    ObjectStateEstimatedFeatureCfg,
    ObjectStateFeature,
    ObjectStateFeatureCfg,
)
from chip.env.tasks.mdp.observations.observation_manager import (
    MaskingStrategy,
    ObservationManager,
    ObservationManagerCfg,
)
from chip.env.tasks.mdp.observations.prop_history_feature import (
    PropHistoryFeature,
    PropHistoryFeatureCfg,
    PropKeyframesFeature,
    PropKeyframesFeatureCfg,
)
from chip.env.tasks.mdp.observations.scene_features import (
    MotionHeightmapFeature,
    MotionHeightmapFeatureCfg,
    SceneHeightmapFeature,
    SceneHeightmapFeatureCfg,
)
from chip.env.tasks.mdp.observations.stride_features import (
    AggregateStrideObjectFutureFeature,
    AggregateStrideObjectFutureFeatureCfg,
    AggregateStrideObjectStateFeature,
    AggregateStrideObjectStateFeatureCfg,
    StrideFutureFeature,
    StrideFutureFeatureCfg,
    StrideObjectFutureFeature,
    StrideObjectFutureFeatureCfg,
    StrideObjectStateFeature,
    StrideObjectStateFeatureCfg,
    StridePropFeature,
    StridePropFeatureCfg,
)
from chip.env.tasks.mdp.observations.target_features import (
    AggregateMotionObjectTargetLocationFeature,
    AggregateMotionObjectTargetLocationFeatureCfg,
    MotionObjectTargetLocationFeature,
    MotionObjectTargetLocationFeatureCfg,
    MotionTargetLocationFeature,
    MotionTargetLocationFeatureCfg,
    TargetLocationFeature,
    TargetLocationFeatureCfg,
)
from chip.env.tasks.mdp.observations.velocity_features import (
    MotionVelocityFeature,
    MotionVelocityFeatureCfg,
    TaskVelocityCommandFeature,
    TaskVelocityCommandFeatureCfg,
)
from chip.env.tasks.mdp.observations.waypoint_features import (
    AggregateMotionObjectWaypointsFeature,
    AggregateMotionObjectWaypointsFeatureCfg,
    MotionObjectWaypointsFeature,
    MotionObjectWaypointsFeatureCfg,
    MotionWaypointsFeature,
    MotionWaypointsFeatureCfg,
)

__all__ = [
    # Base
    "ObservationFeature",
    "ObservationFeatureCfg",
    "ROTATION_DIMS",
    # Depth-camera features
    "DepthMapFeature",
    "DepthMapFeatureCfg",
    # Manager
    "MaskingStrategy",
    "ObservationManager",
    "ObservationManagerCfg",
    # Motion-based features (require env.command)
    "MotionClipTextEmbeddingFeature",
    "MotionClipTextEmbeddingFeatureCfg",
    "RuntimeClipTextCfg",
    "RuntimeClipTextEmbeddingFeature",
    "RuntimeClipTextEmbeddingFeatureCfg",
    "MotionVelocityFeature",
    "MotionVelocityFeatureCfg",
    "TaskVelocityCommandFeature",
    "TaskVelocityCommandFeatureCfg",
    "MotionWaypointsFeature",
    "MotionWaypointsFeatureCfg",
    "MotionObjectWaypointsFeature",
    "MotionObjectWaypointsFeatureCfg",
    "AggregateMotionObjectWaypointsFeature",
    "AggregateMotionObjectWaypointsFeatureCfg",
    "MotionTargetLocationFeature",
    "MotionTargetLocationFeatureCfg",
    "MotionObjectTargetLocationFeature",
    "MotionObjectTargetLocationFeatureCfg",
    "AggregateMotionObjectTargetLocationFeature",
    "AggregateMotionObjectTargetLocationFeatureCfg",
    "MotionHeightmapFeature",
    "MotionHeightmapFeatureCfg",
    # Proprioception features
    "PropKeyframesFeature",
    "PropKeyframesFeatureCfg",
    "PropHistoryFeature",
    "PropHistoryFeatureCfg",
    # Stride-based features (updated every N steps)
    "StrideFutureFeature",
    "StrideFutureFeatureCfg",
    "StridePropFeature",
    "StridePropFeatureCfg",
    "StrideObjectStateFeature",
    "StrideObjectStateFeatureCfg",
    "StrideObjectFutureFeature",
    "StrideObjectFutureFeatureCfg",
    "AggregateStrideObjectStateFeature",
    "AggregateStrideObjectStateFeatureCfg",
    "AggregateStrideObjectFutureFeature",
    "AggregateStrideObjectFutureFeatureCfg",
    # Scene/Task-based features (no motion command required)
    "SceneHeightmapFeature",
    "SceneHeightmapFeatureCfg",
    "TargetLocationFeature",
    "TargetLocationFeatureCfg",
    # Object-based features (require env.scene_manager)
    "AggregateObjectStateFeature",
    "AggregateObjectStateFeatureCfg",
    "AggregateObjectIGFeature",
    "AggregateObjectIGFeatureCfg",
    "AggregateObjectBPSFeature",
    "AggregateObjectBPSFeatureCfg",
    "AggregateObjectTargetLocationFeature",
    "AggregateObjectTargetLocationFeatureCfg",
    "ObjectStateFeature",
    "ObjectStateFeatureCfg",
    "ObjectStateEstimatedFeature",
    "ObjectStateEstimatedFeatureCfg",
    "ObjectIGFeature",
    "ObjectIGFeatureCfg",
    "ObjectBPSFeature",
    "ObjectBPSFeatureCfg",
]
