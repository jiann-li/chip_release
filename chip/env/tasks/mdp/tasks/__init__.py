"""Task definitions for multi-task RL.

This module exports task classes and configurations, and registers them
with the TaskManager's task registry.
"""

# Register tasks with the TaskManager registry
from ..task_manager import register_task
from .base_task import (
    BaseTask,
    BaseTaskCfg,
    CompositeTask,
    CompositeTaskCfg,
    CompositionMode,
    ParallelSuccessCondition,
)
from .move_object import (
    SceneChainedTask,
    SceneChainedTaskCfg,
    SceneChainPhaseCfg,
    SceneMoveObjectTask,
    SceneMoveObjectTaskCfg,
    SceneNavigateMoveObjectTask,
    SceneNavigateMoveObjectTaskCfg,
)
from .object_manipulation import (
    SceneCarryObjectTask,
    SceneCarryObjectTaskCfg,
    SceneNavigateToObjectTask,
    SceneNavigateToObjectTaskCfg,
    SceneObjectMovingTask,
    SceneObjectMovingTaskCfg,
    ScenePickObjectTask,
    ScenePickObjectTaskCfg,
    ScenePlaceObjectTask,
    ScenePlaceObjectTaskCfg,
)
from .scene_navigation import (
    SceneNavigationTask,
    SceneNavigationTaskCfg,
)

register_task(SceneNavigationTaskCfg, SceneNavigationTask)
register_task(SceneMoveObjectTaskCfg, SceneMoveObjectTask)
register_task(SceneChainedTaskCfg, SceneChainedTask)
register_task(SceneNavigateToObjectTaskCfg, SceneNavigateToObjectTask)
register_task(ScenePickObjectTaskCfg, ScenePickObjectTask)
register_task(SceneCarryObjectTaskCfg, SceneCarryObjectTask)
register_task(ScenePlaceObjectTaskCfg, ScenePlaceObjectTask)
register_task(SceneObjectMovingTaskCfg, SceneObjectMovingTask)
register_task(SceneNavigateMoveObjectTaskCfg, SceneNavigateMoveObjectTask)

__all__ = [
    # Base
    "BaseTask",
    "BaseTaskCfg",
    "CompositeTask",
    "CompositeTaskCfg",
    "CompositionMode",
    "ParallelSuccessCondition",
    # Scene Navigation
    "SceneNavigationTask",
    "SceneNavigationTaskCfg",
    # Scene Move Object
    "SceneMoveObjectTask",
    "SceneMoveObjectTaskCfg",
    # Scene Chained Task
    "SceneChainPhaseCfg",
    "SceneChainedTask",
    "SceneChainedTaskCfg",
    # Object Manipulation
    "SceneNavigateToObjectTask",
    "SceneNavigateToObjectTaskCfg",
    "ScenePickObjectTask",
    "ScenePickObjectTaskCfg",
    "SceneCarryObjectTask",
    "SceneCarryObjectTaskCfg",
    "ScenePlaceObjectTask",
    "ScenePlaceObjectTaskCfg",
    "SceneObjectMovingTask",
    "SceneObjectMovingTaskCfg",
    # Scene Navigate + Move Object
    "SceneNavigateMoveObjectTask",
    "SceneNavigateMoveObjectTaskCfg",
]
