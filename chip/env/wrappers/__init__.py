from chip.env.wrappers.runtime_control_wrapper import RuntimeControlWrapper
from chip.env.wrappers.scene_image_renderer import SceneImageRenderer as SceneImageRenderer
from chip.env.wrappers.streaming_video_recorder import StreamingRecordVideo as StreamingRecordVideo
from chip.env.wrappers.task_eval_wrapper import TaskEvalWrapper
from chip.env.wrappers.tracking_eval_wrapper import TrackingEvalWrapper
from chip.env.wrappers.z_action_wrapper import ZActionWrapper


def wrap_env(env, env_cfg, agent_cfg):
    z_action = agent_cfg["params"]["network"].get("z_action", None)
    if z_action:
        env = ZActionWrapper(env, z_action["dim"], z_action["type"])

    tracking_eval = agent_cfg["params"].get("config", {}).get("tracking_eval", None)
    task_eval = agent_cfg["params"].get("config", {}).get("task_eval", None)
    if tracking_eval and tracking_eval.get("enabled", False) and task_eval and task_eval.get("enabled", False):
        raise ValueError("tracking_eval and task_eval cannot be enabled at the same time.")

    if tracking_eval and tracking_eval.get("enabled", False):
        env = TrackingEvalWrapper(env, tracking_eval)

    if task_eval and task_eval.get("enabled", False):
        env = TaskEvalWrapper(env, task_eval)

    runtime_control = agent_cfg["params"].get("config", {}).get("runtime_control", None)
    if runtime_control and runtime_control.get("enabled", False):
        env = RuntimeControlWrapper(env, runtime_control)

    return env
