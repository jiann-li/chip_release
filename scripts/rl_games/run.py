# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E402

"""Script to train RL agent with RL-Games."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
from typing import Callable

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RL-Games.")
parser.add_argument("--test", action="store_true", default=False, help="Run trained policy, no training.")
parser.add_argument(
    "--eval_episodes",
    type=int,
    default=None,
    help="Evaluate exactly this many task episodes and report success/failure rates.",
)
parser.add_argument("--eval_task", type=str, default=None, help="Task name used to classify evaluation outcomes.")
parser.add_argument(
    "--eval_print_interval",
    type=int,
    default=100,
    help="Print task-evaluation progress every N episodes; 0 disables periodic output.",
)
parser.add_argument(
    "--eval_output_dir", type=str, default=None, help="Directory for task-evaluation CSV and JSON results."
)
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument(
    "--video_raw_frames",
    action="store_true",
    default=False,
    help="Save rendered video frames as PNG files alongside recorded videos.",
)
parser.add_argument("--video_mp4_width", type=int, default=1280, help="Width of the recorded viewport panel.")
parser.add_argument(
    "--video_mp4_height",
    type=int,
    default=720,
    help="Shared height of MP4 panels; the final width follows the stream aspect ratios.",
)
parser.add_argument("--video_raw_width", type=int, default=3840, help="Width of the raw viewport panel.")
parser.add_argument(
    "--video_raw_height",
    type=int,
    default=2160,
    help="Shared height of raw panels; the final width follows the stream aspect ratios.",
)
parser.add_argument(
    "--video_raw_frame_stride",
    type=int,
    default=1,
    help="Save one raw PNG frame every N rendered frames.",
)
parser.add_argument(
    "--video_dlss_mode",
    type=int,
    choices=[0, 1, 2, 3],
    default=0,
    help="DLSS mode for capture runs: 0=Performance, 1=Balanced, 2=Quality, 3=Auto.",
)
parser.add_argument("--video_interval", type=int, default=1, help="Record video every N episodes.")
parser.add_argument("--runtime_control", action="store_true", default=False, help="Enable browser runtime controls.")
parser.add_argument("--runtime_control_host", type=str, default="127.0.0.1", help="Runtime control server host.")
parser.add_argument("--runtime_control_port", type=int, default=8772, help="Runtime control server port.")
parser.add_argument("--runtime_control_width", type=int, default=1280, help="Width of runtime control render frames.")
parser.add_argument("--runtime_control_height", type=int, default=720, help="Height of runtime control render frames.")
parser.add_argument(
    "--runtime_control_4k", action="store_true", default=False, help="Use 3840x2160 runtime control rendering."
)
parser.add_argument(
    "--runtime_control_stream_format",
    type=str,
    choices=["jpeg", "png"],
    default="jpeg",
    help="Image format served by the runtime control live stream.",
)
parser.add_argument(
    "--runtime_control_jpeg_quality",
    type=int,
    default=70,
    help="JPEG quality for the runtime control live stream when using jpeg format.",
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--std", type=float, default=None, help="Std used for the actor network")
parser.add_argument("--export", action="store_true", default=False, help="Export policy as onnx/pt model.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--log_root_path", type=str, default="", help="Specify output directory.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--sigma", type=str, default=None, help="The policy's initial standard deviation.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--cfg_train", type=str, default="rl_games_cfg_entry_point", help="RL-Games config entry point.")
parser.add_argument("--cfg_file", type=str, default="", help="Specify reference motion file")
parser.add_argument(
    "--pretrained_model_checkpoint", type=str, default="", help="Path to the saved weights for the pretrained model."
)
parser.add_argument(
    "--full_experiment_name", type=str, default="", help="Path to the saved weights for the pretrained model."
)
parser.add_argument(
    "--oracle_model_checkpoint0",
    type=str,
    default="",
    help="Path to the saved weights for the pretrained oracle model.",
)
parser.add_argument("--wandb", action="store_true", default=False, help="Enable Weights and Biases logging.")
parser.add_argument("--wandb-project-name", type=str, default=None, help="the wandb's project name")
parser.add_argument("--wandb-entity", type=str, default=None, help="the entity (team) of wandb's project")
parser.add_argument("--wandb-name", type=str, default=None, help="the name of wandb's run")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
app_launcher_kwargs = {}
if args_cli.video or args_cli.video_raw_frames:
    args_cli.enable_cameras = True
    render_width = args_cli.video_raw_width if args_cli.video_raw_frames else args_cli.video_mp4_width
    render_height = args_cli.video_raw_height if args_cli.video_raw_frames else args_cli.video_mp4_height
    app_launcher_kwargs.update(width=render_width, height=render_height)
elif args_cli.runtime_control:
    args_cli.enable_cameras = True
    runtime_width = 3840 if args_cli.runtime_control_4k else args_cli.runtime_control_width
    runtime_height = 2160 if args_cli.runtime_control_4k else args_cli.runtime_control_height
    app_launcher_kwargs.update(width=runtime_width, height=runtime_height)

# clear out sys.argv for Hydra
# disable hydra's default output directory creation
sys.argv = [sys.argv[0]] + hydra_args + ["hydra.run.dir=.", "hydra.output_subdir=null"]

# launch omniverse app
app_launcher = AppLauncher(args_cli, **app_launcher_kwargs)
simulation_app = app_launcher.app

# suppress noisy warnings after app is launched
import carb

carb.settings.get_settings().set("/log/level", "error")

"""Rest everything follows."""

import json
import os
import random
from datetime import datetime

import gymnasium as gym
import numpy as np
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils.hydra import hydra_task_config
from omegaconf import OmegaConf
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

import chip.env.tasks  # noqa: F401
from chip import PROJECT_ROOT_DIR
from chip.env.wrappers import SceneImageRenderer, StreamingRecordVideo, wrap_env
from chip.env.wrappers.rl_gpu_env import RlGamesGpuEnv
from chip.env.wrappers.runtime_control_wrapper import RuntimeControlWrapper
from chip.learning import batch_dagger_agent, batch_ppo_agent, batch_ppo_player
from chip.learning.algo_observer import IsaacAlgoObserver
from chip.learning.model import build_model


class RecordRawFrames(gym.Wrapper):
    """Save rgb_array frames as PNG files for selected episodes."""

    def __init__(self, env: gym.Env, frame_folder: str, episode_trigger: Callable[[int], bool], frame_stride: int = 1):
        super().__init__(env)
        self.frame_folder = frame_folder
        self.episode_trigger = episode_trigger
        self.frame_stride = max(1, int(frame_stride))
        self._episode_id = -1
        self._frame_id = 0
        self._render_frame_id = 0
        self._recording = False
        self._current_episode_dir: str | None = None

    def reset(self, **kwargs):
        observations = self.env.reset(**kwargs)
        self._episode_id += 1
        self._frame_id = 0
        self._render_frame_id = 0
        self._recording = self.episode_trigger(self._episode_id)
        self._current_episode_dir = None
        return observations

    def render(self):
        frame = self.env.render()
        should_save = self._recording and frame is not None and self._render_frame_id % self.frame_stride == 0
        if should_save:
            self._save_frame(frame)
        self._render_frame_id += 1
        return frame

    def _save_frame(self, frame) -> None:
        if self._current_episode_dir is None:
            self._current_episode_dir = os.path.join(self.frame_folder, f"episode_{self._episode_id:06d}")
            os.makedirs(self._current_episode_dir, exist_ok=True)

        frame_name = f"frame_{self._frame_id:06d}.png"
        self._save_png(frame, os.path.join(self._current_episode_dir, frame_name))

        stream_frames = getattr(self.env, "last_frames", None)
        if stream_frames:
            for stream_name, stream_frame in stream_frames.items():
                stream_parts = [_safe_path_component(part) for part in stream_name.split("/")]
                stream_folder = os.path.join(self._current_episode_dir, "streams", *stream_parts)
                os.makedirs(stream_folder, exist_ok=True)
                self._save_png(stream_frame, os.path.join(stream_folder, frame_name))
        self._frame_id += 1

    @staticmethod
    def _save_png(frame, file_path: str) -> None:
        from PIL import Image

        if frame.ndim != 3:
            raise ValueError(f"Expected image frame with 3 dimensions, got shape {frame.shape}.")

        if frame.shape[2] == 4:
            frame = frame[..., :3]

        if frame.dtype != "uint8":
            frame = frame.clip(0, 255).astype("uint8")

        Image.fromarray(frame).save(file_path)


def _safe_path_component(value: str) -> str:
    """Return a filesystem-safe component for a sensor or data-type name."""
    safe_value = "".join(character if character.isalnum() or character in "-_" else "_" for character in value)
    return safe_value or "unnamed"


class ResizeRenderedFrames(gym.Wrapper):
    """Resize rendered frames to one height while preserving their aspect ratio."""

    def __init__(self, env: gym.Env, height: int):
        super().__init__(env)
        self.height = height

    def render(self):
        frame = self.env.render()
        if frame is None:
            return None
        if frame.ndim != 3:
            raise ValueError(f"Expected image frame with 3 dimensions, got shape {frame.shape}.")
        if frame.shape[0] == self.height:
            return frame

        from PIL import Image

        if frame.shape[2] == 4:
            frame = frame[..., :3]
        if frame.dtype != "uint8":
            frame = frame.clip(0, 255).astype("uint8")
        width = max(1, round(frame.shape[1] * self.height / frame.shape[0]))
        return np.asarray(Image.fromarray(frame).resize((width, self.height), Image.Resampling.LANCZOS))


def action_dim_resolver(space_str: str) -> int:
    """Resolver for simple action space JSON string."""
    return json.loads(space_str)["value"]


def obs_dim_resolver(obs_space_str: str, key: object) -> int:
    """Resolver for nested observation space JSON string."""
    obs_space_data = json.loads(obs_space_str)

    if isinstance(key, (list, tuple)) or (hasattr(key, "__iter__") and not isinstance(key, str)):
        keys = key
    else:
        keys = [key]

    for k in keys:
        subspace_str = obs_space_data["value"][str(k)]
        subspace_data = json.loads(subspace_str)
        total_dim = subspace_data["value"]

    return total_dim


def eval_resolver(s: str) -> int:
    """Resolver for math expressions."""
    return eval(s)


def get_attr_resolver(space_str: str) -> int:
    """Resolver for simple space JSON string."""
    return json.loads(space_str)["value"]


# custom resolver to extract dimension from space's string representation
OmegaConf.register_new_resolver("action_dim", action_dim_resolver)
OmegaConf.register_new_resolver("obs_dim", obs_dim_resolver)
OmegaConf.register_new_resolver("eval", eval_resolver)
OmegaConf.register_new_resolver("get_attr", get_attr_resolver)


def build_alg_runner(algo_observer):
    runner = Runner(algo_observer)
    runner.algo_factory.register_builder("batch_ppo", lambda **kwargs: batch_ppo_agent.BatchPpoAgent(**kwargs))
    runner.algo_factory.register_builder("bc", lambda **kwargs: batch_dagger_agent.BatchDaggerAgent(**kwargs))
    runner.player_factory.register_builder("batch_ppo", lambda **kwargs: batch_ppo_player.BatchPpoPlayer(**kwargs))
    runner.player_factory.register_builder("teacher_player", lambda **kwargs: batch_ppo_player.TeacherPlayer(**kwargs))
    runner.player_factory.register_builder("bc", lambda **kwargs: batch_ppo_player.BatchPpoPlayer(**kwargs))
    return runner


@hydra_task_config(args_cli.task, args_cli.cfg_train)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Train with RL-Games agent."""
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.cfg_file:
        env_cfg.load(args_cli.cfg_file)
    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    agent_cfg["params"]["config"]["max_epochs"] = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg["params"]["config"]["max_epochs"]
    )
    if args_cli.test and "temperature" in agent_cfg["params"]["network"]:
        # Match the paper's evaluation protocol while keeping training sampling unchanged.
        if not any(arg.lstrip("+").startswith("agent.params.network.temperature=") for arg in hydra_args):
            agent_cfg["params"]["network"]["temperature"] = 0.05
        print(f"[INFO]: Evaluation sampling temperature: {agent_cfg['params']['network']['temperature']}")
    resume_path = None
    if args_cli.checkpoint is not None:
        resume_path = retrieve_file_path(args_cli.checkpoint)
        agent_cfg["params"]["load_checkpoint"] = True
        agent_cfg["params"]["load_path"] = resume_path
        print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")
    train_sigma = float(args_cli.sigma) if args_cli.sigma is not None else None

    # multi-gpu training config
    if args_cli.distributed:
        agent_cfg["params"]["seed"] += app_launcher.global_rank
        agent_cfg["params"]["config"]["device"] = f"cuda:{app_launcher.local_rank}"
        agent_cfg["params"]["config"]["device_name"] = f"cuda:{app_launcher.local_rank}"
        agent_cfg["params"]["config"]["multi_gpu"] = True
        # update env config device
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
    if args_cli.pretrained_model_checkpoint:
        agent_cfg["params"]["config"]["pretrained_model_checkpoint"] = args_cli.pretrained_model_checkpoint
    if (
        not args_cli.test
        and args_cli.cfg_train in {"distill_vq_prior", "distill_vq_film_prior"}
        and not args_cli.checkpoint
    ):
        pretrained = agent_cfg["params"]["config"].get("pretrained_model_checkpoint")
        if not pretrained:
            raise ValueError(
                f"{args_cli.cfg_train} requires a first-stage --pretrained_model_checkpoint or a full --checkpoint."
            )
        if not os.path.isfile(pretrained):
            raise FileNotFoundError(f"First-stage checkpoint not found: {pretrained}")
    if args_cli.oracle_model_checkpoint0:
        teachers = (agent_cfg["params"].get("behavior_cloning") or {}).get("teachers")
        if teachers is not None:
            teachers["checkpoint"] = args_cli.oracle_model_checkpoint0
        elif agent_cfg["params"]["algo"]["name"] != "bc":
            raise ValueError(
                f"{args_cli.cfg_train} has no oracle teacher. Use --pretrained_model_checkpoint for weights."
            )
        agent_cfg["params"]["config"]["oracle_model_checkpoint0"] = args_cli.oracle_model_checkpoint0

    if args_cli.std:
        agent_cfg["params"]["config"]["std"] = args_cli.std
    agent_cfg["params"]["config"]["export"] = args_cli.export

    # set the environment seed (after multi-gpu config for updated rank from agent seed)
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg["params"]["seed"]

    # specify directory for logging experiments
    if args_cli.log_root_path:
        log_root_path = args_cli.log_root_path
    else:
        log_root_path = os.path.join(PROJECT_ROOT_DIR, "outputs")
    # specify directory for logging runs
    log_dir = args_cli.task + "/" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    full_experiment_name = agent_cfg["params"]["config"].get("full_experiment_name")
    if args_cli.full_experiment_name:
        full_experiment_name = args_cli.full_experiment_name
    if full_experiment_name:
        log_dir += "@" + full_experiment_name
    experiment_name = log_dir.split("/")[1:] if args_cli.wandb_name is None else args_cli.wandb_name
    # set directory into agent config
    # logging directory path: <train_dir>/<full_experiment_name>
    agent_cfg["params"]["config"]["train_dir"] = log_root_path
    agent_cfg["params"]["config"]["full_experiment_name"] = log_dir
    wandb_project = args_cli.task if args_cli.wandb_project_name is None else args_cli.wandb_project_name

    if args_cli.eval_episodes is not None:
        if not args_cli.test:
            raise ValueError("--eval_episodes requires --test.")
        if args_cli.eval_episodes <= 0:
            raise ValueError("--eval_episodes must be positive.")
        if args_cli.eval_print_interval < 0:
            raise ValueError("--eval_print_interval must be non-negative.")

        task_eval_cfg = dict(agent_cfg["params"]["config"].get("task_eval") or {})
        task_eval_cfg.update(
            enabled=True,
            num_episodes=args_cli.eval_episodes,
            print_interval=args_cli.eval_print_interval,
            stop_when_done=True,
            output_dir=args_cli.eval_output_dir or os.path.join(log_root_path, log_dir, "task_eval"),
            environment_id=args_cli.task,
            checkpoint=args_cli.checkpoint,
            seed=env_cfg.seed,
        )
        if args_cli.eval_task is not None:
            task_eval_cfg["task_name"] = args_cli.eval_task
        agent_cfg["params"]["config"]["task_eval"] = task_eval_cfg

    # Dump configuration for training and any test mode that produces artifacts.
    if not args_cli.test or args_cli.video or args_cli.video_raw_frames or args_cli.eval_episodes is not None:
        print(f"[INFO] Logging experiment in directory: {log_root_path}")
        dump_yaml(os.path.join(log_root_path, log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_root_path, log_dir, "params", "agent.yaml"), agent_cfg)
        print(f"Exact experiment name requested from command line: {os.path.join(log_root_path, log_dir)}")

    render_mode = "rgb_array" if (args_cli.video or args_cli.video_raw_frames or args_cli.runtime_control) else None

    if render_mode is not None and hasattr(env_cfg, "viewer"):
        if args_cli.runtime_control and not (args_cli.video or args_cli.video_raw_frames):
            capture_width = 3840 if args_cli.runtime_control_4k else args_cli.runtime_control_width
            capture_height = 2160 if args_cli.runtime_control_4k else args_cli.runtime_control_height
        else:
            capture_width = args_cli.video_raw_width if args_cli.video_raw_frames else args_cli.video_mp4_width
            capture_height = args_cli.video_raw_height if args_cli.video_raw_frames else args_cli.video_mp4_height
        env_cfg.viewer.resolution = (capture_width, capture_height)

    render_cfg = getattr(env_cfg.sim, "render", None)
    if render_mode is not None and render_cfg is not None:
        render_cfg.antialiasing_mode = "DLSS"
        render_cfg.dlss_mode = args_cli.video_dlss_mode

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    env = wrap_env(env, env_cfg, agent_cfg)
    if args_cli.runtime_control and not isinstance(env, RuntimeControlWrapper):
        env = RuntimeControlWrapper(
            env,
            {
                "host": args_cli.runtime_control_host,
                "port": args_cli.runtime_control_port,
                "render_frame_format": args_cli.runtime_control_stream_format,
                "render_frame_jpeg_quality": args_cli.runtime_control_jpeg_quality,
            },
            idle_callback=simulation_app.update,
        )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video or args_cli.video_raw_frames:

        def episode_trigger(episode: int) -> bool:
            return episode % args_cli.video_interval == 0

        panel_height = args_cli.video_raw_height if args_cli.video_raw_frames else args_cli.video_mp4_height
        env = SceneImageRenderer(env, panel_height=panel_height)
        print("[INFO] Automatically including image outputs from env.scene.sensors in recordings.")

    if args_cli.video_raw_frames:
        raw_frame_folder = os.path.join(log_root_path, log_dir, "videos", "raw_frames")
        print(
            f"[INFO] Recording raw frames to: {raw_frame_folder} "
            f"(saving every {max(1, args_cli.video_raw_frame_stride)} rendered frame(s))"
        )
        env = RecordRawFrames(
            env,
            raw_frame_folder,
            episode_trigger=episode_trigger,
            frame_stride=args_cli.video_raw_frame_stride,
        )

    if args_cli.video:
        env = ResizeRenderedFrames(env, height=args_cli.video_mp4_height)
        video_kwargs = {
            "video_folder": os.path.join(log_root_path, log_dir, "videos"),
            "episode_trigger": episode_trigger,
        }
        print("[INFO] Streaming videos to disk during training.")
        print_dict(video_kwargs, nesting=4)
        env = StreamingRecordVideo(env, **video_kwargs)

    # register the environment to rl-games registry
    # note: in agents configuration: environment name must be "rlgpu"
    vecenv.register("RLGPU", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {"vecenv_type": "RLGPU", "env_creator": lambda **kwargs: env})

    # set number of actors into agent config
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    # create runner from rl-games
    algo_observer = IsaacAlgoObserver()
    runner = build_alg_runner(algo_observer)
    build_model()

    runner.load(agent_cfg)

    # reset the agent and env
    runner.reset()
    # train the agent

    global_rank = int(os.getenv("RANK", "0"))
    if args_cli.wandb and global_rank == 0:
        if args_cli.wandb_entity is None:
            raise ValueError("Weights and Biases entity must be specified for tracking.")
        import wandb

        experiment_name = log_dir.split("/")[1:] if args_cli.wandb_name is None else args_cli.wandb_name
        wandb_project = args_cli.task if args_cli.wandb_project_name is None else args_cli.wandb_project_name
        wandb.init(
            project=wandb_project,
            entity=args_cli.wandb_entity,
            name=experiment_name,
            sync_tensorboard=True,
            config={"env": env_cfg, "agent": agent_cfg},
            monitor_gym=True,
            save_code=True,
        )

    try:
        runner.run(
            {
                "train": not args_cli.test,
                "play": args_cli.test,
                "sigma": train_sigma,
                "checkpoint": resume_path,
            }
        )
    finally:
        # Finalize active streaming writers on normal exit, Ctrl-C, or player errors.
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
