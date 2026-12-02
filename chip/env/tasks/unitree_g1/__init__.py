import gymnasium as gym

from . import agents

_TRACKING_AGENT_CONFIGS = {
    "rl_games_cfg_entry_point": f"{agents.__name__}:tracking_multi_mlp.yaml",
    "tracking_multi_mlp": f"{agents.__name__}:tracking_multi_mlp.yaml",
    "tracking_multi_mlp_hoi": f"{agents.__name__}:tracking_multi_mlp_hoi.yaml",
    "distill_vq": f"{agents.__name__}:distill_vq.yaml",
    "distill_vq_prior": f"{agents.__name__}:distill_vq_prior.yaml",
    "distill_vq_film": f"{agents.__name__}:distill_vq_film.yaml",
    "distill_vq_film_prior": f"{agents.__name__}:distill_vq_film_prior.yaml",
    "distill_rqvae": f"{agents.__name__}:distill_rqvae.yaml",
    "distill_fsq": f"{agents.__name__}:distill_fsq.yaml",
    "distill_prior_hist": f"{agents.__name__}:distill_prior_hist.yaml",
    "distill_vae_prior": f"{agents.__name__}:distill_vae_prior.yaml",
    "distill_vqvae_large": f"{agents.__name__}:distill_vqvae_large.yaml",
}

_SCENE_NAVIGATION_AGENT_CONFIGS = {
    "rl_games_cfg_entry_point": f"{agents.__name__}:vq_prior_ppo_nav.yaml",
    "vq_prior_ppo_nav": f"{agents.__name__}:vq_prior_ppo_nav.yaml",
    "vq_prior_ppo_nav_depth": f"{agents.__name__}:vq_prior_ppo_nav_depth.yaml",
    "vq_film_prior_ppo_nav": f"{agents.__name__}:vq_film_prior_ppo_nav.yaml",
}

_LOCOMANIPULATION_AGENT_CONFIGS = {
    "rl_games_cfg_entry_point": f"{agents.__name__}:vq_prior_ppo_locomanip.yaml",
    "vq_prior_ppo_locomanip": f"{agents.__name__}:vq_prior_ppo_locomanip.yaml",
    "vq_prior_ppo_locomanip_depth": f"{agents.__name__}:vq_prior_ppo_locomanip_depth.yaml",
}

gym.register(
    id="Unitree-G1-Tracking-v0",
    entry_point=f"{__name__}.unitree_g1_tracking_v0_env:UnitreeG1TrackingV0Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.unitree_g1_tracking_v0_cfg:UnitreeG1TrackingV0EnvCfg",
        **_TRACKING_AGENT_CONFIGS,
    },
)

gym.register(
    id="Unitree-G1-Tracking-Play-v0",
    entry_point=f"{__name__}.unitree_g1_tracking_v0_env:UnitreeG1TrackingV0Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.unitree_g1_tracking_v0_cfg:UnitreeG1TrackingV0EnvCfg_Play",
        **_TRACKING_AGENT_CONFIGS,
    },
)

gym.register(
    id="Unitree-G1-SceneNavigation-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (f"{__name__}.unitree_g1_scene_navigation_v0_cfg:UnitreeG1SceneNavigationV0EnvCfg"),
        **_SCENE_NAVIGATION_AGENT_CONFIGS,
    },
)

gym.register(
    id="Unitree-G1-SceneNavigation-Play-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (f"{__name__}.unitree_g1_scene_navigation_v0_cfg:UnitreeG1SceneNavigationV0EnvCfg_Play"),
        **_SCENE_NAVIGATION_AGENT_CONFIGS,
    },
)

gym.register(
    id="Unitree-G1-Locomanipulation-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (f"{__name__}.unitree_g1_locomanipulation_v0_cfg:UnitreeG1LocomanipulationV0EnvCfg"),
        **_LOCOMANIPULATION_AGENT_CONFIGS,
    },
)

gym.register(
    id="Unitree-G1-Locomanipulation-Play-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.unitree_g1_locomanipulation_v0_cfg:UnitreeG1LocomanipulationV0EnvCfg_Play"
        ),
        **_LOCOMANIPULATION_AGENT_CONFIGS,
    },
)

# Multi-task environments
gym.register(
    id="Unitree-G1-Multitask-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.unitree_g1_multitask_cfg:UnitreeG1MultitaskEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:vq_film_prior_ppo_locomanip.yaml",
        "vq_prior_ppo_nav": f"{agents.__name__}:vq_prior_ppo_nav.yaml",
        "vq_prior_ppo_manip": f"{agents.__name__}:vq_prior_ppo_manip.yaml",
        "vq_prior_ppo_locomanip": f"{agents.__name__}:vq_prior_ppo_locomanip.yaml",
        "vq_film_prior_ppo_locomanip": f"{agents.__name__}:vq_film_prior_ppo_locomanip.yaml",
        "vq_film_prior_ppo_manip": f"{agents.__name__}:vq_film_prior_ppo_manip.yaml",
        "vq_film_prior_ppo_nav": f"{agents.__name__}:vq_film_prior_ppo_nav.yaml",
        "vq_film_prior_ppo_scene_move": f"{agents.__name__}:vq_film_prior_ppo_scene_move.yaml",
    },
)

gym.register(
    id="Unitree-G1-Multitask-Play-v0",
    entry_point=f"{__name__}.unitree_g1_multitask_env:UnitreeG1MultitaskEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.unitree_g1_multitask_cfg:UnitreeG1MultitaskEnvCfg_Play",
        "rl_games_cfg_entry_point": f"{agents.__name__}:vq_film_prior_ppo_locomanip.yaml",
        "vq_prior_ppo_nav": f"{agents.__name__}:vq_prior_ppo_nav.yaml",
        "vq_prior_ppo_manip": f"{agents.__name__}:vq_prior_ppo_manip.yaml",
        "vq_prior_ppo_locomanip": f"{agents.__name__}:vq_prior_ppo_locomanip.yaml",
        "vq_film_prior_ppo_locomanip": f"{agents.__name__}:vq_film_prior_ppo_locomanip.yaml",
        "vq_film_prior_ppo_manip": f"{agents.__name__}:vq_film_prior_ppo_manip.yaml",
        "vq_film_prior_ppo_nav": f"{agents.__name__}:vq_film_prior_ppo_nav.yaml",
        "vq_film_prior_ppo_scene_move": f"{agents.__name__}:vq_film_prior_ppo_scene_move.yaml",
    },
)
