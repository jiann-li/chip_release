# Training workflows

CHIP uses RL-Games for tracking, distillation, prior learning, and downstream PPO. Run the following commands from the repository root inside the development container. Start it with `./docker/docker_run.sh --headless`.

## 1. Train the tracking experts

Place retargeted G1 motion files under `chip/data/motions/<dataset>/`. Set `motion_files` and the objects in the Tracking environment to match the dataset. [Tracking environment](../chip/env/tasks/unitree_g1/unitree_g1_tracking_v0_cfg.py) · [Motion file format](motion_data_format.md)

```bash
./scripts/train_tracking.sh --cfg-train tracking_multi_mlp
```

Use `tracking_multi_mlp_hoi` for an object-interaction expert with the corresponding object observations. Save each expert checkpoint for distillation.

## 2. Distill the skills and train their prior

Configure the expert checkpoint paths in `distill_vq.yaml` and the matching motion-to-expert assignments and object observations in the Tracking environment. The example YAML references the original run paths. Replace them with your own tracking checkpoints. [Distillation config](../chip/env/tasks/unitree_g1/agents/distill_vq.yaml)

```bash
./scripts/train_distill.sh --cfg-train distill_vq
./scripts/train_distill.sh --cfg-train distill_vq_prior \
  --pretrained-checkpoint path/to/distill_vq.pth
```

The first run learns the encoder, codebook, and decoder. The second freezes them and learns a Transformer prior. For a FiLM decoder, use the matching pair `distill_vq_film` and `distill_vq_film_prior`.

## 3. RL Post-Train

Download the full training scenes. Supply the compatible lower-level checkpoint from stage 2 or the matching demo checkpoint for fine-tuning. [Scene download instructions](../README.md#download-the-full-scene-data)

```bash
./scripts/train_navigation.sh --pretrained-checkpoint path/to/prior.pth \
  --scene-manifest chip/data/scene_occ_splits/train.json

./scripts/train_task.sh --task Unitree-G1-Locomanipulation-v0 \
  --cfg-train vq_prior_ppo_locomanip --pretrained-checkpoint path/to/prior.pth \
  --scene-manifest chip/data/scene_occ_splits/train.json
```

For a depth policy, pass `--depth` and omit `--cfg-train`. The wrapper sets `--cfg_train vq_prior_ppo_locomanip_depth` and `env.enable_depthmap=true`. Pass both when invoking `run.py` directly. The bundled cube checkpoint can initialize the shared weights for this training run.

For two GPUs, add `--proc-per-node 2`. Use `--max-iterations N` to set the training budget or `--max-iterations config` to read it from the agent YAML. The launcher writes runs to `outputs/<task>/<run>/` and weights to its `nn/` subdirectory.

## Registered environments and scripts

| Task ID | Default agent |
| --- | --- |
| `Unitree-G1-Tracking-v0` | `tracking_multi_mlp` |
| `Unitree-G1-SceneNavigation-v0` | `vq_prior_ppo_nav` |
| `Unitree-G1-Locomanipulation-v0` | `vq_prior_ppo_locomanip` |
| `Unitree-G1-Multitask-v0` | `vq_film_prior_ppo_locomanip` |

Each task also has a `-Play-v0` variant. The [task registry](../chip/env/tasks/unitree_g1/__init__.py) lists all valid `--cfg_train` values. Each [shell launcher](../scripts) accepts `--help`. For advanced overrides, use the [RL-Games entry point](../scripts/rl_games/run.py).
