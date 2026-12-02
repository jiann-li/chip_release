# CHIP: Unifying Physics-Based Humanoid Interaction with a Context-Conditioned Interaction Prior

[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.3.2-silver.svg)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)

CHIP trains a simulated Unitree G1 humanoid to navigate indoor scenes, pick up objects, and carry them to a goal.
It distills whole-body motion tracking experts into reusable skills and learns a context-conditioned prior that
guides how task policies combine those skills. CHIP uses Isaac Lab for simulation and RL-Games for training.

<p align="center">
  <img src="docs/media/chained_task.jpg" alt="Unitree G1 completing a chained scene-aware loco-manipulation task" width="100%">
</p>
<p align="center"><em>Chained task: sideways passage, object pickup, obstacle-aware carry, and placement.</em></p>
<p align="center">
  <img src="docs/media/scene_navigation_02_teaser.gif" alt="Unitree G1 scene-navigation teaser" width="49%">
  <img src="docs/media/composition_01_teaser.gif" alt="Unitree G1 task-composition teaser" width="49%">
</p>
<p align="center"><em>Scene navigation (left) and task composition (right).</em></p>
<p align="center">
  <img src="docs/media/scene_move_cube_teaser.gif" alt="Unitree G1 scene-aware loco-manipulation with depth-map observations" width="100%">
</p>
<p align="center"><em>Scene-aware loco-manipulation with depth-map observations.</em></p>

## TODOs

- [x] Release the trained checkpoints and demos.
- [x] Release the training code for motion tracking, prior distillation, and RL post-training.
- [ ] Release the training motions.
- [ ] Migrate training and evaluation to Isaac Lab 3.0.

## Quick start

The demos use Linux, an NVIDIA GPU, Docker with NVIDIA Container Toolkit, and Git LFS. Clone the release and build its Isaac Lab image.

```bash
git lfs install
git clone https://github.com/jiann-li/chip_release.git
cd chip_release
git lfs pull
./docker/docker_build.sh
```

Run either demo from a graphical terminal. Both use the same example scene and load their checkpoint from `checkpoints/`.

```bash
# Navigate to a goal
./docker/docker_run.sh --gui scripts/test_navigation.sh

# Run the composite task (box relocation)
./docker/docker_run.sh --gui scripts/test_locomanip.sh
```

For headless runs and video recording, see the [evaluation guide](docs/evaluate.md).

## Download the full scene data

We provide three example scenes. For training scenes, download the TRUMANS dataset and copy the `.npy` files from its `Scene/` directory into `chip/data/scene_occ/`, keeping their filenames. [Official TRUMANS download](https://github.com/jnnan/trumans_utils#trumans-dataset)

## Training stages

1. **Tracking experts.** Train G1 policies to imitate reference motions with `tracking_multi_mlp` or `tracking_multi_mlp_hoi`.
2. **Motion prior.** Distill the experts into a VQ model with `distill_vq`, then train the Transformer prior with `distill_vq_prior`.
3. **RL Post-Train.** Initialize the policy from the learned prior and adapt it to the downstream task with PPO. Use `vq_prior_ppo_nav` for navigation or `vq_prior_ppo_locomanip` for the composite task (box relocation).

The [training guide](docs/training_workflows.md) covers the required inputs, launch commands, registered tasks, and scripts. To extend tasks, observations, or policies, see the [developer guide](docs/developer_guide.md).

## Citation

If you use CHIP in your research, please cite our SIGGRAPH Asia 2026 paper. [ACM paper](https://doi.org/10.1145/3829340.3842357) · [arXiv](https://arxiv.org/abs/2609.06591) · [Project page](https://jiann-li.github.io/chip-project/)

```bibtex
@inproceedings{li2026unifying,
  title={Unifying Physics-Based Humanoid Interaction with a Context-Conditioned Interaction Prior},
  author={Li, Jianan and Chen, Xiao and Wong, Tien-Tsin},
  booktitle={Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
  pages={1--9},
  year={2026},
  doi={10.1145/3829340.3842357}
}
```

## Acknowledgements and License

We thank the teams behind these open-source projects for sharing their code.

- We adapted PPO rollout storage and running normalization from Tencent Robotics X's [Neural Categorical Priors (NCP)](https://github.com/Tencent-RoboticsX/NCP).
- [MaskedMimic (ProtoMotions)](https://github.com/NVlabs/ProtoMotions) served as a reference for implementing our motion inpainting model.
- [TokenHSI](https://github.com/liangpan99/TokenHSI) informed our implementation of multi-task learning.
- [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) informed our whole-body motion tracking setup for the Unitree G1.

CHIP's original source code is released under the [MIT License](LICENSE). The demo checkpoints fall outside the scope of this source-code license.

Third-party code and assets retain their upstream terms. This release includes the license notices for [NCP](docs/licenses/ncp.txt) and [Isaac Lab](docs/licenses/isaac_lab.txt). The example scene grids are subject to the [TRUMANS Terms of Use](https://docs.google.com/forms/d/e/1FAIpQLSdF62BQ9TQTSTW0HzyNeRPhlzmREL5T8hUGn-484W1I3eVihQ/viewform).
