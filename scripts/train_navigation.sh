#!/usr/bin/env bash

set -eu

export CHIP_TRAIN_SCRIPT_NAME=train_navigation.sh
export CHIP_TRAIN_DEFAULT_TASK=Unitree-G1-SceneNavigation-v0
export CHIP_TRAIN_DEFAULT_CFG_TRAIN=vq_prior_ppo_nav
export CHIP_TRAIN_DEFAULT_ENABLE_DEPTHMAP=false
export CHIP_TRAIN_DEFAULT_PRETRAINED_MODEL_CHECKPOINT="outputs/Unitree-G1-Multitask-v0/2026-02-24_01-43-28@vq-upper-hist-init_navigation-collide-fixed-3_001-kl-no-cfg_energy/nn/20260225003225_ep_10000.pth"
export CHIP_TRAIN_DEFAULT_MAX_ITERATIONS=10000

exec "$(dirname -- "${BASH_SOURCE[0]}")/train_task.sh" "$@"
