#!/usr/bin/env bash

set -eu

export CHIP_TRAIN_SCRIPT_NAME=train_distill.sh
export CHIP_TRAIN_DEFAULT_TASK=Unitree-G1-Tracking-v0
export CHIP_TRAIN_DEFAULT_CFG_TRAIN=distill_vq_prior
export CHIP_TRAIN_DEFAULT_MAX_ITERATIONS=config
export CHIP_TRAIN_DEBUG_NUM_ENVS=512

exec "$(dirname -- "${BASH_SOURCE[0]}")/train_task.sh" "$@"
