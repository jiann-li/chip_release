#!/usr/bin/env bash

set -eu

export CHIP_TRAIN_SCRIPT_NAME=train_tracking.sh
export CHIP_TRAIN_DEFAULT_TASK=Unitree-G1-Tracking-v0
export CHIP_TRAIN_DEFAULT_MAX_ITERATIONS=config

exec "$(dirname -- "${BASH_SOURCE[0]}")/train_task.sh" "$@"
