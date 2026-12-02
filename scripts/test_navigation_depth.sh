#!/usr/bin/env bash

set -Eeuo pipefail

script_dir="${BASH_SOURCE[0]%/*}"
if [[ "$script_dir" == "${BASH_SOURCE[0]}" ]]; then
    script_dir="."
fi

export CHIP_NAVIGATION_TEST_SCRIPT_NAME="test_navigation_depth.sh"
export CHIP_NAVIGATION_TEST_DEFAULT_CFG_TRAIN="vq_prior_ppo_nav_depth"
export CHIP_NAVIGATION_TEST_DEFAULT_ENABLE_DEPTHMAP="true"
export CHIP_NAVIGATION_TEST_DEFAULT_CHECKPOINT="outputs/Unitree-G1-SceneNavigation-v0/2026-07-24_03-34-51@g1-navigation-depth-003kl-8gpu-10k/nn/20260724075855_ep_1000.pth"

exec "$script_dir/test_navigation.sh" "$@"
