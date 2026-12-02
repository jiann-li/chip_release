#!/usr/bin/env bash

set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: ./docker/docker_run.sh [--gui|--headless] scripts/test_locomanip.sh [OPTIONS] [-- RUN_ARGS...]

Options:
  --headless           Run Isaac Sim without the Kit viewer.
  --num-envs N         Number of environments (default: 1).
  --checkpoint PATH    Policy checkpoint (default: checkpoints/locomanipulation.pth).
  --depth              Use depth observations and a matching --checkpoint.
  --temperature VALUE  Policy sampling temperature (default: 0.05).
  --text-prompt TEXT   Set the move phase's CLIP text observation.
  --control-panel      Enable browser runtime control on 127.0.0.1:8772.
  --video              Record evaluation video.
  -h, --help           Show this help.
EOF
}

require_value() {
    local option="$1"
    local value="${2:-}"
    [[ -n "$value" ]] || {
        echo "[ERROR] $option requires a non-empty value." >&2
        exit 2
    }
}

headless=false
num_envs=1
checkpoint=""
depth=false
temperature=0.05
text_prompt=""
control_panel=false
video=false

while (($#)); do
    case "$1" in
        --headless)
            headless=true
            shift
            ;;
        --num-envs|--num_envs)
            require_value "$@"
            num_envs="$2"
            shift 2
            ;;
        --checkpoint)
            require_value "$@"
            checkpoint="$2"
            shift 2
            ;;
        --depth)
            depth=true
            shift
            ;;
        --temperature)
            require_value "$@"
            temperature="$2"
            shift 2
            ;;
        --text-prompt|--text_prompt)
            require_value "$@"
            text_prompt="$2"
            shift 2
            ;;
        --control-panel|--runtime-control)
            control_panel=true
            shift
            ;;
        --video)
            video=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ "$num_envs" =~ ^[1-9][0-9]*$ ]] || {
    echo "[ERROR] --num-envs must be a positive integer." >&2
    exit 2
}

cfg_train=vq_prior_ppo_locomanip
if $depth; then
    cfg_train=vq_prior_ppo_locomanip_depth
    [[ -n "$checkpoint" ]] || { echo "[ERROR] --depth requires a depth-policy --checkpoint." >&2; exit 2; }
fi
checkpoint="${checkpoint:-checkpoints/locomanipulation.pth}"

if [[ -n "$text_prompt" ]]; then
    export CHIP_LOCOMANIP_TEXT_PROMPT="$text_prompt"
fi

if [[ -z "${DISPLAY:-}" ]]; then
    headless=true
fi

ISAACLAB_LAUNCHER="/workspace/isaaclab/isaaclab.sh"
[[ -x "$ISAACLAB_LAUNCHER" ]] || {
    echo "[ERROR] Run this script through ./docker/docker_run.sh scripts/test_locomanip.sh." >&2
    exit 1
}

run_args=(
    --test
    --task Unitree-G1-Locomanipulation-Play-v0
    --num_envs "$num_envs"
    --checkpoint "$checkpoint"
    --cfg_train "$cfg_train"
    "agent.params.network.temperature=$temperature"
)

if $depth; then
    run_args+=(env.enable_depthmap=true)
fi

if $headless; then
    run_args+=(--headless)
fi

if $control_panel; then
    run_args+=(
        --runtime_control
        --runtime_control_host 127.0.0.1
        --runtime_control_port 8772
    )
fi

if $video; then
    run_args+=(--video)
fi

exec "$ISAACLAB_LAUNCHER" -p scripts/rl_games/run.py "${run_args[@]}" "$@"
