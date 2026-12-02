#!/usr/bin/env bash

set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: ./docker/docker_run.sh [--gui|--headless] scripts/test_moveobject.sh [OPTIONS] [-- RUN_ARGS...]

Options:
  --headless                    Run Isaac Sim without the Kit viewer.
  --num-envs N                  Number of environments (default: 1).
  --checkpoint PATH             Optional top-level policy checkpoint.
  --pretrained-checkpoint PATH  Lower-level policy checkpoint.
  --control-panel               Enable browser runtime control on 127.0.0.1:8772.
  --video                       Record evaluation video.
  --raw-frames                  Record video and save 2560x1440 raw PNG frames.
  -h, --help                    Show this help.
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
pretrained_checkpoint="outputs/Unitree-G1-Tracking-v0/2026-01-24_04-47-45@distill_tf-prior-histdrop-1536_all-motions_ig+state/nn/20260125112410_ep_7000.pth"
control_panel=false
video=false
raw_frames=false
runner_args=()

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
        --pretrained-checkpoint|--pretrained_model_checkpoint)
            require_value "$@"
            pretrained_checkpoint="$2"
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
        --raw-frames|--video-raw-frames)
            video=true
            raw_frames=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            runner_args=("$@")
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

if [[ -z "${DISPLAY:-}" ]]; then
    headless=true
fi

ISAACLAB_LAUNCHER="/workspace/isaaclab/isaaclab.sh"
[[ -x "$ISAACLAB_LAUNCHER" ]] || {
    echo "[ERROR] Run this script through ./docker/docker_run.sh scripts/test_moveobject.sh." >&2
    exit 1
}

run_args=(
    --test
    --task Unitree-G1-Multitask-Play-v0
    --num_envs "$num_envs"
    --cfg_train vq_prior_ppo_manip
    --pretrained_model_checkpoint "$pretrained_checkpoint"
    agent.params.network.sample=True
)

if [[ -n "$checkpoint" ]]; then
    run_args+=(--checkpoint "$checkpoint")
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

if $raw_frames; then
    run_args+=(
        --video_raw_frames
        --video_raw_frame_stride 5
        --video_raw_width 2560
        --video_raw_height 1440
    )
fi

exec "$ISAACLAB_LAUNCHER" -p scripts/rl_games/run.py "${run_args[@]}" "${runner_args[@]}"
