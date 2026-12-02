#!/usr/bin/env bash

set -Eeuo pipefail

script_name="${CHIP_NAVIGATION_TEST_SCRIPT_NAME:-test_navigation.sh}"
default_cfg_train="${CHIP_NAVIGATION_TEST_DEFAULT_CFG_TRAIN:-vq_prior_ppo_nav}"
default_enable_depthmap="${CHIP_NAVIGATION_TEST_DEFAULT_ENABLE_DEPTHMAP:-false}"
default_checkpoint="${CHIP_NAVIGATION_TEST_DEFAULT_CHECKPOINT:-checkpoints/navigation.pth}"

usage() {
    printf 'Usage: ./docker/docker_run.sh [--gui|--headless] scripts/%s [OPTIONS] [-- RUN_ARGS...]\n\n' \
        "$script_name"
    printf 'Preset defaults: --cfg-train %s, env.enable_depthmap=%s.\n\n' \
        "$default_cfg_train" "$default_enable_depthmap"
    cat <<'EOF'
Options:
  --headless           Run Isaac Sim without the Kit viewer.
  --num-envs N         Number of environments (default: 1).
  --checkpoint PATH    Policy checkpoint to load.
  --temperature VALUE  Policy sampling temperature (default: 0.05).
  --eval-episodes N    Run a finite quantitative evaluation over N episodes.
  --eval-print-interval N
                       Print evaluation rates every N episodes (default: 100; 0 disables).
  --eval-output-dir PATH
                       Write evaluation CSV and JSON under PATH.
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
checkpoint="$default_checkpoint"
temperature=0.05
eval_episodes=""
eval_print_interval=100
eval_output_dir=""
control_panel=false
video=false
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
        --temperature)
            require_value "$@"
            temperature="$2"
            shift 2
            ;;
        --eval-episodes|--eval_episodes)
            require_value "$@"
            eval_episodes="$2"
            shift 2
            ;;
        --eval-print-interval|--eval_print_interval)
            require_value "$@"
            eval_print_interval="$2"
            shift 2
            ;;
        --eval-output-dir|--eval_output_dir)
            require_value "$@"
            eval_output_dir="$2"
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
if [[ -n "$eval_episodes" && ! "$eval_episodes" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --eval-episodes must be a positive integer." >&2
    exit 2
fi
if [[ ! "$eval_print_interval" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] --eval-print-interval must be a non-negative integer." >&2
    exit 2
fi
case "$default_enable_depthmap" in
    true|false) ;;
    *)
        echo "[ERROR] CHIP_NAVIGATION_TEST_DEFAULT_ENABLE_DEPTHMAP must be true or false." >&2
        exit 2
        ;;
esac

# docker_run.sh omits DISPLAY in headless mode, so the simulator follows the
# container display mode even when the script-level flag is omitted.
if [[ -z "${DISPLAY:-}" ]]; then
    headless=true
fi

ISAACLAB_LAUNCHER="/workspace/isaaclab/isaaclab.sh"
[[ -x "$ISAACLAB_LAUNCHER" ]] || {
    echo "[ERROR] Run this script through ./docker/docker_run.sh scripts/$script_name." >&2
    exit 1
}

run_args=(
    --test
    --task Unitree-G1-SceneNavigation-Play-v0
    --num_envs "$num_envs"
    --cfg_train "$default_cfg_train"
    --checkpoint "$checkpoint"
    "agent.params.network.temperature=$temperature"
)

has_depthmap_override=false
for override in "${runner_args[@]}"; do
    case "$override" in
        env.enable_depthmap=*|+env.enable_depthmap=*|++env.enable_depthmap=*)
            has_depthmap_override=true
            break
            ;;
    esac
done
if ! $has_depthmap_override; then
    run_args+=("env.enable_depthmap=$default_enable_depthmap")
fi

if [[ -n "$eval_episodes" ]]; then
    run_args+=(
        --eval_episodes "$eval_episodes"
        --eval_task scene_navigation
        --eval_print_interval "$eval_print_interval"
    )
    if [[ -n "$eval_output_dir" ]]; then
        run_args+=(--eval_output_dir "$eval_output_dir")
    fi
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

exec "$ISAACLAB_LAUNCHER" -p scripts/rl_games/run.py "${run_args[@]}" "${runner_args[@]}"
