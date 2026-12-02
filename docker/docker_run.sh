#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

image_name="${CHIP_DOCKER_IMAGE:-chip-isaaclab:2.3.2}"
container_name="${CHIP_DOCKER_NAME:-chip-isaaclab}"
volume_prefix="${CHIP_DOCKER_VOLUME_PREFIX:-chip-isaac}"
network_mode="${CHIP_DOCKER_NETWORK:-host}"
gpu_request="${CHIP_DOCKER_GPUS:-all}"
shm_size="${CHIP_DOCKER_SHM_SIZE:-8g}"
runtime_uid="$(id -u)"
runtime_gid="$(id -g)"
display_mode="auto"
remove_container=true
extra_docker_args=()
container_command=()
xauth_file=""

usage() {
    cat <<'EOF'
Run CHIP in the local Isaac Lab development image.

Usage:
  ./docker/docker_run.sh [options] [--] [command args...]

Options:
  --gui               Require X11/XWayland forwarding
  --headless          Do not forward a display (the command still needs its own --headless flag)
  --image TAG         Image tag (default: chip-isaaclab:2.3.2)
  --name NAME         Container name (default: chip-isaaclab)
  --network MODE      Docker network mode (default: host)
  --gpus VALUE        Value passed to docker run --gpus (default: all)
  --shm-size SIZE     Shared-memory size (default: 8g)
  --keep              Keep the stopped container instead of using --rm
  --docker-arg VALUE  Append one raw docker run option; repeat when needed
  -h, --help          Show this help

With no command, an interactive shell is opened. Examples:

  ./docker/docker_run.sh --gui

  ./docker/docker_run.sh --headless \
    python scripts/rl_games/run.py \
    --task Unitree-G1-Tracking-v0 --cfg_train tracking_multi_mlp \
    --num_envs 8 --max_iterations 1 --headless agent.params.config.minibatch_size=192

  ./docker/docker_run.sh --gui \
    python scripts/rl_games/run.py \
    --task Unitree-G1-Tracking-Play-v0 --cfg_train tracking_multi_mlp \
    --num_envs 1

  ./docker/docker_run.sh scripts/test_navigation.sh

Commands beginning with `python` or `python3` automatically use the Isaac Lab
Python launcher. Shell scripts are run with Bash; other commands are used
directly as the container entrypoint.

Environment equivalents include CHIP_DOCKER_IMAGE, CHIP_DOCKER_NAME,
CHIP_DOCKER_VOLUME_PREFIX, CHIP_DOCKER_NETWORK, CHIP_DOCKER_GPUS, and
CHIP_DOCKER_SHM_SIZE.

Running this script sets ACCEPT_EULA=Y. The first URDF-based task may fetch
NVIDIA's URDF importer 2.4.31 into the persistent data volume. Proxy variables
are cleared, so that fetch is direct; later runs may use --network none.
EOF
}

cleanup() {
    if [[ -n "$xauth_file" && -f "$xauth_file" ]]; then
        rm -f -- "$xauth_file"
    fi
}
trap cleanup EXIT INT TERM

while (($#)); do
    case "$1" in
        --gui)
            display_mode="gui"
            shift
            ;;
        --headless)
            display_mode="headless"
            shift
            ;;
        --image)
            [[ $# -ge 2 ]] || { echo "[ERROR] --image requires a value" >&2; exit 2; }
            image_name="$2"
            shift 2
            ;;
        --name)
            [[ $# -ge 2 ]] || { echo "[ERROR] --name requires a value" >&2; exit 2; }
            container_name="$2"
            shift 2
            ;;
        --network)
            [[ $# -ge 2 ]] || { echo "[ERROR] --network requires a value" >&2; exit 2; }
            network_mode="$2"
            shift 2
            ;;
        --gpus)
            [[ $# -ge 2 ]] || { echo "[ERROR] --gpus requires a value" >&2; exit 2; }
            gpu_request="$2"
            shift 2
            ;;
        --shm-size)
            [[ $# -ge 2 ]] || { echo "[ERROR] --shm-size requires a value" >&2; exit 2; }
            shm_size="$2"
            shift 2
            ;;
        --keep)
            remove_container=false
            shift
            ;;
        --docker-arg)
            [[ $# -ge 2 ]] || { echo "[ERROR] --docker-arg requires a value" >&2; exit 2; }
            extra_docker_args+=("$2")
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            container_command=("$@")
            break
            ;;
        *)
            if [[ "$1" == -* ]]; then
                echo "[ERROR] Unknown option: $1" >&2
                exit 2
            fi
            container_command=("$@")
            break
            ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "[ERROR] docker is not installed." >&2; exit 1; }
if [[ "$runtime_uid" == "0" || "$runtime_gid" == "0" ]]; then
    echo "[ERROR] Do not run this script with sudo or as root." >&2
    exit 1
fi
docker info >/dev/null 2>&1 || {
    echo "[ERROR] Cannot access the Docker daemon. Configure Docker group access; do not run this script with sudo." >&2
    exit 1
}
docker image inspect "$image_name" >/dev/null 2>&1 || {
    echo "[ERROR] Image is not local: $image_name" >&2
    echo "Run ./docker/docker_build.sh first." >&2
    exit 1
}
image_uid="$(docker image inspect --format '{{ index .Config.Labels "io.chip.runtime.uid" }}' "$image_name")"
image_gid="$(docker image inspect --format '{{ index .Config.Labels "io.chip.runtime.gid" }}' "$image_name")"
if [[ "$image_uid" != "$runtime_uid" || "$image_gid" != "$runtime_gid" ]]; then
    echo "[ERROR] Image runtime UID:GID is ${image_uid}:${image_gid}; host user is ${runtime_uid}:${runtime_gid}." >&2
    echo "Rebuild for this host with ./docker/docker_build.sh." >&2
    exit 1
fi

# Create the bind target as the host user. A named volume is mounted over it so
# container-generated URDF/USD cache files never become root-owned repo files.
mkdir -p "$REPO_ROOT/chip/data/assets/.cached"

repository_mount=(
    --mount "type=bind,src=$REPO_ROOT,dst=/workspace/CHIP"
)
repository_init_mount=(
    --mount "type=bind,src=$REPO_ROOT,dst=/workspace/CHIP,readonly"
)
persistent_mounts=(
    --mount "type=volume,src=${volume_prefix}-assets-cache,dst=/workspace/CHIP/chip/data/assets/.cached"
    --mount "type=volume,src=${volume_prefix}-cache-kit,dst=/isaac-sim/kit/cache"
    --mount "type=volume,src=${volume_prefix}-kit-data,dst=/isaac-sim/kit/data"
    --mount "type=volume,src=${volume_prefix}-cache-ov,dst=/home/chip/.cache/ov"
    --mount "type=volume,src=${volume_prefix}-cache-pip,dst=/home/chip/.cache/pip"
    --mount "type=volume,src=${volume_prefix}-cache-huggingface,dst=/home/chip/.cache/huggingface"
    --mount "type=volume,src=${volume_prefix}-cache-open-clip,dst=/home/chip/.cache/clip"
    --mount "type=volume,src=${volume_prefix}-cache-warp,dst=/home/chip/.cache/warp"
    --mount "type=volume,src=${volume_prefix}-cache-gl,dst=/home/chip/.cache/nvidia/GLCache"
    --mount "type=volume,src=${volume_prefix}-cache-compute,dst=/home/chip/.nv/ComputeCache"
    --mount "type=volume,src=${volume_prefix}-data,dst=/home/chip/.local/share/ov/data"
    --mount "type=volume,src=${volume_prefix}-omniverse-logs,dst=/home/chip/.nvidia-omniverse/logs"
    --mount "type=volume,src=${volume_prefix}-carb-logs,dst=/isaac-sim/kit/logs/Kit/Isaac-Sim"
)

docker_args=(
    run
    --name "$container_name"
    --user "${runtime_uid}:${runtime_gid}"
    --group-add 1234
    --cap-drop ALL
    --security-opt no-new-privileges=true
    --gpus "$gpu_request"
    --network "$network_mode"
    --shm-size "$shm_size"
    --ulimit memlock=-1
    --ulimit stack=67108864
    --workdir /workspace/CHIP
    --env ACCEPT_EULA=Y
    --env "PRIVACY_CONSENT=${PRIVACY_CONSENT:-Y}"
    --env HOME=/home/chip
    --env USER=chip
    --env LOGNAME=chip
    --env PYTHONDONTWRITEBYTECODE=1
    --env PYTHONPATH=/workspace/CHIP
    --env NVIDIA_DRIVER_CAPABILITIES=all
    --env HTTP_PROXY=
    --env HTTPS_PROXY=
    --env ALL_PROXY=
    --env http_proxy=
    --env https_proxy=
    --env all_proxy=
    --env 'NO_PROXY=*'
    --env 'no_proxy=*'
    "${repository_mount[@]}"
    "${persistent_mounts[@]}"
)

if $remove_container; then
    docker_args+=(--rm)
fi

if [[ -t 0 && -t 1 ]]; then
    docker_args+=(-it)
else
    docker_args+=(-i)
fi

if [[ -e /etc/localtime ]]; then
    docker_args+=(--mount type=bind,src=/etc/localtime,dst=/etc/localtime,readonly)
fi

enable_display=false
if [[ "$display_mode" == "gui" ]]; then
    enable_display=true
elif [[ "$display_mode" == "auto" && -n "${DISPLAY:-}" ]]; then
    enable_display=true
fi

if $enable_display; then
    [[ -n "${DISPLAY:-}" ]] || {
        echo "[ERROR] DISPLAY is empty. Run from a graphical terminal or use --headless." >&2
        exit 1
    }
    command -v xauth >/dev/null 2>&1 || {
        echo "[ERROR] xauth is required for restricted X11 forwarding." >&2
        exit 1
    }
    if ! xauth nlist "$DISPLAY" 2>/dev/null | grep -q .; then
        echo "[ERROR] No Xauthority cookie found for DISPLAY=$DISPLAY." >&2
        echo "Check XAUTHORITY or run from the active desktop session." >&2
        exit 1
    fi

    xauth_file="$(mktemp "${TMPDIR:-/tmp}/chip-docker-xauth.XXXXXX")"
    xauth nlist "$DISPLAY" 2>/dev/null \
        | sed -e 's/^..../ffff/' \
        | xauth -f "$xauth_file" nmerge -
    chmod 600 "$xauth_file"

    docker_args+=(
        --env "DISPLAY=$DISPLAY"
        --env XAUTHORITY=/tmp/.chip-docker.xauth
        --env QT_X11_NO_MITSHM=1
        --mount "type=bind,src=$xauth_file,dst=/tmp/.chip-docker.xauth,readonly"
    )
    if [[ -d /tmp/.X11-unix ]]; then
        docker_args+=(--mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix)
    fi
    echo "[INFO] X11/XWayland forwarding enabled for DISPLAY=$DISPLAY"
else
    echo "[INFO] Display forwarding disabled. Pass --gui from a graphical terminal to enable it."
fi

docker_args+=("${extra_docker_args[@]}")

echo "[INFO] Image: $image_name"
echo "[INFO] Runtime user: chip (${runtime_uid}:${runtime_gid})"
echo "[INFO] Repository: $REPO_ROOT -> /workspace/CHIP"
echo "[INFO] Network: $network_mode (proxy variables cleared inside the container)"
echo "[INFO] Browser service ports: motion viewer 8765, runtime control 8772."
echo "[INFO] Omniverse, shader, and ML model caches use persistent volumes prefixed with '$volume_prefix'."
echo "[INFO] The first URDF task run may cache NVIDIA URDF importer 2.4.31 in '${volume_prefix}-data'."

# New named volumes inherit the image's non-root ownership. This restricted,
# networkless helper also migrates volumes created by the former root runtime.
# Its repository bind is read-only; only the nested named volumes are writable.
docker run \
    --rm \
    --network none \
    --user root \
    --cap-drop ALL \
    --cap-add CHOWN \
    --cap-add DAC_OVERRIDE \
    --cap-add FOWNER \
    --security-opt no-new-privileges=true \
    --env "CHIP_RUNTIME_UID=$runtime_uid" \
    --env "CHIP_RUNTIME_GID=$runtime_gid" \
    "${repository_init_mount[@]}" \
    "${persistent_mounts[@]}" \
    --entrypoint /usr/local/bin/chip-volume-init \
    "$image_name"

if ((${#container_command[@]})); then
    if [[ "${container_command[0]}" == "python" || "${container_command[0]}" == "python3" ]]; then
        docker_args+=(--entrypoint /workspace/isaaclab/isaaclab.sh "$image_name" -p)
        if ((${#container_command[@]} > 1)); then
            docker_args+=("${container_command[@]:1}")
        fi
    elif [[ "${container_command[0]}" == *.sh ]]; then
        shell_script="${container_command[0]#./}"
        if [[ "$shell_script" != /* ]]; then
            shell_script="/workspace/CHIP/$shell_script"
        fi
        docker_args+=(--entrypoint /bin/bash "$image_name" "$shell_script")
        if ((${#container_command[@]} > 1)); then
            docker_args+=("${container_command[@]:1}")
        fi
    else
        docker_args+=(--entrypoint "${container_command[0]}" "$image_name")
        if ((${#container_command[@]} > 1)); then
            docker_args+=("${container_command[@]:1}")
        fi
    fi
else
    docker_args+=(--entrypoint /bin/bash "$image_name")
fi

set +e
docker "${docker_args[@]}"
status=$?
set -e
exit "$status"
