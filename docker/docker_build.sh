#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

image_name="${CHIP_DOCKER_IMAGE:-chip-isaaclab:2.3.2}"
base_image="${ISAACLAB_BASE_IMAGE:-nvcr.io/nvidia/isaac-lab:2.3.2}"
vq_version="${VECTOR_QUANTIZE_PYTORCH_VERSION:-1.31.0}"
skimage_version="${SCIKIT_IMAGE_VERSION:-0.25.2}"
open_clip_version="${OPEN_CLIP_TORCH_VERSION:-3.3.0}"
runtime_uid="${CHIP_DOCKER_UID:-$(id -u)}"
runtime_gid="${CHIP_DOCKER_GID:-$(id -g)}"
build_args=()

usage() {
    cat <<'EOF'
Build the CHIP development image on top of NVIDIA Isaac Lab 2.3.2.

Usage:
  ./docker/docker_build.sh [options] [-- docker-build-options...]

Options:
  --image TAG          Output image tag (default: chip-isaaclab:2.3.2)
  --base-image TAG     Isaac Lab base image
  --vq-version VERSION vector-quantize-pytorch version (default: 1.31.0)
  --skimage-version VERSION
                       scikit-image version (default: 0.25.2)
  --open-clip-version VERSION
                       open-clip-torch version (default: 3.3.0)
  --uid UID            Runtime user ID (default: current host UID)
  --gid GID            Runtime group ID (default: current host GID)
  -h, --help           Show this help

Environment equivalents:
  CHIP_DOCKER_IMAGE, ISAACLAB_BASE_IMAGE, VECTOR_QUANTIZE_PYTORCH_VERSION,
  SCIKIT_IMAGE_VERSION, OPEN_CLIP_TORCH_VERSION, CHIP_DOCKER_UID,
  CHIP_DOCKER_GID

If the base image is not available locally, the script pulls it automatically.
The runtime UID/GID must match the host user that will run docker_run.sh.
EOF
}

while (($#)); do
    case "$1" in
        --image)
            [[ $# -ge 2 ]] || { echo "[ERROR] --image requires a value" >&2; exit 2; }
            image_name="$2"
            shift 2
            ;;
        --base-image)
            [[ $# -ge 2 ]] || { echo "[ERROR] --base-image requires a value" >&2; exit 2; }
            base_image="$2"
            shift 2
            ;;
        --vq-version)
            [[ $# -ge 2 ]] || { echo "[ERROR] --vq-version requires a value" >&2; exit 2; }
            vq_version="$2"
            shift 2
            ;;
        --skimage-version)
            [[ $# -ge 2 ]] || { echo "[ERROR] --skimage-version requires a value" >&2; exit 2; }
            skimage_version="$2"
            shift 2
            ;;
        --open-clip-version)
            [[ $# -ge 2 ]] || { echo "[ERROR] --open-clip-version requires a value" >&2; exit 2; }
            open_clip_version="$2"
            shift 2
            ;;
        --uid)
            [[ $# -ge 2 ]] || { echo "[ERROR] --uid requires a value" >&2; exit 2; }
            runtime_uid="$2"
            shift 2
            ;;
        --gid)
            [[ $# -ge 2 ]] || { echo "[ERROR] --gid requires a value" >&2; exit 2; }
            runtime_gid="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            build_args+=("$@")
            break
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            echo "Use -- before additional docker build options." >&2
            exit 2
            ;;
    esac
done

if [[ ! "$runtime_uid" =~ ^[1-9][0-9]*$ || ! "$runtime_gid" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] Runtime UID/GID must be non-zero numeric IDs. Do not run this script with sudo." >&2
    exit 2
fi

command -v docker >/dev/null 2>&1 || { echo "[ERROR] docker is not installed." >&2; exit 1; }
docker info >/dev/null 2>&1 || {
    echo "[ERROR] Cannot access the Docker daemon. Configure Docker group access; do not run this script with sudo." >&2
    exit 1
}

if ! docker image inspect "$base_image" >/dev/null 2>&1; then
    echo "[INFO] Base image is not local; pulling: $base_image"
    docker pull "$base_image"
fi

echo "[INFO] Base image: $base_image"
echo "[INFO] Output image: $image_name"
echo "[INFO] vector-quantize-pytorch: $vq_version"
echo "[INFO] scikit-image: $skimage_version"
echo "[INFO] open-clip-torch: $open_clip_version"
echo "[INFO] Runtime UID:GID: ${runtime_uid}:${runtime_gid}"

docker build \
    --pull=false \
    --build-arg "ISAACLAB_BASE_IMAGE=$base_image" \
    --build-arg "VECTOR_QUANTIZE_PYTORCH_VERSION=$vq_version" \
    --build-arg "SCIKIT_IMAGE_VERSION=$skimage_version" \
    --build-arg "OPEN_CLIP_TORCH_VERSION=$open_clip_version" \
    --build-arg "CHIP_UID=$runtime_uid" \
    --build-arg "CHIP_GID=$runtime_gid" \
    --build-arg HTTP_PROXY= \
    --build-arg HTTPS_PROXY= \
    --build-arg ALL_PROXY= \
    --build-arg http_proxy= \
    --build-arg https_proxy= \
    --build-arg all_proxy= \
    --build-arg 'NO_PROXY=*' \
    --build-arg 'no_proxy=*' \
    --file "$SCRIPT_DIR/Dockerfile" \
    --tag "$image_name" \
    "${build_args[@]}" \
    "$SCRIPT_DIR"

echo "[INFO] Built $image_name"
