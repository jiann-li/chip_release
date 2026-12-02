#!/usr/bin/env bash

set -Eeuo pipefail

runtime_uid="${CHIP_RUNTIME_UID:-}"
runtime_gid="${CHIP_RUNTIME_GID:-}"

if [[ "$(id -u)" != "0" ]]; then
    echo "[ERROR] chip-volume-init must run as root." >&2
    exit 1
fi

if [[ ! "$runtime_uid" =~ ^[1-9][0-9]*$ || ! "$runtime_gid" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] CHIP_RUNTIME_UID and CHIP_RUNTIME_GID must be non-zero numeric IDs." >&2
    exit 1
fi

volume_paths=(
    /workspace/CHIP/chip/data/assets/.cached
    /isaac-sim/kit/cache
    /isaac-sim/kit/data
    /isaac-sim/kit/logs/Kit/Isaac-Sim
    /home/chip/.cache/ov
    /home/chip/.cache/pip
    /home/chip/.cache/huggingface
    /home/chip/.cache/clip
    /home/chip/.cache/warp
    /home/chip/.cache/nvidia/GLCache
    /home/chip/.nv/ComputeCache
    /home/chip/.local/share/ov/data
    /home/chip/.nvidia-omniverse/logs
)

for path in "${volume_paths[@]}"; do
    mkdir -p "$path"
    marker="$path/.chip-owner-${runtime_uid}-${runtime_gid}"
    owner="$(stat -c '%u:%g' "$path")"
    if [[ "$owner" != "${runtime_uid}:${runtime_gid}" || ! -e "$marker" ]]; then
        echo "[INFO] Initializing volume ownership: $path -> ${runtime_uid}:${runtime_gid}"
        chown -R "${runtime_uid}:${runtime_gid}" "$path"
        touch "$marker"
        chown "${runtime_uid}:${runtime_gid}" "$marker"
    fi
done
