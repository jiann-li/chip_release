ARG ISAACLAB_BASE_IMAGE=nvcr.io/nvidia/isaac-lab:2.3.2
FROM ${ISAACLAB_BASE_IMAGE}

SHELL ["/bin/bash", "-lc"]

ARG VECTOR_QUANTIZE_PYTORCH_VERSION=1.31.0
ARG SCIKIT_IMAGE_VERSION=0.25.2
ARG OPEN_CLIP_TORCH_VERSION=3.3.0
ARG CHIP_UID=1000
ARG CHIP_GID=1000

# Clear proxy variables explicitly so these small PyPI downloads use a direct connection.
RUN env \
    -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY='*' no_proxy='*' PIP_DISABLE_PIP_VERSION_CHECK=1 \
    /workspace/isaaclab/isaaclab.sh -p -m pip install --no-cache-dir \
    "vector-quantize-pytorch==${VECTOR_QUANTIZE_PYTORCH_VERSION}" \
    "scikit-image==${SCIKIT_IMAGE_VERSION}" \
    "open-clip-torch==${OPEN_CLIP_TORCH_VERSION}" \
    && /workspace/isaaclab/isaaclab.sh -p -c "import open_clip, skimage, vector_quantize_pytorch"

# Reuse the base image's Ubuntu account so generated files use the host
# developer's UID/GID. Membership in isaac-sim is required to traverse
# /isaac-sim, which is owned by UID/GID 1234 in the NVIDIA image.
RUN set -eux; \
    if [[ "${CHIP_UID}" == "0" || "${CHIP_GID}" == "0" ]]; then \
        echo "CHIP_UID and CHIP_GID must be non-zero" >&2; \
        exit 1; \
    fi; \
    uid_owner="$(getent passwd "${CHIP_UID}" | cut -d: -f1 || true)"; \
    if [[ -n "${uid_owner}" && "${uid_owner}" != "ubuntu" ]]; then \
        echo "CHIP_UID ${CHIP_UID} is already owned by ${uid_owner}" >&2; \
        exit 1; \
    fi; \
    gid_owner="$(getent group "${CHIP_GID}" | cut -d: -f1 || true)"; \
    if [[ -z "${gid_owner}" ]]; then \
        groupmod --gid "${CHIP_GID}" ubuntu; \
        gid_owner="ubuntu"; \
    fi; \
    usermod --login chip --home /home/chip --move-home ubuntu; \
    usermod --uid "${CHIP_UID}" --gid "${gid_owner}" chip; \
    usermod --append --groups isaac-sim chip; \
    install -d -o chip -g "${gid_owner}" \
        /home/chip/.cache/ov \
        /home/chip/.cache/pip \
        /home/chip/.cache/huggingface \
        /home/chip/.cache/clip \
        /home/chip/.cache/warp \
        /home/chip/.cache/nvidia/GLCache \
        /home/chip/.nv/ComputeCache \
        /home/chip/.local/share/ov/data \
        /home/chip/.nvidia-omniverse/logs \
        /workspace/CHIP/chip/data/assets/.cached; \
    install -d -o chip -g "${gid_owner}" \
        /isaac-sim/kit/cache \
        /isaac-sim/kit/data \
        /isaac-sim/kit/logs/Kit/Isaac-Sim; \
    chown -R chip:"${gid_owner}" /home/chip /workspace/CHIP

COPY --chmod=0755 volume_init.sh /usr/local/bin/chip-volume-init

LABEL io.chip.runtime.uid="${CHIP_UID}" \
      io.chip.runtime.gid="${CHIP_GID}"

ENV HOME=/home/chip \
    USER=chip \
    LOGNAME=chip \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/CHIP

WORKDIR /workspace/CHIP

# Keep the development image interactive. docker_run.sh replaces the entrypoint
# when a command is supplied, while Docker preserves this non-root user.
USER chip
ENTRYPOINT ["/bin/bash"]
