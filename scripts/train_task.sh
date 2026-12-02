#!/usr/bin/env bash

set -eo pipefail

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
script_name="${CHIP_TRAIN_SCRIPT_NAME:-train_task.sh}"
task_name="${CHIP_TRAIN_DEFAULT_TASK:-Unitree-G1-Multitask-v0}"
cfg_train=""
max_iterations="${CHIP_TRAIN_DEFAULT_MAX_ITERATIONS:-10000}"
num_envs=""
proc_per_node=1
master_port="${MASTER_PORT:-29500}"
log_root_path="${CHIP_LOG_ROOT_PATH:-}"
experiment_name=""
pretrained=""
checkpoint=""
oracle=""
default_manifest="${CHIP_TRAIN_DEFAULT_SCENE_MANIFEST:-}"
scene_manifest="$default_manifest"
scene_seed="${CHIP_TRAIN_DEFAULT_SCENE_SEED:-}"
seed=""
depth=false
headless=true
debug=false
wandb=false
wandb_entity="${WANDB_ENTITY:-}"
wandb_project="${WANDB_PROJECT:-}"
wandb_name=""
prior_only=false
extra_args=()

usage() {
    cat <<EOF
Usage: scripts/$script_name [OPTIONS] [-- RUNNER_ARGS...]

  --task NAME                  Isaac Lab task (default: $task_name).
  --cfg-train NAME             Registered agent configuration.
  --num-envs N                 Environments per GPU (default: 4096).
  --proc-per-node N            Single-node GPU worker count (default: 1).
  --master-port PORT           Distributed rendezvous port (default: $master_port).
  --cuda DEVICES               Override the inherited CUDA_VISIBLE_DEVICES.
  --max-iterations N|config    Training budget (default: $max_iterations).
                               'config' uses max_epochs from the selected YAML.
  --pretrained-checkpoint PATH Initialize model weights from a checkpoint.
  --checkpoint PATH            Resume a complete training checkpoint.
  --oracle-checkpoint PATH     Override the teacher for behavior cloning.
  --prior-only                 Freeze the encoder, decoder and quantizer.
  --depth                      Use depth observations for navigation or loco-manipulation.
  --scene-manifest PATH        Set the scene manifest for scene-based tasks.
  --scene-seed N               Set the scene sampling seed.
  --seed N                     Set the training seed.
  --exp-name NAME              Set the experiment name.
  --log-root-path PATH         Set the output root (default: CHIP_LOG_ROOT_PATH or outputs/).
  --wandb                      Enable W&B. Set WANDB_ENTITY or pass --wandb-entity.
  --debug                      Launch through debugpy on port 5678.
  --render                     Enable the viewer when a display is available.
  --hydra-override KEY=VALUE   Apply a Hydra override. Bare KEY=VALUE is also accepted.
  -h, --help                   Show this help.
EOF
}

die() {
    echo "[ERROR] $*" >&2
    exit 2
}

passthrough=false
while (($#)); do
    arg=$1
    shift
    if $passthrough; then
        # Consume native checkpoint/config flags here so validation sees the effective values.
        case "${arg%%=*}" in
            --task|--cfg_train|--pretrained_model_checkpoint|--checkpoint|--oracle_model_checkpoint0|\
            --wandb|--wandb-entity|--wandb-project-name|--wandb-name) ;;
            *) extra_args+=("$arg"); continue ;;
        esac
    fi
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --) passthrough=true; continue ;;
        --depth) depth=true; continue ;;
        --render) headless=false; continue ;;
        --debug) debug=true; continue ;;
        --wandb) wandb=true; continue ;;
        --prior-only|--prior_only) prior_only=true; continue ;;
        -*) ;;  # Options with values are handled below.
        *=*) extra_args+=("$arg"); continue ;;
        *)
            # Preserve positional arguments for Tracking [cfg] [name] and Upper [checkpoint] [cfg] [name].
            case "$script_name" in
                train_tracking.sh|train_task.sh) ;;
                *) die "Unexpected positional argument $arg." ;;
            esac
            if [[ $script_name == train_task.sh && -z $pretrained ]]; then
                pretrained=$arg
            elif [[ -z $cfg_train ]]; then
                cfg_train=$arg
            elif [[ -z $experiment_name ]]; then
                experiment_name=$arg
            else
                die "Unexpected positional argument $arg."
            fi
            continue ;;
    esac

    option=${arg%%=*}
    value=${1:-}
    if [[ $arg == *=* ]]; then
        value=${arg#*=}
    fi
    case "${option//_/-}" in
        --task) task_name=$value ;;
        --cfg-train) cfg_train=$value ;;
        --num-envs) num_envs=$value ;;
        --proc-per-node|--num-gpus) proc_per_node=$value ;;
        --master-port) master_port=$value ;;
        --cuda) export CUDA_VISIBLE_DEVICES="$value" ;;
        --max-iterations) max_iterations=$value ;;
        --pretrained-checkpoint|--pretrained-model-checkpoint) pretrained=$value ;;
        --checkpoint) checkpoint=$value ;;
        --oracle-checkpoint|--oracle-model-checkpoint0) oracle=$value ;;
        --scene-manifest) scene_manifest=$value ;;
        --scene-seed|--scene-sampling-seed) scene_seed=$value ;;
        --seed) seed=$value ;;
        --exp-name|--experiment-name|--full-experiment-name) experiment_name=$value ;;
        --log-root-path) log_root_path=$value ;;
        --wandb-entity) wandb_entity=$value ;;
        --wandb-project-name) wandb_project=$value ;;
        --wandb-name) wandb_name=$value ;;
        --hydra-override) extra_args+=("$value") ;;
        *) die "Unknown option $option. Pass native runner options after --." ;;
    esac
    [[ -n $value && $value != --* ]] || die "$option requires a value."
    if [[ $arg != *=* ]]; then shift; fi
done

default_cfg="${CHIP_TRAIN_DEFAULT_CFG_TRAIN:-}"
enable_depthmap="${CHIP_TRAIN_DEFAULT_ENABLE_DEPTHMAP:-}"
default_name=""
if $depth; then
    case "$task_name" in
        Unitree-G1-SceneNavigation-v0) default_cfg=vq_prior_ppo_nav_depth ;;
        Unitree-G1-Locomanipulation-v0) default_cfg=vq_prior_ppo_locomanip_depth ;;
        *) die "--depth requires the SceneNavigation or Locomanipulation training task." ;;
    esac
    enable_depthmap=true
elif [[ $scene_manifest == "$default_manifest" ]]; then
    default_name="${CHIP_TRAIN_DEFAULT_EXPERIMENT_NAME:-}"
fi
cfg_train="${cfg_train:-$default_cfg}"

# Hydra overrides are applied by run.py. Leave preset defaults out when the caller supplies the same key.
hydra_pretrained=false
for arg in "${extra_args[@]}"; do
    override=${arg#++}
    case "${override#+}" in
        agent.params.config.pretrained_model_checkpoint=*)
            case "${override#*=}" in
                ""|null|'""'|"''") hydra_pretrained=false ;;
                *) hydra_pretrained=true ;;
            esac ;;
        env.enable_depthmap=*) enable_depthmap="" ;;
        env.scene_manager.occupancy.scene_data_files=*) scene_manifest=""; default_name="" ;;
        env.scene_manager.sampling_seed=*) scene_seed="" ;;
    esac
done
experiment_name="${experiment_name:-${default_name:-$cfg_train}}"
if [[ -z $experiment_name && $script_name != train_tracking.sh ]]; then
    experiment_name=$task_name
fi
if [[ -z $checkpoint ]] && ! $hydra_pretrained; then
    pretrained="${pretrained:-${CHIP_TRAIN_DEFAULT_PRETRAINED_MODEL_CHECKPOINT:-}}"
fi
isaac_launcher="${ISAACLAB_PATH:-/workspace/isaaclab}/isaaclab.sh"
if [[ -x $isaac_launcher ]]; then
    launcher=("$isaac_launcher" -p)
elif command -v python >/dev/null; then
    launcher=(python)
else
    launcher=(python3)
fi

requires_pretrained=true
case "$task_name" in
    Unitree-G1-Tracking-v0|Unitree-G1-Tracking-Play-v0) requires_pretrained=$prior_only ;;
esac
case "$cfg_train" in
    distill_vq_prior|distill_vq_film_prior)
        requires_pretrained=true
        if [[ -n $oracle ]]; then
            die "$cfg_train trains the prior. Supply first-stage weights with --pretrained-checkpoint."
        fi
        if [[ -n $pretrained && ! -f $pretrained ]]; then
            die "First-stage checkpoint not found: $pretrained"
        fi
        if [[ -z $pretrained && -z $checkpoint ]] && ! $hydra_pretrained; then
            # A customized agent YAML can also provide the weights. Resolve interpolations in run.py.
            agent_yaml="$script_dir/../chip/env/tasks/unitree_g1/agents/$cfg_train.yaml"
            if "${launcher[@]}" -c '
import sys
import yaml
with open(sys.argv[1]) as stream:
    config = yaml.safe_load(stream)["params"]["config"]
sys.exit(not bool(config.get("pretrained_model_checkpoint")))
' "$agent_yaml"; then
                requires_pretrained=false
            fi
        fi
        ;;
esac
if $requires_pretrained && [[ -z $pretrained && -z $checkpoint ]] && ! $hydra_pretrained; then
    die "${cfg_train:-$task_name} requires --pretrained-checkpoint to initialize weights or --checkpoint to resume."
fi

if [[ -z $num_envs ]] && $debug; then
    num_envs="${CHIP_TRAIN_DEBUG_NUM_ENVS:-}"
    if [[ $script_name == train_task.sh ]]; then num_envs=1024; fi
fi
num_envs="${num_envs:-4096}"
[[ $num_envs =~ ^[1-9][0-9]*$ ]] || die "--num-envs must be a positive integer."
[[ $proc_per_node =~ ^[1-9][0-9]*$ ]] || die "--proc-per-node must be a positive integer."
if ((proc_per_node > 1)) && [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    IFS=, read -r -a visible_devices <<< "$CUDA_VISIBLE_DEVICES"
    if ((proc_per_node > ${#visible_devices[@]})); then
        die "--proc-per-node $proc_per_node exceeds the devices in CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'."
    fi
fi
[[ $master_port =~ ^[1-9][0-9]*$ ]] && ((master_port <= 65535)) || die "Invalid --master-port."
[[ $max_iterations == config || $max_iterations =~ ^[1-9][0-9]*$ ]] || die "--max-iterations requires N or config."
[[ -z $seed || $seed =~ ^-?[0-9]+$ ]] || die "--seed must be an integer."
[[ -z $scene_seed || $scene_seed =~ ^[0-9]+$ ]] || die "--scene-seed must be a nonnegative integer."
case "$enable_depthmap" in
    ""|true|false) ;;
    *) die "Invalid depthmap setting $enable_depthmap." ;;
esac

run_args=(--task "$task_name" --num_envs "$num_envs")
[[ -z $experiment_name ]] || run_args+=(--full_experiment_name "$experiment_name")
[[ -z $cfg_train ]] || run_args+=(--cfg_train "$cfg_train")
[[ $max_iterations == config ]] || run_args+=(--max_iterations "$max_iterations")
[[ -z $pretrained ]] || run_args+=(--pretrained_model_checkpoint "$pretrained")
[[ -z $checkpoint ]] || run_args+=(--checkpoint "$checkpoint")
[[ -z $oracle ]] || run_args+=(--oracle_model_checkpoint0 "$oracle")
[[ -z $seed ]] || run_args+=(--seed "$seed")
[[ -z $log_root_path ]] || run_args+=(--log_root_path "$log_root_path")
[[ -z $enable_depthmap ]] || run_args+=("env.enable_depthmap=$enable_depthmap")
[[ -z $scene_seed ]] || run_args+=("env.scene_manager.sampling_seed=$scene_seed")
if [[ -n $scene_manifest ]]; then
    # Quote the path inside Hydra's list literal, including spaces and commas.
    manifest_value=${scene_manifest//\\/\\\\}
    manifest_value=${manifest_value//\"/\\\"}
    run_args+=("env.scene_manager.occupancy.scene_data_files=[\"$manifest_value\"]")
fi
if $prior_only; then
    run_args+=("agent.params.network.freezed_params=[encoder,decoder,quantizer]")
fi
if $headless || [[ -z ${DISPLAY:-} ]]; then
    run_args+=(--headless)
fi
if $wandb; then
    [[ -n $wandb_entity ]] || die "--wandb requires WANDB_ENTITY or --wandb-entity."
    if [[ -z $wandb_project ]]; then
        case "$task_name" in
            Unitree-G1-Tracking-v0) wandb_project=Unitree_G1_Tracking_Object ;;
            *) wandb_project=Unitree_G1_Moving_Object ;;
        esac
    fi
    run_args+=(--wandb --wandb-entity "$wandb_entity" --wandb-project-name "$wandb_project"
        --wandb-name "${wandb_name:-${experiment_name:-$task_name}@$(date +%Y%m%d_%H%M%S)}")
fi

if $debug; then
    launcher+=(-m debugpy --listen 5678)
fi
if ((proc_per_node > 1)); then
    launcher+=(-m torch.distributed.run --nproc_per_node="$proc_per_node" --nnodes=1 --node_rank=0
        --master_addr=localhost --master_port="$master_port")
    run_args+=(--distributed)
fi
exec "${launcher[@]}" "$script_dir/rl_games/run.py" "${run_args[@]}" "${extra_args[@]}"
