import math

import hydra
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from rl_games.algos_torch import network_builder
from torch.nn.parameter import Parameter

from chip.learning.distributions import DiagGaussianDistribution


class MoEPiNet(nn.Module):
    """
    Mixture of Experts Policy Network with label-based hard routing.

    The routing is determined by an external label in obs_dict, not learned.
    Each expert is a MultiHeadedMLP network.
    """

    def __init__(self, experts, expert_label_key="expert_label"):
        super().__init__()
        self.expert_label_key = expert_label_key

        # Create N expert networks from the list of configs
        # Each config may have a 'checkpoint' field for loading pretrained weights
        expert_modules = []
        self.expert_checkpoints = []
        for expert_cfg in experts:
            # Extract checkpoint path if present (not used by hydra.instantiate)
            # Handle both DictConfig and regular dict
            if OmegaConf.is_config(expert_cfg):
                checkpoint = expert_cfg.get("checkpoint", "")
                # Create a copy without the checkpoint field for instantiation
                expert_cfg_clean = OmegaConf.to_container(expert_cfg, resolve=True)
                expert_cfg_clean.pop("checkpoint", None)
            else:
                checkpoint = expert_cfg.get("checkpoint", "") if isinstance(expert_cfg, dict) else ""
                expert_cfg_clean = {k: v for k, v in expert_cfg.items() if k != "checkpoint"}

            self.expert_checkpoints.append(checkpoint)
            expert_modules.append(hydra.utils.instantiate(expert_cfg_clean))

        self.experts = nn.ModuleList(expert_modules)
        self.num_experts = len(self.experts)
        self.num_out = self.experts[0].num_out
        self.min_std = None

    def load_expert_checkpoints(self):
        """Load pretrained checkpoints for each expert if specified."""
        stds = []
        for i, (expert, checkpoint_path) in enumerate(zip(self.experts, self.expert_checkpoints)):
            if checkpoint_path:
                print(f"Loading checkpoint for expert {i}: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

                # Handle different checkpoint formats
                if "model" in checkpoint:
                    state_dict = checkpoint["model"]
                else:
                    state_dict = checkpoint

                # Extract pi_net weights and map to this expert
                expert_state_dict = {}
                for key, value in state_dict.items():
                    # Look for pi_net weights (from tracking model checkpoint)
                    if "a2c_network.pi_net." in key:
                        # Remove prefix to get the expert's internal key
                        new_key = key.replace("a2c_network.pi_net.", "")
                        expert_state_dict[new_key] = value
                    elif "pi_net." in key and "experts" not in key:
                        new_key = key.replace("pi_net.", "")
                        expert_state_dict[new_key] = value

                    # Check for std/sigma
                    if "a2c_network.sigma" in key or "a2c_network.std" in key:
                        stds.append(value)

                if expert_state_dict:
                    # Load weights into expert
                    missing, unexpected = expert.load_state_dict(expert_state_dict, strict=True)
                    if missing:
                        print(f"  Expert {i} missing keys: {missing}")
                    if unexpected:
                        print(f"  Expert {i} unexpected keys: {unexpected}")
                    print(f"  Successfully loaded {len(expert_state_dict)} weights for expert {i}")
                else:
                    raise ValueError(f"  Warning: No pi_net weights found in checkpoint for expert {i}")

        if stds:
            # Use the minimum std from all experts
            self.min_std = torch.stack(stds).min(dim=0)[0]
            print(f"Loaded minimum std from experts: {self.min_std.mean().item():.4f}")

    def forward(self, obs_dict, return_norm_obs=False, **kwargs):
        """
        Forward pass with label-based expert selection.

        Args:
            obs_dict: Dictionary containing observations and expert_label
            return_norm_obs: Whether to return normalized observations

        Returns:
            actions: Output actions from selected experts
        """
        # Get expert labels from obs_dict (shape: [batch_size] or [batch_size, 1])
        expert_labels = obs_dict[self.expert_label_key].long()
        if expert_labels.dim() > 1:
            expert_labels = expert_labels.squeeze(-1)

        batch_size = expert_labels.shape[0]
        device = expert_labels.device

        # Initialize output tensor
        outputs = torch.zeros(batch_size, self.num_out, device=device)

        # Process each expert's batch
        for i, expert in enumerate(self.experts):
            mask = expert_labels == i
            if mask.any():
                # Create masked obs_dict for this expert
                masked_obs = {k: v[mask] if isinstance(v, torch.Tensor) else v for k, v in obs_dict.items()}
                expert_output = expert(masked_obs, return_norm_obs=False)
                outputs[mask] = expert_output

        if return_norm_obs:
            # For simplicity, return empty norm_obs dict when using MoE
            return {"outs": outputs}
        return outputs


class MoEValueNet(nn.Module):
    """
    Mixture of Experts Value Network with label-based hard routing.

    Can optionally share value network across all experts or have separate ones.
    """

    def __init__(self, value_net, num_experts=1, expert_label_key="expert_label", shared=True):
        super().__init__()
        self.num_experts = num_experts
        self.expert_label_key = expert_label_key
        self.shared = shared

        if shared:
            # Single shared value network
            self.value_net = hydra.utils.instantiate(value_net)
            self.num_out = self.value_net.num_out
        else:
            # Separate value network per expert
            self.value_nets = nn.ModuleList([hydra.utils.instantiate(value_net) for _ in range(num_experts)])
            self.num_out = self.value_nets[0].num_out

    def forward(self, obs_dict, **kwargs):
        if self.shared:
            return self.value_net(obs_dict)
        else:
            # Label-based routing for value network
            expert_labels = obs_dict[self.expert_label_key].long()
            if expert_labels.dim() > 1:
                expert_labels = expert_labels.squeeze(-1)

            batch_size = expert_labels.shape[0]
            device = expert_labels.device
            outputs = torch.zeros(batch_size, self.num_out, device=device)

            for i, value_net in enumerate(self.value_nets):
                mask = expert_labels == i
                if mask.any():
                    masked_obs = {k: v[mask] if isinstance(v, torch.Tensor) else v for k, v in obs_dict.items()}
                    outputs[mask] = value_net(masked_obs)

            return outputs


class TrackingMoENetworkBuilder(network_builder.A2CBuilder):
    """Network builder for label-based Mixture of Experts tracking policy."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, name, **kwargs):
        net = TrackingMoENetworkBuilder.Network(self.params, **kwargs)
        return net

    class Network(network_builder.A2CBuilder.Network):
        def __init__(self, params, **kwargs):
            network_builder.NetworkBuilder.BaseNetwork.__init__(self)
            self.value_size = kwargs.get("value_size", 1)
            action_dim = kwargs.get("action_space").shape[0]

            self.expert_label_key = params.get("expert_label_key", "expert_label")

            # Build MoE policy network from list of expert configs
            self.pi_net = MoEPiNet(
                experts=params["pi_net"],
                expert_label_key=self.expert_label_key,
            )
            self.num_experts = self.pi_net.num_experts

            # Load expert checkpoints if specified in config
            self.pi_net.load_expert_checkpoints()

            # Action std parameter
            self.min_action_logstd = math.log(params["min_action_std"]) if "min_action_std" in params else None
            actor_log_std = params["space"]["continuous"]["sigma_init"]["val"]
            fixed_sigma = params["space"]["continuous"]["fixed_sigma"]

            # Initialize std
            initial_std = torch.ones(action_dim) * math.exp(actor_log_std)

            # Overwrite with minimum std from experts if available
            if self.pi_net.min_std is not None:
                print(f"Overwriting initial std with minimum std from experts: {self.pi_net.min_std.mean().item():.4f}")
                # Ensure shape match
                if self.pi_net.min_std.shape == initial_std.shape:
                    initial_std = self.pi_net.min_std
                else:
                    print(
                        f"Warning: Expert std shape {self.pi_net.min_std.shape} mismatch with action dim {initial_std.shape}"
                    )

            self.std = Parameter(initial_std, requires_grad=not fixed_sigma)

            # Build value network (shared or per-expert)
            if "value_net" in params:
                shared_value = params.get("shared_value_net", True)
                if shared_value:
                    self.value_net = hydra.utils.instantiate(params["value_net"])
                else:
                    self.value_net = MoEValueNet(
                        value_net=params["value_net"],
                        num_experts=self.num_experts,
                        expert_label_key=self.expert_label_key,
                        shared=False,
                    )
            else:
                self.value_net = None

            self.has_rnn = False

        def is_rnn(self):
            return self.has_rnn

        def forward(self, obs_dict):
            is_oracle = obs_dict.get("is_oracle", False)
            no_value = obs_dict.get("no_value", False)
            obs = obs_dict["obs"]

            # Get action mean from MoE policy
            mus = self.pi_net(obs)

            # Build action distribution
            log_std = torch.clip(torch.log(self.std), min=self.min_action_logstd)
            action_dist = DiagGaussianDistribution(mus, log_std)

            if is_oracle:
                return (action_dist, None, None, None)

            # Compute value
            if no_value or self.value_net is None:
                value = torch.zeros_like(next(iter(obs.values()))[:, 0].unsqueeze(1))
            else:
                value = self.value_net(obs)

            states = None
            loss_dict = {}  # No MoE-specific losses since routing is label-based

            return action_dist, value, states, loss_dict

        def reset(self):
            pass
