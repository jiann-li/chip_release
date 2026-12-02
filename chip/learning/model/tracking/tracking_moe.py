from rl_games.algos_torch.models import BaseModel, BaseModelNetwork


class TrackingMoE(BaseModel):
    """
    Mixture of Experts model for tracking policy with label-based hard routing.

    This model wraps the TrackingMoENetworkBuilder for RL-Games integration.
    """

    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network

    def build(self, config):
        net = self.network_builder.build("tracking_moe", **config)
        obs_shape = config["input_shape"]
        normalize_value = config.get("normalize_value", False)
        normalize_input = config.get("normalize_input", False)
        value_size = config.get("value_size", 1)
        return TrackingMoE.Network(
            net,
            obs_shape=obs_shape,
            normalize_value=normalize_value,
            normalize_input=normalize_input,
            value_size=value_size,
        )

    class Network(BaseModelNetwork):
        def __init__(self, a2c_network, **kwargs):
            BaseModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network

        def is_rnn(self):
            return self.a2c_network.is_rnn()

        def get_value_layer(self):
            return self.a2c_network.get_value_layer()

        def get_default_rnn_state(self):
            return self.a2c_network.get_default_rnn_state()

        def forward(self, input_dict):
            is_train = input_dict.get("is_train", True)
            is_oracle = input_dict.get("is_oracle", False)
            prev_actions = input_dict.get("prev_actions", None)
            action_dist, value, states, loss_dict = self.a2c_network(input_dict)

            if is_oracle:
                return action_dist

            if is_train:
                result = {
                    "prev_neglogp": action_dist.neg_log_prob(prev_actions),
                    "values": value,
                    "entropy": action_dist.entropy(),
                    "rnn_states": states,
                    "loss_dict": loss_dict,
                    "action_dist": action_dist,
                }
                return result
            else:
                sampled_action = action_dist.selected_action
                result = {
                    "neglogpacs": action_dist.neg_log_prob(sampled_action),
                    "values": value,
                    "actions": sampled_action,
                    "argmax_actions": action_dist.mode(),
                    "rnn_states": states,
                    "dist_params": action_dist.distribution_params,
                    "action_dist": action_dist,
                }
                return result

        def load_pretrained_model_state_dict(self, weight):
            """
            Load pretrained weights for MoE model.

            Supports two modes:
            1. Loading from a non-MoE checkpoint - copies weights to all experts
            2. Loading from an MoE checkpoint - direct weight mapping

            Note: Per-expert checkpoints are loaded during network construction
            via MoEPiNet.load_expert_checkpoints() based on the 'checkpoint'
            field in each expert's config.
            """
            model_dict = self.state_dict()

            # Check if loading from a non-MoE checkpoint (e.g., tracking_multi_mlp)
            # and need to copy weights to all experts
            is_moe_checkpoint = any("experts" in key for key in weight.keys())
            has_experts = any("experts" in key for key in model_dict.keys())

            if has_experts and not is_moe_checkpoint:
                print("Loading from non-MoE checkpoint. Copying weights to all experts.")
                new_weight = {}

                # Find number of experts
                num_experts = 0
                for key in model_dict.keys():
                    if "pi_net.experts." in key:
                        expert_idx = int(key.split("pi_net.experts.")[1].split(".")[0])
                        num_experts = max(num_experts, expert_idx + 1)

                for key, value in weight.items():
                    if "pi_net." in key and "experts" not in key:
                        # This is a pi_net weight from non-MoE model
                        suffix = key.split("pi_net.")[1]
                        for i in range(num_experts):
                            new_key = f"a2c_network.pi_net.experts.{i}.{suffix}"
                            new_weight[new_key] = value.clone()
                            print(f"  Copied {key} -> {new_key}")
                    else:
                        new_weight[key] = value
                weight = new_weight

            # Load matching weights
            loaded_keys = []
            for key in model_dict:
                if key in weight and model_dict[key].shape == weight[key].shape:
                    model_dict[key].copy_(weight[key])
                    loaded_keys.append(key)

            print(f"Loaded {len(loaded_keys)} matching weights into MoE model")
            self.load_state_dict(model_dict)
