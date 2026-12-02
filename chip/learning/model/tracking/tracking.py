from rl_games.algos_torch.models import BaseModel, BaseModelNetwork


class TrackingPolicyModel(BaseModel):
    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network

    def build(self, config):
        net = self.network_builder.build("tracking", **config)
        obs_shape = config["input_shape"]
        normalize_value = config.get("normalize_value", False)
        normalize_input = config.get("normalize_input", False)
        value_size = config.get("value_size", 1)
        return TrackingPolicyModel.Network(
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

        def load_pretrained_model_state_dict(self, weight, reuse_keys=None):
            """Load pretrained weights with flexible key matching and shape validation.

            Args:
                weight: State dict from checkpoint
                reuse_keys: List of key patterns to load. If None, defaults to ["pi_net", "a2c_network.std"]
            """
            if reuse_keys is None:
                reuse_keys = ["pi_net", "a2c_network.std"]

            model_dict = self.state_dict()
            pretrained_dict = {}
            shape_mismatch = []
            missing_in_checkpoint = []

            for key in model_dict:
                if any(reuse_key in key for reuse_key in reuse_keys):
                    if key in weight:
                        if model_dict[key].shape == weight[key].shape:
                            pretrained_dict[key] = weight[key]
                        else:
                            shape_mismatch.append(
                                f"{key}: model {model_dict[key].shape} vs checkpoint {weight[key].shape}"
                            )
                    else:
                        missing_in_checkpoint.append(key)

            # Load the matched weights
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)

            # Print loading summary
            print(f"Loaded {len(pretrained_dict)} parameters from pretrained checkpoint")
            if shape_mismatch:
                print(f"Shape mismatches (skipped): {shape_mismatch[:5]}{'...' if len(shape_mismatch) > 5 else ''}")
            if missing_in_checkpoint:
                print(
                    f"Missing in checkpoint (skipped): {missing_in_checkpoint[:5]}{'...' if len(missing_in_checkpoint) > 5 else ''}"
                )
