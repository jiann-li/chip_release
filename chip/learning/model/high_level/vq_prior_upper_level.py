import torch
from rl_games.algos_torch.models import BaseModel, BaseModelNetwork

from chip.learning.common import pack_sequence_as_structure_like_gym_space


class VQPriorUpperLevel(BaseModel):
    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network

    def build(self, config):
        net = self.network_builder.build("vq_prior_upper_level", **config)
        load_pretrained_keys = net.freezed_params
        init_pretrained_weights = net.init_pretrained_weights
        training_partial_params = net.training_partial_params
        obs_shape = config["input_shape"]
        action_space = config["action_space"]
        normalize_value = config.get("normalize_value", False)
        normalize_input = config.get("normalize_input", False)
        value_size = config.get("value_size", 1)
        return VQPriorUpperLevel.Network(
            net,
            action_space=action_space,
            obs_shape=obs_shape,
            normalize_value=normalize_value,
            normalize_input=normalize_input,
            value_size=value_size,
            load_pretrained_keys=load_pretrained_keys,
            init_pretrained_weights=init_pretrained_weights,
            training_partial_params=training_partial_params,
        )

    class Network(BaseModelNetwork):
        def __init__(self, a2c_network, action_space, **kwargs):
            self.load_pretrained_keys = kwargs.pop("load_pretrained_keys", []) + ["std"]
            self.init_pretrained_weights = kwargs.pop("init_pretrained_weights", False)
            self.training_partial_params = kwargs.pop("training_partial_params", False)
            BaseModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network
            self.action_space = action_space

        def is_rnn(self):
            return self.a2c_network.is_rnn()

        def get_value_layer(self):
            return self.a2c_network.get_value_layer()

        def get_default_rnn_state(self):
            return self.a2c_network.get_default_rnn_state()

        def forward(self, input_dict):
            is_train = input_dict.get("is_train", True)
            prev_actions = input_dict.get("prev_actions", None)
            action_dist, value, states, loss_dict = self.a2c_network(input_dict)
            if is_train:
                prev_neglogp = action_dist["A_Z"].neg_log_prob(prev_actions["A_Z"])
                loss_dict.update(
                    {
                        "entropy_Z": torch.mean(action_dist["A_Z"].entropy()),
                        "entropy_LLC": torch.mean(action_dist["A_LLC"].entropy()),
                    }
                )
                result = {
                    "prev_neglogp": prev_neglogp,
                    "values": value,
                    "entropy": action_dist["A_Z"].entropy(),
                    "rnn_states": states,
                    "loss_dict": loss_dict,
                }
                return result
            else:
                selected_action = pack_sequence_as_structure_like_gym_space(
                    self.action_space,
                    [
                        action_dist[key].selected_action if key == "A_Z" else action_dist[key].mode()
                        for key in action_dist
                    ],
                )
                argmax_actions = pack_sequence_as_structure_like_gym_space(
                    self.action_space, [action_dist[key].mode() for key in action_dist]
                )

                neglogp = action_dist["A_Z"].neg_log_prob(selected_action["A_Z"])
                result = {
                    "neglogpacs": neglogp,
                    "values": value,
                    "actions": selected_action,
                    "rnn_states": states,
                    "argmax_actions": argmax_actions,
                }
                return result

        def load_pretrained_model_state_dict(self, weight):
            # --- Legacy model loading logic ---
            if any("a2c_network.obs_mlps" in key for key in weight.keys()):
                print("Legacy checkpoint detected. Copying 'obs_mlps' weights to all 'input_model' modules.")
                new_weight = {}

                # Define the prefixes for the new input_model locations
                target_prefixes = [
                    "a2c_network.value_net.input_model.mlps.",
                    "a2c_network.pi_net.encoder.input_model.mlps.",
                    # 'a2c_network.pi_net.decoder.input_model.mlps.',
                ]
                # The prior can be optional, so check if it exists in the current model
                if any("a2c_network.pi_net.prior" in key for key in self.state_dict().keys()):
                    target_prefixes.append("a2c_network.pi_net.prior.input_model.mlps.")

                legacy_prefix = "a2c_network.obs_mlps."

                for key, value in weight.items():
                    if key.startswith(legacy_prefix):
                        # This is a legacy obs_mlps weight, extract the suffix
                        suffix = key[len(legacy_prefix) :]
                        # Create a new key for each target submodule and copy the weights
                        for prefix in target_prefixes:
                            new_key = prefix + suffix
                            print(f"  Mapping legacy weight: {key} -> {new_key}")
                            new_weight[new_key] = value
                    else:
                        # This is not a legacy obs_mlps weight, copy it as is
                        new_weight[key] = value
                weight = new_weight
            # --- End of legacy logic ---

            model_dict = self.state_dict()
            param_names = []

            # 1. Load weights for keys specified in load_pretrained_keys
            if self.load_pretrained_keys:
                print(f"Loading pretrained weights for keys: {self.load_pretrained_keys}")
                missing_keys = []
                loaded_keys = []

                for key in model_dict:
                    if "sequence_pos_encoder.pe" in key:
                        continue
                    if "value_mean_std" in key:
                        continue
                    if any(reuse_key in key for reuse_key in self.load_pretrained_keys):
                        if key in weight:
                            if model_dict[key].shape == weight[key].shape:
                                model_dict[key].copy_(weight[key])
                                loaded_keys.append(key)
                            else:
                                raise ValueError(
                                    f"Shape mismatch for key {key}: model {model_dict[key].shape} vs pretrained {weight[key].shape}"
                                )
                        else:
                            missing_keys.append(key)

                if missing_keys:
                    raise ValueError(f"Missing keys in pretrained weights ({len(missing_keys)}): {missing_keys}")
                print(f"Successfully loaded {len(loaded_keys)} parameters.")
                param_names.extend(loaded_keys)

            # 2. Initialize encoder weights from prior if specified
            if self.init_pretrained_weights:
                print("Initializing encoder weights from prior weights.")
                for key in model_dict:
                    if "sequence_pos_encoder.pe" in key:
                        continue
                    if "encoder" in key:
                        target_key = key.replace("encoder", "prior")
                        if target_key in weight and model_dict[key].shape == weight[target_key].shape:
                            model_dict[key].copy_(weight[target_key])
                            print(f"  Initialized {key} from {target_key}")
                        else:
                            print(f"  Warning: Could not initialize {key} from {target_key} (missing or shape mismatch)")

                if self.training_partial_params:
                    print(
                        "Locking encoder transformer backbone FF nets, allowing training of input_models and attention layers."
                    )
                    for name, param in self.named_parameters():
                        if "a2c_network.pi_net.encoder" in name:
                            if "input_model" in name:
                                param.requires_grad = True
                            elif "attn" in name:
                                param.requires_grad = True
                            elif "linear1" in name or "linear2" in name:
                                param.requires_grad = False
                                print(f"  Frozen encoder param: {name}")

            # Load the modified state dict into the model
            self.load_state_dict(model_dict, strict=True)

            # 3. Freeze the loaded parameters
            if param_names:
                for name, param in self.named_parameters():
                    if name in param_names:
                        param.requires_grad = False
                print(f"Loaded and froze {len(param_names)} parameters specified in load_pretrained_keys.")
