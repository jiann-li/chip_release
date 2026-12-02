from typing import Dict, List

import numpy as np
import torch
from hydra.utils import instantiate
from torch import nn

from .common import (
    ProbMask,
)
from .model_utils import get_activation_func


class DynamicOperation:
    """A dynamic operation that doesn't inherit from nn.Module to avoid state_dict storage."""

    def __init__(self, op_type: str, **kwargs):
        self.op_type = op_type
        self.kwargs = kwargs

    def __call__(
        self, x: torch.Tensor, input_dict: Dict[str, torch.Tensor] = None, current_mask: torch.Tensor = None
    ) -> torch.Tensor:
        if self.op_type == "permute":
            return x.permute(*self.kwargs["new_order"])
        elif self.op_type == "reshape":
            return x.reshape(*self.kwargs["new_shape"])
        elif self.op_type == "squeeze":
            return x.squeeze(dim=self.kwargs["squeeze_dim"])
        elif self.op_type == "unsqueeze":
            return x.unsqueeze(dim=self.kwargs["unsqueeze_dim"])
        elif self.op_type == "positional_encoding":
            # This will be handled specially in the transformer
            return x
        elif self.op_type == "encode":
            model = self.kwargs["model"]
            return model(x)
        elif self.op_type == "concat_obs":
            # Concatenate additional observation keys along specified dimension
            obs_keys = self.kwargs["obs_keys"]
            dim = self.kwargs.get("dim", -1)
            reshape = self.kwargs.get("reshape", None)
            tensors = [x]
            for key in obs_keys:
                if input_dict is not None and key in input_dict:
                    obs = input_dict[key]
                    if reshape is not None:
                        new_shape = [-1 if s == "batch_size" else s for s in reshape]
                        obs = obs.reshape(*new_shape)
                    tensors.append(obs)
            return torch.cat(tensors, dim=dim)
        else:
            raise ValueError(f"Unknown operation type: {self.op_type}")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, d_model]
        x = x + self.pe[:, : x.shape[1], :]
        return x


class Transformer(nn.Module):
    def _build_op_sequences(self, config):
        """Builds the dynamic sequences of operations for inputs and outputs."""
        self.input_op_sequences = {}
        self.prob_mask_ops = nn.ModuleDict()

        for model_name, input_config in config.input_models.items():
            op_sequence: List[DynamicOperation] = []
            for op_cfg in input_config.config.get("operations", []):
                if op_cfg.type == "permute":
                    op_sequence.append(DynamicOperation("permute", new_order=op_cfg.new_order))
                elif op_cfg.type == "reshape":
                    # Handle batch_size placeholder during init
                    new_shape = [-1 if s == "batch_size" else s for s in op_cfg.new_shape]
                    op_sequence.append(DynamicOperation("reshape", new_shape=new_shape))
                elif op_cfg.type == "squeeze":
                    op_sequence.append(DynamicOperation("squeeze", squeeze_dim=op_cfg.squeeze_dim))
                elif op_cfg.type == "unsqueeze":
                    op_sequence.append(DynamicOperation("unsqueeze", unsqueeze_dim=op_cfg.unsqueeze_dim))
                elif op_cfg.type == "positional_encoding":
                    # Store a special marker for positional encoding
                    op_sequence.append(DynamicOperation("positional_encoding"))
                elif op_cfg.type == "concat_obs":
                    # Concatenate additional observation keys
                    obs_keys = list(op_cfg.obs_keys) if hasattr(op_cfg, "obs_keys") else []
                    dim = op_cfg.get("dim", -1) if hasattr(op_cfg, "get") else getattr(op_cfg, "dim", -1)
                    reshape = list(op_cfg.reshape) if hasattr(op_cfg, "reshape") else None
                    op_sequence.append(DynamicOperation("concat_obs", obs_keys=obs_keys, dim=dim, reshape=reshape))
                elif op_cfg.type == "encode":
                    model = self.input_models[model_name]
                    obs_key = model.config.obs_key
                    op_sequence.append(DynamicOperation("encode", model=model, obs_key=obs_key))
                elif op_cfg.type == "prob_mask":
                    cond_key = input_config.config.get("mask_key", None)
                    self.prob_mask_ops[model_name] = ProbMask(op_cfg.prob, cond_key)

            self.input_op_sequences[model_name] = op_sequence

        self.output_op_sequence = []
        if config.get("output_processing", None) is not None:
            for op_cfg in config.output_processing:
                if op_cfg.type == "select":
                    self.output_op_sequence.append(DynamicOperation("select", indices=op_cfg.indices))
                elif op_cfg.type == "slice":
                    self.output_op_sequence.append(
                        DynamicOperation("slice", start=op_cfg.start, end=op_cfg.end, step=op_cfg.step)
                    )

    def __init__(self, config, num_out: int | None = None):
        super().__init__()
        self.config = config

        input_models = {}

        for input_key, input_config in config.input_models.items():
            input_models[input_key] = instantiate(input_config)

        self.input_models = nn.ModuleDict(input_models)
        self.sequence_pos_encoder = PositionalEncoding(config.latent_dim)

        # Create identity embeddings for each input model
        self.identity_embeddings = nn.ParameterDict()
        for name in input_models.keys():
            self.identity_embeddings[name] = nn.Parameter(torch.randn(config.latent_dim))

        self._build_op_sequences(config)

        # Transformer layers
        seqTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=config.latent_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_size,
            dropout=config.dropout,
            activation=get_activation_func(config.activation, return_type="functional"),
            batch_first=False,  # Expects [seq_len, batch, dim]
            norm_first=config.get("norm_first", False),
        )
        self.seqTransEncoder = nn.TransformerEncoder(seqTransEncoderLayer, num_layers=config.num_layers)

        if config.get("output_model", None) is not None:
            self.output_model = instantiate(config.output_model)

        self.num_out = num_out if num_out is not None else self.config.transformer_token_size

        # Initialize input models to output zeros initially
        if config.get("zero_init_input_models", False):
            self._zero_init_input_models()

    def _zero_init_input_models(self):
        """Initialize the last linear layer of each input model to output zeros."""
        for model_name, model in self.input_models.items():
            # Find the last Linear layer and zero its weights
            last_linear = None
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    last_linear = module
            if last_linear is not None:
                nn.init.zeros_(last_linear.weight)
                if last_linear.bias is not None:
                    nn.init.zeros_(last_linear.bias)

    def get_extracted_features(self, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Apply probabilistic masking first, as it modifies the input_dict masks
        for model_name, prob_mask_op in self.prob_mask_ops.items():
            mask_keys = self.config.input_models[model_name].config.get("mask_key", None)

            if isinstance(mask_keys, str) or mask_keys is None:
                mask_keys = [mask_keys]

            for mask_key in mask_keys:
                if mask_key and mask_key in input_dict:
                    base_mask = input_dict[mask_key]
                    input_dict[mask_key] = prob_mask_op(base_mask, input_dict)
                else:
                    ref_val = next(iter(input_dict.values()))
                    base_mask = torch.ones(ref_val.shape[0], 1, dtype=torch.bool, device=ref_val.device)
                    input_dict[mask_key] = prob_mask_op(base_mask, input_dict)

        batch_size = next(iter(input_dict.values())).shape[0]
        device = next(iter(input_dict.values())).device
        cat_obs: List[torch.Tensor] = []
        cat_mask: List[torch.Tensor] = []

        for model_idx, (model_name, input_model) in enumerate(self.input_models.items()):
            input_keys = input_model.config.obs_key
            mask_keys = self.config.input_models[model_name].config.get("mask_key", None)
            if isinstance(input_keys, str):
                input_keys = [input_keys]
                mask_keys = [mask_keys]

            for input_key, mask_key in zip(input_keys, mask_keys):
                key_obs = input_dict[input_key]

                # Apply the dynamic sequence of operations
                processed_obs = key_obs
                for op in self.input_op_sequences[model_name]:
                    if op.op_type == "positional_encoding":
                        processed_obs = self.sequence_pos_encoder(processed_obs)
                    else:
                        processed_obs = op(processed_obs, input_dict)

                if processed_obs.dim() == 2:
                    processed_obs = processed_obs.unsqueeze(1)

                # Add identity embedding for this input model
                identity_emb = self.identity_embeddings[model_name]
                processed_obs = processed_obs + identity_emb.unsqueeze(0).unsqueeze(0)

                cat_obs.append(processed_obs)

                if mask_key is not None:
                    key_mask = input_dict[mask_key]
                    if key_mask.ndim == 1:
                        key_mask = key_mask.unsqueeze(1)
                    if key_mask.ndim != 2 or key_mask.shape[0] != batch_size:
                        raise ValueError(
                            f"Mask {mask_key!r} must have shape (batch, tokens), got {tuple(key_mask.shape)}."
                        )

                    token_count = processed_obs.shape[1]
                    if key_mask.shape[1] == 1 and token_count > 1:
                        key_mask = key_mask.expand(-1, token_count)
                    elif key_mask.shape[1] != token_count:
                        raise ValueError(
                            f"Mask {mask_key!r} has {key_mask.shape[1]} tokens, but input {input_key!r} "
                            f"produced {token_count}."
                        )

                    # Transformer expects True for masked, False for valid.
                    key_mask = key_mask.logical_not()
                else:
                    key_mask = torch.zeros(
                        batch_size,
                        processed_obs.shape[1],
                        dtype=torch.bool,
                        device=device,
                    )
                cat_mask.append(key_mask)

        # Concatenate all the features
        final_obs = torch.cat(cat_obs, dim=1)
        final_mask = torch.cat(cat_mask, dim=1)

        # Transformer expects seq_len first: [seq, batch, dim]
        final_obs = final_obs.permute(1, 0, 2)

        # seq_len = final_obs.shape[0]
        # device = final_obs.device
        # reverse_causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=-1)

        # Manually iterate through encoder layers to capture attention maps
        # output = final_obs
        # for mod in self.seqTransEncoder.layers:
        #     # Re-implement the forward pass of TransformerEncoderLayer to get attention
        #     sa_out, attn_weights = mod.self_attn(
        #         output, output, output, attn_mask=reverse_causal_mask, key_padding_mask=final_mask, need_weights=True
        #     )
        #     output = output + mod.dropout1(sa_out)
        #     output = mod.norm1(output)
        #     ff_out = mod.linear2(mod.dropout(mod.activation(mod.linear1(output))))
        #     output = output + mod.dropout2(ff_out)
        #     output = mod.norm2(output)

        output = self.seqTransEncoder(final_obs, mask=None, src_key_padding_mask=final_mask)

        # Apply dynamic output processing
        for op in self.output_op_sequence:
            if op.op_type == "select":
                output = output[op.kwargs["indices"]]
            elif op.op_type == "slice":
                start, end, step = op.kwargs["start"], op.kwargs["end"], op.kwargs["step"]
                output = output[start:end:step]

        if output.dim() > 2:
            output = output.permute(1, 0, 2)  # [batch, seq, dim]
        return output

    def forward(self, input_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.get_extracted_features(input_dict)

        if self.config.get("output_model", None) is not None:
            output = self.output_model(output)

        return output
