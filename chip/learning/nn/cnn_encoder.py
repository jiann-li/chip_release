"""CNN encoders for image-shaped policy observations."""

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from .model_utils import get_activation_func


class CNNEncoder(nn.Module):
    """Encode a fixed-resolution depth image into one Transformer token.

    The encoder keeps spatial information through the strided convolutional feature map
    and a position-sensitive flattened linear projection. It intentionally does not cast
    its input so CUDA autocast can select BF16/FP16 for eligible convolutions and matmuls.

    Args:
        config: Transformer input-model configuration. Stored for ``obs_key`` and operation lookup.
        num_out: Output token dimension.
        input_shape: Per-environment depth shape in the layout selected by ``input_layout``.
        channels: Output channels for each convolutional block.
        kernel_sizes: Kernel size for each convolutional block.
        strides: Stride for each convolutional block.
        activation: Activation name supported by ``get_activation_func``.
        normalization: Convolutional normalization, either ``"group"`` or ``"none"``.
        norm_groups: Maximum number of groups used by GroupNorm.
        input_layout: Input image layout, either ``"NHWC"`` or ``"NCHW"``.
        output_layer_norm: Whether to normalize the projected token.
    """

    def __init__(
        self,
        config: Any,
        num_out: int = 512,
        input_shape: Sequence[int] = (48, 64, 1),
        channels: Sequence[int] = (16, 32, 64, 64),
        kernel_sizes: Sequence[int] = (5, 3, 3, 3),
        strides: Sequence[int] = (2, 2, 2, 2),
        activation: str = "gelu",
        normalization: str = "none",
        norm_groups: int = 8,
        input_layout: str = "NHWC",
        output_layer_norm: bool = False,
    ):
        super().__init__()
        self.config = config
        self.num_out = num_out
        self.num_tokens = 1
        self.input_layout = input_layout.upper()
        normalization = normalization.lower()

        if num_out <= 0:
            raise ValueError(f"num_out must be positive, got {num_out}.")
        if len(input_shape) != 3:
            raise ValueError(f"input_shape must contain three dimensions, got {tuple(input_shape)}.")
        if self.input_layout == "NHWC":
            height, width, input_channels = input_shape
        elif self.input_layout == "NCHW":
            input_channels, height, width = input_shape
        else:
            raise ValueError(f"input_layout must be 'NHWC' or 'NCHW', got {input_layout!r}.")

        self.input_shape = tuple(int(dim) for dim in input_shape)
        channels = tuple(int(channel) for channel in channels)
        kernel_sizes = tuple(int(kernel_size) for kernel_size in kernel_sizes)
        strides = tuple(int(stride) for stride in strides)

        if min(self.input_shape) <= 0:
            raise ValueError(f"input_shape dimensions must be positive, got {self.input_shape}.")
        if not channels:
            raise ValueError("channels must contain at least one convolutional stage.")
        if not (len(channels) == len(kernel_sizes) == len(strides)):
            raise ValueError(
                "channels, kernel_sizes, and strides must have equal lengths, got "
                f"{len(channels)}, {len(kernel_sizes)}, and {len(strides)}."
            )
        if min(channels) <= 0 or min(kernel_sizes) <= 0 or min(strides) <= 0:
            raise ValueError("channels, kernel_sizes, and strides must contain only positive values.")
        if norm_groups <= 0:
            raise ValueError(f"norm_groups must be positive, got {norm_groups}.")
        if normalization not in {"group", "none"}:
            raise ValueError(f"normalization must be 'group' or 'none', got {normalization!r}.")

        layers: list[nn.Module] = []
        in_channels = int(input_channels)
        feature_height = int(height)
        feature_width = int(width)
        use_bias = normalization == "none"

        for out_channels, kernel_size, stride in zip(channels, kernel_sizes, strides):
            padding = kernel_size // 2
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    bias=use_bias,
                )
            )
            if normalization == "group":
                groups = min(norm_groups, out_channels)
                while out_channels % groups != 0:
                    groups -= 1
                layers.append(nn.GroupNorm(groups, out_channels))
            layers.append(get_activation_func(activation))

            feature_height = self._conv_output_size(feature_height, kernel_size, stride, padding)
            feature_width = self._conv_output_size(feature_width, kernel_size, stride, padding)
            in_channels = out_channels

        if feature_height <= 0 or feature_width <= 0:
            raise ValueError(
                f"Convolutional stages collapse input shape {self.input_shape} to ({feature_height}, {feature_width})."
            )

        self.feature_shape = (channels[-1], feature_height, feature_width)
        self.cnn = nn.Sequential(*layers)
        self.projection = nn.Linear(math.prod(self.feature_shape), num_out)
        self.output_norm = nn.LayerNorm(num_out) if output_layer_norm else nn.Identity()

    @staticmethod
    def _conv_output_size(size: int, kernel_size: int, stride: int, padding: int) -> int:
        """Return one spatial dimension after a unit-dilation convolution."""
        return (size + 2 * padding - kernel_size) // stride + 1

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """Return one depth token with shape ``(batch, 1, num_out)``."""
        if depth.ndim != 4:
            raise ValueError(f"CNNEncoder expects a 4D image batch, got shape {tuple(depth.shape)}.")
        if tuple(depth.shape[1:]) != self.input_shape:
            raise ValueError(f"CNNEncoder expected per-sample shape {self.input_shape}, got {tuple(depth.shape[1:])}.")

        if self.input_layout == "NHWC":
            depth = depth.permute(0, 3, 1, 2)

        features = self.cnn(depth)
        token = self.projection(features.flatten(start_dim=1))
        return self.output_norm(token).unsqueeze(1)
