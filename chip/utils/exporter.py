# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import os

import torch


def export_policy_as_jit(
    policy: object,
    obs_dict: dict[str, torch.Tensor],
    use_jit_trace: bool,
    path: str,
    filename="policy.pt",
    device="cpu",
):
    """Export policy into a Torch JIT file.

    Args:
        policy: The policy torch module.
        obs_dict: input observation.
        use_jit_trace: use torch.jit.trace instead of torch.jit.script
        path: The path to the saving directory.
        filename: The name of exported JIT file. Defaults to "policy.pt".
    """
    policy_exporter = _TorchPolicyExporter(policy, device)
    policy_exporter.export(obs_dict, path, filename, use_jit_trace)


def export_policy_as_onnx(
    policy: object, obs_dict: dict[str, torch.Tensor], path: str, filename="policy.onnx", verbose=False, device="cpu"
):
    """Export policy into a Torch ONNX file.

    Args:
        policy: The policy torch module.
        obs_dict: input observation.
        path: The path to the saving directory.
        filename: The name of exported ONNX file. Defaults to "policy.onnx".
        verbose: Whether to print the model summary. Defaults to False.
    """
    os.makedirs(path, exist_ok=True)
    # copy policy parameters
    policy = copy.deepcopy(policy).to(device)
    # TODO: tracking policy
    policy = _OnnxTorchPolicy(policy, device)
    obs_dict = {k: v[:1].to(device) for k, v in obs_dict.items()}
    with torch.no_grad():
        net_out = policy(obs_dict)
    torch.onnx.export(
        policy,
        (obs_dict, {}),
        os.path.join(path, filename),
        export_params=True,
        opset_version=14,
        verbose=verbose,
        input_names=list(obs_dict.keys()),
        output_names=list(net_out.keys()),
        # dynamic_axes={},
        dynamo=False,
    )


class _OnnxTorchPolicy(torch.nn.Module):
    def __init__(self, policy, device):
        super().__init__()
        self.device = device

        # copy policy parameters
        self.policy = copy.deepcopy(policy).to(device).eval()

    def forward(self, obs_dict, additional_args={}):
        net_out = self.policy(obs_dict, sample=False, temperature=1.0, **additional_args)
        if isinstance(net_out, tuple):
            return {"actions": net_out[0]}
        elif isinstance(net_out, torch.Tensor):
            return {"actions": net_out}
        return net_out


class _TorchPolicyExporter(torch.nn.Module):
    def __init__(self, policy, device):
        super().__init__()
        self.device = device

        # copy policy parameters
        self.policy = copy.deepcopy(policy).to(device)

    def forward(self, obs_dict):
        return self.policy(obs_dict)

    def export(self, obs_dict, path, filename, use_jit_trace=False):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)

        if not use_jit_trace:
            traced_script_module = torch.jit.script(self.policy)
        else:
            obs_dict = {k: v[:1].to(self.device) for k, v in obs_dict.items()}
            traced_script_module = torch.jit.trace(self, obs_dict, strict=False)
        traced_script_module.save(path)
