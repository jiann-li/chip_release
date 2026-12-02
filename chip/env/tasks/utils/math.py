from isaaclab.utils.math import *


@torch.jit.script
def tan_norm_from_quat(q: torch.Tensor) -> torch.Tensor:
    # represents a rotation using the tangent and normal vectors
    ref_tan = torch.zeros_like(q[..., 1:])
    ref_tan[..., 0] = 1
    tan = quat_apply(q, ref_tan)

    ref_norm = torch.zeros_like(q[..., 1:])
    ref_norm[..., -1] = 1
    norm = quat_apply(q, ref_norm)

    norm_tan = torch.cat([tan, norm], dim=len(tan.shape) - 1)
    return norm_tan


@torch.jit.script
def quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.norm(rotvec, dim=-1)
    axis = normalize(rotvec)
    return quat_from_angle_axis(angle, axis)


@torch.jit.script
def quat_integrate(q: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    """
    update quaternion, q_{t+1} = normalize(q_{t} + 0.5 * w * q_{t})
    """
    omega = torch.cat([torch.zeros(omega.shape[:-1] + (1,), dtype=omega.dtype, device=omega.device), omega], -1)
    delta_q = 0.5 * dt * quat_mul(omega, q)

    return normalize(q + delta_q).view(q.shape)


@torch.jit.script
def quat_slerp_batch(q1: torch.Tensor, q2: torch.Tensor, tau: float) -> torch.Tensor:
    cos_half_theta = torch.sum(q1 * q2, dim=-1)

    neg_mask = cos_half_theta < 0
    q2 = q2.clone()
    q2[neg_mask] = -q2[neg_mask]
    cos_half_theta = torch.abs(cos_half_theta)
    cos_half_theta = torch.unsqueeze(cos_half_theta, dim=-1)

    half_theta = torch.acos(cos_half_theta)
    sin_half_theta = torch.sqrt(1.0 - cos_half_theta * cos_half_theta)

    ratio_a = torch.sin((1 - tau) * half_theta) / sin_half_theta
    ratio_b = torch.sin(tau * half_theta) / sin_half_theta

    q = ratio_a * q1 + ratio_b * q2
    q = torch.where(torch.abs(sin_half_theta) < 0.001, 0.5 * q1 + 0.5 * q2, q)
    q = torch.where(torch.abs(cos_half_theta) >= 1, q1, q)

    return q


@torch.jit.script
def calc_heading_quat_inv(q: torch.Tensor) -> torch.Tensor:
    heading_q = yaw_quat(q)
    return quat_inv(heading_q)


@torch.jit.script
def rbf_kernel(x: torch.Tensor, k: torch.Tensor | float) -> torch.Tensor:
    """Radial Basis Function"""
    # cast to tensor if not already
    if not isinstance(k, torch.Tensor):
        k = torch.tensor(k, dtype=x.dtype, device=x.device)
    return torch.exp(-torch.square(x / k))
