import hydra
import torch
import torch.nn as nn
from vector_quantize_pytorch import ResidualVQ, FSQ

from chip.learning.distributions import CategoricalDistribution, DiagGaussianDistribution
from chip.learning.nn.quantizers import QuantizeEMAReset


class Encoder(nn.Module):
    def __init__(self, backbone, num_out):
        super().__init__()
        self.backbone = hydra.utils.instantiate(backbone)
        feature_dim = self.backbone.num_out
        self.mu = nn.Linear(feature_dim, num_out)
        self.logvar = nn.Linear(feature_dim, num_out)

    def forward(self, obs_dict):
        x = self.backbone(obs_dict)
        return self.mu(x), self.logvar(x)


class Decoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = hydra.utils.instantiate(backbone)

    def forward(self, obs_dict, z):
        obs_dict_with_z = obs_dict.copy()
        obs_dict_with_z["z"] = z
        return self.backbone(obs_dict_with_z)


class Prior(nn.Module):
    def __init__(self, backbone, z_len, z_type, num_embeddings):
        super().__init__()
        self.backbone = hydra.utils.instantiate(backbone)
        self.z_type = z_type
        feature_dim = self.backbone.num_out

        if self.z_type == "gaussian":
            self.mu = nn.Linear(feature_dim, z_len)
            self.logvar = nn.Linear(feature_dim, z_len)
        elif self.z_type == "vq":
            self.logits = nn.Linear(feature_dim, num_embeddings)

    def forward(self, obs_dict, **kwargs):
        x = self.backbone(obs_dict)
        if self.z_type == "gaussian":
            return torch.distributions.Normal(self.mu(x), torch.exp(0.5 * self.logvar(x)))
        elif self.z_type == "vq":
            temperature = kwargs.get("temperature", 1.0)
            with torch.amp.autocast("cuda", enabled=False):
                logits = self.logits(x.float())
            return CategoricalDistribution(logits=logits / temperature)


class CFGModelWrapper:
    """Classifier-Free Guidance wrapper for prior model.

    Supports two modes:
    1. Global CFG: Apply same mask_configs to all samples (original behavior)
    2. Phase-conditional CFG: Apply different configs based on subtask_idx

    Args:
        prior: The prior model to wrap
        mask_configs: List of mask configurations for global CFG
        coefs: Coefficients for each mask config
        phase_cfg_map: Dict mapping phase indices to (mask_configs, coefs) tuples
                       e.g., {2: {"mask_configs": [...], "coefs": [...]}}
        subtask_idx_key: Key in obs_dict for subtask index (default: "subtask_idx")
    """

    def __init__(self, prior, mask_configs=None, coefs=None, phase_cfg_map=None, subtask_idx_key="subtask_idx"):
        self.prior = prior
        self.mask_configs = mask_configs if mask_configs is not None else [{}]
        self.coefs = coefs if coefs is not None else [1.0] * len(self.mask_configs)
        self.phase_cfg_map = phase_cfg_map if phase_cfg_map is not None else {}
        self.subtask_idx_key = subtask_idx_key
        assert len(self.mask_configs) == len(self.coefs)
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def _get_batch_info(self, obs_dict):
        """Get batch size and device from obs_dict."""
        if self.device is not None:
            device = self.device
            batch_size = next(iter(obs_dict.values())).shape[0] if obs_dict else 1
        else:
            ref_tensor = None
            for v in obs_dict.values():
                if isinstance(v, torch.Tensor):
                    ref_tensor = v
                    break

            if ref_tensor is not None:
                batch_size = ref_tensor.shape[0]
                device = ref_tensor.device
            else:
                raise ValueError("obs_dict does not contain any tensors")
        return batch_size, device

    def _apply_cfg(self, obs_dict, mask_configs, coefs, batch_size, device, env_mask=None, **kwargs):
        """Apply CFG with given mask configs and coefficients.

        Args:
            obs_dict: Input observations
            mask_configs: List of mask configurations
            coefs: Coefficients for each config
            batch_size: Batch size
            device: Device
            env_mask: Optional boolean mask for which envs to apply CFG to
            **kwargs: Additional arguments for prior

        Returns:
            Combined logits tensor
        """
        combined_logits = None

        for mask_update, coef in zip(mask_configs, coefs):
            obs_dict_copy = obs_dict.copy()
            for k, v in mask_update.items():
                if isinstance(v, (int, float, bool)):
                    obs_dict_copy[k] = torch.full((batch_size, 1), bool(v), device=device)
                else:
                    obs_dict_copy[k] = v

            dist = self.prior(obs_dict_copy, **kwargs)
            # Support both torch distribution and custom Distribution class
            if hasattr(dist, "distribution"):
                logits = dist.distribution.logits
            else:
                logits = dist.logits

            if combined_logits is None:
                combined_logits = logits * coef
            else:
                combined_logits = combined_logits + logits * coef

        return combined_logits

    def __call__(self, obs_dict, **kwargs):
        batch_size, device = self._get_batch_info(obs_dict)

        # Check if we have phase-conditional CFG
        if self.phase_cfg_map and self.subtask_idx_key in obs_dict:
            subtask_idx = obs_dict[self.subtask_idx_key]
            if subtask_idx.dim() > 1:
                subtask_idx = subtask_idx.squeeze(-1)
            subtask_idx = subtask_idx.long()

            # Get base logits (no CFG) for all samples
            base_dist: CategoricalDistribution = self.prior(obs_dict, **kwargs)
            combined_logits = base_dist.distribution.logits.clone()

            # Apply phase-specific CFG for each phase in the map
            for phase_idx, phase_cfg in self.phase_cfg_map.items():
                phase_mask = subtask_idx == int(phase_idx)
                if not phase_mask.any():
                    continue

                # Get mask configs and coefs for this phase
                phase_mask_configs = phase_cfg.get("mask_configs", [{}])
                phase_coefs = phase_cfg.get("coefs", [1.0] * len(phase_mask_configs))

                # Apply CFG for this phase
                cfg_logits = self._apply_cfg(obs_dict, phase_mask_configs, phase_coefs, batch_size, device, **kwargs)

                # Replace logits for envs in this phase
                combined_logits[phase_mask] = cfg_logits[phase_mask]

            return CategoricalDistribution(logits=combined_logits)

        # Fall back to global CFG (original behavior)
        combined_logits = self._apply_cfg(obs_dict, self.mask_configs, self.coefs, batch_size, device, **kwargs)
        return CategoricalDistribution(logits=combined_logits)


class HierarchicalNet(nn.Module):
    def __init__(
        self,
        z_len,
        z_type,
        num_embeddings,
        encoder,
        decoder,
        prior,
        freezed_params,
        action_dim,
        prior_wrapper=None,
        quantizer=None,
        **kwargs,
    ):
        super().__init__()
        self.z_type = z_type
        assert self.z_type in ["gaussian", "vq"], "z_type should be 'gaussian' or 'vq'"

        self.freezed_params = freezed_params

        self.encoder = hydra.utils.instantiate(encoder)
        decoder.backbone.num_out = action_dim
        self.decoder = hydra.utils.instantiate(decoder)
        if prior:
            self.prior = hydra.utils.instantiate(prior)
        else:
            self.prior = None

        self.wrapped_prior: CFGModelWrapper = None

        if self.prior is not None and prior_wrapper is not None:
            self.wrapped_prior = hydra.utils.instantiate(prior_wrapper, prior=self.prior)

        if self.z_type == "vq":
            if quantizer is not None:
                self.quantizer = hydra.utils.instantiate(quantizer)
            else:
                self.quantizer = QuantizeEMAReset(num_embeddings, z_len)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self.wrapped_prior is not None:
            self.wrapped_prior.to(*args, **kwargs)
            # device, _, _ = torch._C._nn._parse_to(*args, **kwargs)
            # if device is not None:
            #     self.wrapped_prior.to(device)
        return self

    def _dequantize(self, indices):
        """Dequantize indices to continuous vectors, supporting both QuantizeEMAReset and ResidualVQ."""
        if hasattr(self.quantizer, 'dequantize'):
            return self.quantizer.dequantize(indices)
        elif hasattr(self.quantizer, 'codebooks'):
            # ResidualVQ: use direct codebook indexing (ONNX-safe, avoids einx/vmap)
            codebooks = self.quantizer.codebooks  # (num_quantizers, codebook_size, dim)
            if indices.dim() == 1:
                indices = indices.unsqueeze(-1)  # (batch,) -> (batch, 1)
            # Sum codes from all quantizers
            result = codebooks[0][indices[:, 0]]
            for q in range(1, codebooks.shape[0]):
                result = result + codebooks[q][indices[:, q]]
            return result
        else:
            raise NotImplementedError(f"Quantizer {type(self.quantizer)} does not support dequantization")

    def encode(self, obs_dict, sample=False, **kwargs):
        """Encode observations to latent z and distribution.

        Used by VQPriorUpperLevelBuilder.Network.get_z() for reset handling.
        """
        if sample and self.z_type == "vq":
            if self.prior is not None:
                if self.wrapped_prior is not None:
                    dist = self.wrapped_prior(obs_dict, **kwargs)
                else:
                    dist = self.prior(obs_dict, **kwargs)
            else:
                dist = self.encoder(obs_dict, **kwargs)
        else:
            dist = self.encoder(obs_dict, **kwargs)

        encoding_indices = dist.selected_action
        z = self._dequantize(encoding_indices)
        return z, dist

    def decode(self, obs_dict, z):
        """Decode latent z to actions.

        Used by VQPriorUpperLevelBuilder.Network.decode_only() for strided execution.
        """
        return self.decoder(obs_dict, z)

    def forward(self, obs_dict, sample=False, **kwargs):
        if self.training:
            if any("encoder" in fp for fp in self.freezed_params):
                self.encoder.eval()
            if any("decoder" in fp for fp in self.freezed_params):
                self.decoder.eval()
            if self.prior is not None and any("prior" in fp for fp in self.freezed_params):
                self.prior.eval()
            if hasattr(self, "quantizer") and any("quantizer" in fp for fp in self.freezed_params):
                self.quantizer.eval()

        dist = self.encoder(obs_dict, **kwargs)

        if self.z_type == "gaussian":
            if self.training or sample:
                with torch.no_grad():
                    if self.prior is not None:
                        prior_dist = self.prior(obs_dict, **kwargs)
                    else:
                        prior_dist = DiagGaussianDistribution(torch.zeros_like(dist.mode), torch.zeros_like(dist.mode))
                loss_dict = {"kl_loss": dist.kl_divergence(prior_dist).mean()}
                if sample:
                    dist = prior_dist
            else:
                loss_dict = {}
            encoder_z = dist.selected_action

        elif self.z_type == "vq":
            # compute the KL divergence with prior
            if self.training or sample:
                with torch.no_grad():
                    if self.prior is not None:
                        if self.wrapped_prior is not None:
                            prior_dist = self.wrapped_prior(obs_dict, **kwargs)
                        else:
                            prior_dist = self.prior(obs_dict, **kwargs)
                    else:
                        prior_dist = CategoricalDistribution(logits=torch.zeros_like(dist.mode))
            if self.training:
                with torch.amp.autocast("cuda", enabled=False):
                    prior_logits = prior_dist.distribution.logits.float()
                    pred_logits = dist.distribution.logits.float()
                    proxy_dist = torch.distributions.Categorical(logits=prior_logits)
                    if prior_dist.mode().dim() == 1:
                        pred_dist = torch.distributions.Categorical(logits=pred_logits)
                        kld = torch.distributions.kl_divergence(pred_dist, proxy_dist)
                    else:
                        pred_dist = torch.distributions.Categorical(logits=pred_logits.unsqueeze(1))
                        kld = torch.distributions.kl_divergence(pred_dist, proxy_dist).min(dim=1).values
                loss_dict = {"kl_loss": kld.mean()}
            else:
                loss_dict = {}
            if sample:
                dist = prior_dist
            encoding_indices = dist.selected_action
            encoder_z = self._dequantize(encoding_indices)

        actions = self.decoder(obs_dict, encoder_z)

        return actions, dist, loss_dict


class VAENet(nn.Module):
    def __init__(
        self,
        z_len,
        z_type,
        num_embeddings,
        encoder,
        decoder,
        prior,
        freezed_params,
        action_dim,
        quantizer=None,
        **kwargs,
    ):
        super().__init__()
        self.z_type = z_type
        assert self.z_type in ["gaussian", "vq", "fsq"], "z_type should be 'gaussian', 'vq' or 'fsq'"

        self.freezed_params = freezed_params

        self.encoder = hydra.utils.instantiate(encoder)
        decoder.backbone.num_out = action_dim
        self.decoder = hydra.utils.instantiate(decoder)
        if prior:
            self.prior = hydra.utils.instantiate(prior)
        else:
            self.prior = None

        if self.z_type == "vq":
            if quantizer is not None:
                self.quantizer = hydra.utils.instantiate(quantizer)
            else:
                self.quantizer = QuantizeEMAReset(num_embeddings, z_len)
        elif self.z_type == "fsq":
            if quantizer is None:
                raise ValueError("VAENet with z_type='fsq' requires a quantizer config using vector_quantize_pytorch.FSQ")
            self.quantizer = hydra.utils.instantiate(quantizer)

    def forward(self, obs_dict, sample=False, **kwargs):
        if self.training:
            if any("encoder" in fp for fp in self.freezed_params):
                self.encoder.eval()
            if any("decoder" in fp for fp in self.freezed_params):
                self.decoder.eval()
            if self.prior is not None and any("prior" in fp for fp in self.freezed_params):
                self.prior.eval()
            if hasattr(self, "quantizer") and any("quantizer" in fp for fp in self.freezed_params):
                self.quantizer.eval()

        mu, logvar = self.encoder(obs_dict)

        if self.z_type == "gaussian":
            dist = torch.distributions.Normal(mu, torch.exp(0.5 * logvar))
            encoder_z = dist.rsample()
            if self.prior is not None:
                prior_dist = self.prior(obs_dict)
            else:
                prior_dist = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(logvar))
            loss_dict = {"kl_loss": torch.distributions.kl_divergence(dist, prior_dist).mean()}
            if sample:
                encoder_z = prior_dist.sample()

        elif self.z_type == "vq":
            with torch.amp.autocast("cuda", enabled=False):
                if hasattr(self, "quantizer") and any("quantizer" in fp for fp in self.freezed_params):
                    with torch.no_grad():
                        encoder_z, encoding_indices, commit_loss, perplexity = self.quantizer(mu.unsqueeze(-1).float())
                else:
                    encoder_z, encoding_indices, commit_loss, perplexity = self.quantizer(mu.unsqueeze(-1).float())
            encoder_z = encoder_z.squeeze(-1)
            loss_dict = {"commit_loss": commit_loss, "perplexity": perplexity.detach()}
            if self.prior is not None:
                prior_dist: CategoricalDistribution = self.prior(obs_dict, temperature=kwargs.get("temperature", 1.0))
                prior_logits = prior_dist.distribution.logits
                if prior_logits.dim() > 2:
                    ce_loss = torch.nn.functional.cross_entropy(
                        prior_logits.permute(0, 2, 1), encoding_indices.unsqueeze(1).repeat(1, prior_logits.size(1))
                    )
                else:
                    ce_loss = torch.nn.functional.cross_entropy(prior_logits, encoding_indices)
                loss_dict["ce_loss"] = ce_loss
                loss_dict["prior_entropy"] = prior_dist.entropy().mean().detach()
                if sample:
                    pred_code_indices = prior_dist.sample()
                    encoder_z = self.quantizer.dequantize(pred_code_indices)

        elif self.z_type == "fsq":
            if self.prior is not None:
                raise NotImplementedError("VAENet with z_type='fsq' does not support learned priors yet")

            with torch.amp.autocast("cuda", enabled=False):
                if hasattr(self, "quantizer") and any("quantizer" in fp for fp in self.freezed_params):
                    with torch.no_grad():
                        encoder_z, encoding_indices = self.quantizer(mu.unsqueeze(1).float())
                else:
                    encoder_z, encoding_indices = self.quantizer(mu.unsqueeze(1).float())

            encoder_z = encoder_z.squeeze(1)

            perplexity = torch.tensor(0.0, device=mu.device)
            if self.z_type != 'fsq' and encoding_indices is not None and hasattr(self.quantizer, "codebook_size"):
                flat_indices = encoding_indices.reshape(-1)
                avg_probs = torch.bincount(flat_indices, minlength=self.quantizer.codebook_size).float()
                avg_probs = avg_probs / flat_indices.numel()
                perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

            loss_dict = {
                "commit_loss": torch.tensor(0.0, device=mu.device),
                "perplexity": perplexity.detach(),
            }

        actions = self.decoder(obs_dict, encoder_z)

        return actions, loss_dict


class VQVAE(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
        action_dim,
        quantizer,
        prior=None,
        freezed_params=None,
        **kwargs,
    ):
        super().__init__()

        if ResidualVQ is None:
            raise ImportError("Please install vector-quantize-pytorch: pip install vector-quantize-pytorch")

        self.freezed_params = freezed_params if freezed_params is not None else []

        # Components
        self.encoder = hydra.utils.instantiate(encoder)

        # Configure decoder output dim
        if hasattr(decoder, "backbone"):
            decoder.backbone.num_out = action_dim
        elif hasattr(decoder, "action_dim"):  # For FiLMDecoder
            decoder.action_dim = action_dim

        self.decoder = hydra.utils.instantiate(decoder)

        # Residual VQ Codebook
        self.quantizer = hydra.utils.instantiate(quantizer)

        if prior is not None:
            self.prior = hydra.utils.instantiate(prior)
        else:
            self.prior = None

    def forward(self, obs_dict, sample=False, **kwargs):
        # Handle freezing
        if self.training:
            if any("encoder" in fp for fp in self.freezed_params):
                self.encoder.eval()
            if any("decoder" in fp for fp in self.freezed_params):
                self.decoder.eval()
            if any("quantizer" in fp for fp in self.freezed_params):
                self.quantizer.eval()
            if self.prior is not None and any("prior" in fp for fp in self.freezed_params):
                self.prior.eval()

        # 1. Encode
        # Encoder returns mu, logvar generally, but for VQ we usually just use mu as z_continuous
        z_continuous, _ = self.encoder(obs_dict)

        # 2. Quantize
        # vector-quantize-pytorch handles gradient internally (straight-through)
        # returns: quantized, indices, commit_loss

        z_quantized, indices, commit_loss = self.quantizer(z_continuous)

        # Calculate perplexity
        perplexity = torch.tensor(0.0, device=z_continuous.device)
        if hasattr(self.quantizer, "codebook_size"):
            flat_indices = indices.flatten()
            avg_probs = (
                torch.bincount(flat_indices, minlength=self.quantizer.codebook_size).float() / flat_indices.numel()
            )
            perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        loss_dict = {
            "commit_loss": torch.mean(commit_loss),
            "perplexity": perplexity,
        }

        # 3. Prior (only run when training for CE loss, or when sampling at inference)
        if self.prior is not None and (self.training or sample):
            temperature = kwargs.get("temperature", 1.0)
            prior_dist: CategoricalDistribution = self.prior(obs_dict, temperature=temperature)

            if self.training:
                prior_logits = prior_dist.distribution.logits
                # Flatten indices for CE: ResidualVQ with num_quantizers=1 returns (batch, 1)
                target_indices = indices.squeeze(-1) if indices.dim() > 1 else indices
                if prior_logits.dim() > 2:
                    ce_loss = torch.nn.functional.cross_entropy(
                        prior_logits.permute(0, 2, 1), target_indices.unsqueeze(1).repeat(1, prior_logits.size(1))
                    )
                else:
                    ce_loss = torch.nn.functional.cross_entropy(prior_logits, target_indices)
                loss_dict["ce_loss"] = ce_loss
                loss_dict["prior_entropy"] = prior_dist.entropy().mean().detach()

            if sample:
                pred_code_indices = prior_dist.sample()
                # get_codes_from_indices returns (num_quantizers, batch, dim); sum over quantizers to get (batch, dim)
                z_quantized = self.quantizer.get_codes_from_indices(pred_code_indices.unsqueeze(-1)).sum(dim=0)

        # 4. Decode
        # Normalized calling convention for Decoder (MLP wrapper) and FiLMDecoder
        actions = self.decoder(obs_dict, z=z_quantized)

        # Return actions and loss dict
        return actions, loss_dict
