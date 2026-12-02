"""CLIP text embedding observation features.

This module provides observation features for pre-computed CLIP text
embeddings stored in motion data, as well as runtime CLIP text prompt
features that pre-compute prompt embeddings once and reuse them across
all environments.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as f
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations.base_feature import ObservationFeature, ObservationFeatureCfg

# ---------------------------------------------------------------------------
# Module-level embedding cache (CPU tensors, keyed by content-only fields)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EmbeddingCacheKey:
    """Cache key for precomputed prompt embeddings."""

    model_name: str
    pretrained: str
    texts: tuple[str, ...]
    normalize: bool


_EMBEDDING_CACHE: dict[_EmbeddingCacheKey, torch.Tensor] = {}


def _validate_texts(texts: list[str]) -> tuple[str, ...]:
    """Validate and normalize configured prompt texts."""
    normalized = tuple(t.strip() for t in texts if isinstance(t, str) and t.strip())
    if not normalized or len(normalized) != len(texts):
        raise ValueError("All CLIP prompt texts must be non-empty strings.")
    return normalized


def _encode_texts(
    texts: tuple[str, ...],
    *,
    model_name: str,
    pretrained: str,
    device: str,
    batch_size: int,
    normalize: bool,
) -> torch.Tensor:
    """Encode texts with open_clip; results are cached on CPU.

    The CLIP model is loaded transiently and released after encoding
    so it does not occupy persistent GPU memory.
    """
    cache_key = _EmbeddingCacheKey(
        model_name=model_name,
        pretrained=pretrained,
        texts=texts,
        normalize=normalize,
    )
    cached = _EMBEDDING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Lazy import
    try:
        import importlib

        open_clip = importlib.import_module("open_clip")
    except ImportError as e:
        raise ImportError(
            "Missing dependency for runtime CLIP text features. Install `open-clip-torch` to enable them."
        ) from e

    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    embeddings: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tokens = tokenizer(list(texts[start : start + batch_size])).to(device)
                emb = model.encode_text(tokens)
                if normalize:
                    emb = f.normalize(emb, dim=-1)
                embeddings.append(emb.detach().cpu().float())
    finally:
        # Release model from GPU
        del model, tokenizer
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    encoded = torch.cat(embeddings, dim=0).contiguous()
    _EMBEDDING_CACHE[cache_key] = encoded
    return encoded


@configclass
class MotionClipTextEmbeddingFeatureCfg(ObservationFeatureCfg):
    """Configuration for motion-based CLIP text embedding feature.

    Requires motion commands (env.command) with pre-computed CLIP
    text embeddings to be available.
    """

    name: str = "clip_text_embedding"
    """Name of the feature."""

    embedding_dim: int = 512
    """Dimension of the CLIP text embedding vector.

    Must match the dimension stored in the motion data.  Default 512
    corresponds to the ViT-B-32 / openai model.
    """

    def get_dim(self) -> int:
        return self.embedding_dim


@configclass
class RuntimeClipTextEmbeddingFeatureCfg(ObservationFeatureCfg):
    """Configuration for runtime CLIP text prompt features.

    The configured prompt texts are encoded once during feature
    initialization. Each environment selects one prompt embedding,
    which can optionally be resampled on reset.
    """

    name: str = "runtime_clip_text_embedding"
    """Name of the feature."""

    texts: list[str] = field(default_factory=list)
    """Ordered list of prompt texts to encode."""

    embedding_dim: int = 512
    """Expected CLIP embedding dimension for each prompt."""

    model_name: str = "ViT-B-32"
    """CLIP model name passed to `open_clip`."""

    pretrained: str = "openai"
    """Pretrained weights identifier passed to `open_clip`."""

    device: str = "auto"
    """CLIP execution device. Use `auto` to follow the env device."""

    batch_size: int = 256
    """Batch size used for one-time prompt encoding."""

    normalize: bool = True
    """Whether to $L_2$ normalize encoded prompt embeddings."""

    sampling_mode: str = "fixed"
    """Sampling strategy for selecting one text embedding per env.

    Supported values are `fixed`, `uniform`, and `weighted`.
    """

    text_weights: list[float] = field(default_factory=list)
    """Optional sampling weights used when `sampling_mode == "weighted"`."""

    default_text_index: int = 0
    """Default prompt index used by `fixed` sampling mode."""

    resample_on_reset: bool = True
    """Whether to resample prompt indices during `reset(env_ids)`."""

    def get_dim(self) -> int:
        return self.embedding_dim


# ---------------------------------------------------------------------------
# Task-level convenience config (embeds in task cfgs, builds feature cfgs)
# ---------------------------------------------------------------------------


@configclass
class RuntimeClipTextCfg:
    """Reusable config block for runtime CLIP text features in task configs.

    Embed one instance in a task config, then call :meth:`build_feature_cfg`
    in ``__post_init__`` to produce the observation-level feature config.

    Example::

        @configclass
        class MyTaskCfg(BaseTaskCfg):
            runtime_clip: RuntimeClipTextCfg = field(
                default_factory=RuntimeClipTextCfg
            )

            def __post_init__(self):
                feat = self.runtime_clip.build_feature_cfg(self.object_name)
                if feat is not None:
                    features.append(feat)
    """

    enabled: bool = False
    """Whether to add a runtime CLIP text prompt feature."""

    texts: list[str] = field(default_factory=list)
    """Prompt text templates.  May contain ``{object_name}``."""

    feature_name: str = "clip_text"
    """Observation name for the produced feature."""

    embedding_dim: int = 512
    """Expected CLIP embedding dimension."""

    model_name: str = "ViT-B-32"
    """CLIP model name passed to ``open_clip``."""

    pretrained: str = "openai"
    """Pretrained weights identifier passed to ``open_clip``."""

    device: str = "auto"
    """CLIP execution device.  ``auto`` follows the env device."""

    batch_size: int = 256
    """Batch size used for one-time prompt encoding."""

    normalize: bool = True
    """Whether to $L_2$ normalize encoded prompt embeddings."""

    sampling_mode: str = "fixed"
    """Sampling strategy: ``fixed``, ``uniform``, or ``weighted``."""

    text_weights: list[float] = field(default_factory=list)
    """Sampling weights for ``weighted`` mode."""

    default_text_index: int = 0
    """Default prompt index for ``fixed`` mode."""

    resample_on_reset: bool = True
    """Whether to resample prompt indices during ``reset(env_ids)``."""

    # -- helpers ----------------------------------------------------------

    def _resolve_texts(self, object_name: str) -> list[str]:
        """Resolve ``{object_name}`` templates in the configured texts."""
        raw = self.texts or ["pick up {object_name}"]
        return [t.format(object_name=object_name.replace("_", " ")) for t in raw]

    def build_feature_cfg(
        self,
        object_name: str,
        *,
        feature_name: str | None = None,
    ) -> RuntimeClipTextEmbeddingFeatureCfg | None:
        """Build the observation feature config, or *None* if disabled."""
        if not self.enabled:
            return None
        return RuntimeClipTextEmbeddingFeatureCfg(
            name=feature_name or self.feature_name,
            texts=self._resolve_texts(object_name),
            embedding_dim=self.embedding_dim,
            model_name=self.model_name,
            pretrained=self.pretrained,
            device=self.device,
            batch_size=self.batch_size,
            normalize=self.normalize,
            sampling_mode=self.sampling_mode,
            text_weights=list(self.text_weights),
            default_text_index=self.default_text_index,
            resample_on_reset=self.resample_on_reset,
        )

    def append_to_obs_manager(self, observation_manager, object_name: str) -> None:
        """Append the feature to *observation_manager* if enabled and absent."""
        if not self.enabled or observation_manager is None:
            return
        if any(getattr(f, "name", None) == self.feature_name for f in observation_manager.features):
            return
        feat = self.build_feature_cfg(object_name)
        if feat is not None:
            observation_manager.features.append(feat)

    def with_feature_name(self, name: str) -> "RuntimeClipTextCfg":
        """Return a copy with a different *feature_name*."""
        from dataclasses import replace

        return replace(self, feature_name=name)


class MotionClipTextEmbeddingFeature(ObservationFeature):
    """Motion-based CLIP text embedding feature.

    Returns the pre-computed CLIP text embedding for each environment's
    currently active motion.  Motions without a valid embedding are
    masked out via ``validity_mask`` so the base class zeros them.

    Requires: env.command (MotionCommand) with clip_text_embedding support.

    Feature dimension: ``embedding_dim`` (default 512).
    """

    def __init__(self, cfg: MotionClipTextEmbeddingFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionClipTextEmbeddingFeatureCfg = cfg

    def _compute_feature(self) -> torch.Tensor:
        """Compute CLIP text embedding feature.

        Returns:
            torch.Tensor: Embedding vectors of shape ``(num_envs, embedding_dim)``.
        """
        command = self.env.command

        # (num_envs, D)
        embeddings = command.clip_text_embedding

        # (num_envs,) bool – True when the motion has a valid embedding
        mask = command.clip_text_embedding_mask

        # Expose validity so the base class can zero-out invalid entries
        self.validity_mask = mask.unsqueeze(-1)  # (num_envs, 1)

        return embeddings


class RuntimeClipTextEmbeddingFeature(ObservationFeature):
    """Runtime CLIP text prompt feature.

    Pre-computes CLIP embeddings for a configured list of texts once during
    initialization, stores them on CPU, and returns one selected embedding
    per environment.  The CLIP model is released after encoding so it does
    not occupy persistent GPU memory.
    """

    def __init__(self, cfg: RuntimeClipTextEmbeddingFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: RuntimeClipTextEmbeddingFeatureCfg = cfg

        # --- validate & encode ---
        self._texts = _validate_texts(self.cfg.texts)
        device = self.cfg.device if self.cfg.device != "auto" else str(self.device)

        prompt_embeddings = _encode_texts(
            self._texts,
            model_name=self.cfg.model_name,
            pretrained=self.cfg.pretrained,
            device=device,
            batch_size=max(self.cfg.batch_size, 1),
            normalize=self.cfg.normalize,
        )

        if prompt_embeddings.shape[1] != self.cfg.embedding_dim:
            raise ValueError(
                f"Runtime CLIP embedding dim mismatch: "
                f"expected {self.cfg.embedding_dim}, got {prompt_embeddings.shape[1]}."
            )

        # Embedding bank lives on CPU; selected rows are moved in _compute_feature
        self._feature_bank = prompt_embeddings  # (num_texts, D), float32, CPU

        # --- sampling setup ---
        self._sampling_mode = self.cfg.sampling_mode.lower().strip()
        if self._sampling_mode not in {"fixed", "uniform", "weighted"}:
            raise ValueError(
                f"Unsupported sampling_mode '{self.cfg.sampling_mode}'. Expected one of 'fixed', 'uniform', 'weighted'."
            )

        if not 0 <= self.cfg.default_text_index < len(self._texts):
            raise ValueError(
                f"`default_text_index` {self.cfg.default_text_index} out of range for {len(self._texts)} texts."
            )

        self._sampling_weights: torch.Tensor | None = None
        if self._sampling_mode == "weighted":
            if not self.cfg.text_weights or len(self.cfg.text_weights) != len(self._texts):
                raise ValueError(
                    "`text_weights` must have the same length as `texts` when sampling_mode is 'weighted'."
                )
            w = torch.tensor(self.cfg.text_weights, dtype=torch.float32)
            if (w < 0).any() or not (w > 0).any():
                raise ValueError("`text_weights` must be non-negative with at least one positive value.")
            self._sampling_weights = w

        # Per-env selected text index (CPU)
        self._selected = torch.full((self.num_envs,), self.cfg.default_text_index, dtype=torch.long)
        self.reset(torch.arange(self.num_envs))

    # ---- reset / sampling ----

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0 or self._sampling_mode == "fixed":
            return
        if not self.cfg.resample_on_reset:
            return

        n = len(env_ids)
        ids = env_ids.cpu().long()

        if self._sampling_mode == "uniform":
            self._selected[ids] = torch.randint(len(self._texts), (n,))
        else:  # weighted
            self._selected[ids] = torch.multinomial(self._sampling_weights, n, replacement=True)

    # ---- compute ----

    def _compute_feature(self) -> torch.Tensor:
        self.validity_mask = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.bool)
        return self._feature_bank[self._selected].to(device=self.device)
