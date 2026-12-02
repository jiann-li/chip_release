from rl_games.algos_torch import model_builder

from .high_level import (
    vq_high_level,
    vq_high_level_network_builder,
    vq_prior_upper_level,
    vq_prior_upper_level_network_builder,
)
from .tracking import (
    tracking,
    tracking_moe,
    tracking_moe_network_builder,
    tracking_network_builder,
    tracking_vae,
    tracking_vae_network_builder,
    tracking_vq_prior_network_builder,
    tracking_z,
    tracking_z_network_builder,
)


def build_model():
    model_builder.register_model("tracking_z", lambda network, **kwargs: tracking_z.TrackingZ(network))
    model_builder.register_network("tracking_z", lambda **kwargs: tracking_z_network_builder.TrackingZBuilder())

    model_builder.register_model("tracking_vae", lambda network, **kwargs: tracking_vae.TrackingVAE(network))
    model_builder.register_network("tracking_vae", lambda **kwargs: tracking_vae_network_builder.TrackingVAEBuilder())

    model_builder.register_model("vq_high_level", lambda network, **kwargs: vq_high_level.VqHighLevel(network))
    model_builder.register_network("vq_high_level", lambda **kwargs: vq_high_level_network_builder.VqHighLevelBuilder())

    model_builder.register_model("tracking_moe", lambda network, **kwargs: tracking_moe.TrackingMoE(network))
    model_builder.register_network(
        "tracking_moe", lambda **kwargs: tracking_moe_network_builder.TrackingMoENetworkBuilder()
    )

    model_builder.register_model("tracking", lambda network, **kwargs: tracking.TrackingPolicyModel(network))
    model_builder.register_network("tracking", lambda **kwargs: tracking_network_builder.TrackingNetworkBuilder())
    model_builder.register_network(
        "tracking_vq_prior", lambda **kwargs: tracking_vq_prior_network_builder.TrackingVQPriorNetworkBuilder()
    )

    model_builder.register_model(
        "vq_prior_upper_level", lambda network, **kwargs: vq_prior_upper_level.VQPriorUpperLevel(network)
    )
    model_builder.register_network(
        "vq_prior_upper_level", lambda **kwargs: vq_prior_upper_level_network_builder.VQPriorUpperLevelBuilder()
    )
