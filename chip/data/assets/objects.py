import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

# Path to pre-converted OMOMO USD assets
OMOMO_ASSETS_PATH = os.path.join(os.path.dirname(__file__), "usd", "omomo")

# Static Object
STATIC_CUBOID_CFG = RigidObjectCfg(
    prim_path="/World/envs/env_.*/StaticCuboid",
    spawn=sim_utils.CuboidCfg(
        size=(0.1, 0.1, 0.1),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.2),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(),
)

CUBE_CFG = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Cube",
    spawn=sim_utils.CuboidCfg(
        size=(0.26, 0.38, 0.24),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.01,
            angular_damping=0.01,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        activate_contact_sensors=True,
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.15)),
)

# ============================
# OMOMO USD Object Configurations
# ============================


def _create_usd_rigid_object_cfg(
    asset_name: str,
    prim_path_suffix: str,
    mass: float = 1.0,
    linear_damping: float = 0.1,
    angular_damping: float = 0.1,
    init_pos: tuple = (0.0, 0.0, 0.0),
    init_ori: tuple = (1.0, 0.0, 0.0, 0.0),
) -> RigidObjectCfg:
    """Create a rigid-object configuration from a pre-converted OMOMO USD."""
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/{prim_path_suffix}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(OMOMO_ASSETS_PATH, f"{asset_name}.usd"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=linear_damping,
                angular_damping=angular_damping,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            activate_contact_sensors=True,
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=init_pos, rot=init_ori),
    )


# Floor Lamp
FLOORLAMP_CFG = _create_usd_rigid_object_cfg("floorlamp", "Floorlamp", mass=3.0)

# Clothes Stand
CLOTHESSTAND_CFG = _create_usd_rigid_object_cfg("clothesstand", "Clothesstand", mass=5.0)

# Large Box
LARGEBOX_CFG = _create_usd_rigid_object_cfg("largebox", "Largebox", mass=2.0)

# Small Box
SMALLBOX_CFG = _create_usd_rigid_object_cfg("smallbox", "Smallbox", mass=1.0)

# Plastic Box
PLASTICBOX_CFG = _create_usd_rigid_object_cfg(
    "plasticbox", "Plasticbox", mass=0.5, init_pos=(0.0, 0.0, 0.16), init_ori=(0.1003, 0.1003, 0.7, 0.7)
)

# Large Table
LARGETABLE_CFG = _create_usd_rigid_object_cfg(
    "largetable", "Largetable", mass=15.0, init_pos=(0.0, 0.0, 0.4), init_ori=(0.7067, 0.7075, 0.0015, 0.0015)
)

# Small Table
SMALLTABLE_CFG = _create_usd_rigid_object_cfg("smalltable", "Smalltable", mass=8.0)

# Monitor
MONITOR_CFG = _create_usd_rigid_object_cfg("monitor", "Monitor", mass=5.0)

# Mop
MOP_CFG = _create_usd_rigid_object_cfg("mop", "Mop", mass=1.5)

# Suitcase
SUITCASE_CFG = _create_usd_rigid_object_cfg("suitcase", "Suitcase", mass=3.0)

# Trash Can
TRASHCAN_CFG = _create_usd_rigid_object_cfg(
    "trashcan", "Trashcan", mass=1.0, init_pos=(0.0, 0.0, 0.19), init_ori=(0.2597, -0.3771, -0.6264, 0.6308)
)

# Tripod
TRIPOD_CFG = _create_usd_rigid_object_cfg("tripod", "Tripod", mass=2.0)

# Vacuum
VACUUM_CFG = _create_usd_rigid_object_cfg("vacuum", "Vacuum", mass=4.0)

# White Chair
WHITECHAIR_CFG = _create_usd_rigid_object_cfg("whitechair", "Whitechair", mass=5.0)

# Wood Chair
WOODCHAIR_CFG = _create_usd_rigid_object_cfg("woodchair", "Woodchair", mass=6.0, init_pos=(0.0, 0.0, 0.45))

# Dictionary mapping object names to their configurations
OMOMO_OBJECT_CFGS = {
    "floorlamp": FLOORLAMP_CFG,
    "clothesstand": CLOTHESSTAND_CFG,
    "largebox": LARGEBOX_CFG,
    "smallbox": SMALLBOX_CFG,
    "plasticbox": PLASTICBOX_CFG,
    "largetable": LARGETABLE_CFG,
    "smalltable": SMALLTABLE_CFG,
    "monitor": MONITOR_CFG,
    "mop": MOP_CFG,
    "suitcase": SUITCASE_CFG,
    "trashcan": TRASHCAN_CFG,
    "tripod": TRIPOD_CFG,
    "vacuum": VACUUM_CFG,
    "whitechair": WHITECHAIR_CFG,
    "woodchair": WOODCHAIR_CFG,
}

OMOMO_SELECTED_OBJECTS = {
    "largebox": LARGEBOX_CFG,
    "plasticbox": PLASTICBOX_CFG,
    "smalltable": SMALLTABLE_CFG,
    "monitor": MONITOR_CFG,
    "trashcan": TRASHCAN_CFG,
    "woodchair": WOODCHAIR_CFG,
    "largetable": LARGETABLE_CFG,
    "smallbox": SMALLBOX_CFG,
}
