# Scene Manager

The `SceneManager` is responsible for the lifecycle and state management of all non-robot entities in the simulation environment. This includes static obstacles, movable objects (cubes, boxes), and terrain occupancy data.

## Core Responsibilities

1.  **Object Lifecycle:** Spawns and resets Rigid Objects defined in the configuration.
2.  **State Retrieval:** Provides an API to get object positions, rotations, and velocities.
3.  **Mesh Sampling:** Pre-samples points on object surfaces for BPS (Basis Point Set) and IG (Interaction Geometry) features.
4.  **Scene Occupancy:** Loads and manages voxel-based heightmaps for navigation tasks.
5.  **Sampling:** Provides utilities to sample valid start/goal positions on the floor or in narrow passages.

## Architecture

```mermaid
classDiagram
    class UnitreeG1Env {
        +SceneManager scene_manager
    }

    class SceneManager {
        +dict movable_objects
        +Tensor global_heightmaps
        +setup_scene()
        +reset(env_ids)
        +get_object_pose(name)
        +check_collision(pos)
        +sample_reachable_start_goal()
    }

    class RigidObject {
        <<IsaacLab Asset>>
    }

    UnitreeG1Env --> SceneManager
    SceneManager --> RigidObject
```

## Key Features

### 1. Object Management
The manager maintains a registry of objects defined in `SceneManagerCfg`.
*   **Movable Objects:** Dynamic rigid bodies (e.g., manipulation targets).
*   **Static Objects:** Kinematic or static bodies (e.g., walls, furniture).

### 2. Mesh Sampling & Caching
To support advanced observation features like `ObjectBPS` or `InteractionGeometry`, the manager samples points on the surface of object meshes.
*   **Caching:** Sampled points are cached in `chip/data/assets/.cached` to speed up startup.
*   **API:** `sample_object_mesh_points(name)` returns world-frame point clouds for the requested object.

### 3. Scene Occupancy (Heightmaps)
For navigation tasks, the manager loads pre-computed voxel grids (`.npy` files) representing the static scene geometry.
*   **Global Heightmaps:** Stores the full scene layout.
*   **Local Heightmaps:** `sample_local_heightmap()` extracts a crop around the robot for terrain perception.
*   **Collision Checking:** `check_collision()` uses the voxel grid for fast CPU-based collision queries.

### 4. BPS (Basis Point Set)
The manager generates and maintains a set of fixed basis points (usually in a sphere around the robot). It computes distances from these basis points to the nearest object surface, providing a fixed-size representation of arbitrary geometry.

## Configuration

The `SceneManagerCfg` controls the scene content.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `movable_objects` | `dict[str, RigidObjectCfg]` | `{}` | Dictionary of dynamic objects to spawn. |
| `static_objects` | `dict[str, RigidObjectCfg]` | `{}` | Dictionary of static objects. |
| `occupancy` | `SceneOccupancyCfg` | `None` | Configuration for loading scene voxel data. |
| `enable_bps` | `bool` | `True` | Whether to generate BPS points. |
| `bps_num_points` | `int` | `1024` | Number of BPS points to generate. |
| `mesh_sample_points_per_object` | `int` | `64` | Number of surface points to sample per object. |

### Example Usage

```python
# In UnitreeG1EnvCfg
scene_manager = SceneManagerCfg(
    movable_objects={
        "cube": CUBE_CFG,
    },
    occupancy=SceneOccupancyCfg(
        scene_data_files=["chip/data/scene_occ/"],
    ),
    mesh_sample_points_per_object=256,
    bps_num_points=512,
)
```
