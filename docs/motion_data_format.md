# Motion Data Format

This document describes the JSON-compatible data structures used for recording and storing motion data.

## File Structure

The JSON file contains a root dictionary with a compulsory `robot` key and an optional object key (e.g., `cube`, `box`) representing the manipulated object.

```json
{
  "robot": {
    "fps": 120.0,
    "quat_order": "xyzw",
    "joint_order": ["left_hip_pitch_joint", ...],
    "body_order": ["pelvis", ...],
    "frames": [
      [...],
      [...]
    ]
  },
  "<object_name>": {  // (e.g., "cube")
    "fps": 120.0,
    "quat_order": "xyzw",
    "size": [0.1, 0.15, 0.1],
    "frames": [
      [...],
      [...]
    ]
  }
}
```

## Fields Description

### 1. `robot` (Compulsory)

Contains kinematic data for the robot.

*   **`fps`** (`float`): The frame rate of the recorded motion (e.g., 120.0).
*   **`quat_order`** (`string`): The component order for quaternions (e.g., `"xyzw"`).
*   **`joint_order`** (`list[str]`): A list of joint names defining the order of joint positions in the frame data.
*   **`body_order`** (`list[str]`): A list of body link names defining the order of link states in the frame data.
*   **`frames`** (`list[list[float]]`): A list of frames. Each frame is a flat list of floating-point values structured as follows:

    | Segment | Size | Description |
    | :--- | :--- | :--- |
    | **Root Position** | 3 | Global position of the robot root (x, y, z). |
    | **Root Orientation** | 4 | Global orientation of the robot root (quaternion). |
    | **Joint Positions** | $N_{joints}$ | Joint angles (radians) corresponding to `joint_order`. |
    | **Body Positions** | $N_{bodies} \times 3$ | Global positions for all links in `body_order` concatenated ($[x_1, y_1, z_1, x_2, \dots]$). |
    | **Body Orientations** | $N_{bodies} \times 4$ | Global orientations (quaternions) for all links in `body_order` concatenated. |

    **Total Frame Dimension:** $3 + 4 + N_{joints} + (N_{bodies} \times 7)$

    *Example (Unitree G1):*
    *   $N_{joints} = 29$
    *   $N_{bodies} = 39$
    *   Total = $3 + 4 + 29 + (39 \times 7) = 36 + 273 = 309$ values per frame.

### 2. `<object_name>` (Optional)

Contains state data for a manipulated object. The key name (e.g., `"cube"`) identifies the object.

*   **`fps`** (`float`): Frame rate.
*   **`quat_order`** (`string`): Quaternion component order.
*   **`size`** (`list[float]`): Dimensions of the object (e.g., `[length, width, height]`).
*   **`frames`** (`list[list[float]]`): A list of frames. Each frame is a flat list of 7 values:

    | Segment | Size | Description |
    | :--- | :--- | :--- |
    | **Position** | 3 | Global position of the object (x, y, z). |
    | **Orientation** | 4 | Global orientation of the object (quaternion). |

## HDF5 Representation

JSON is the canonical schema. The JSON-compatible HDF5 format preserves the same root entity names (`robot`,
`cube`, and so on) and is loaded through the same `JsonMotionData` implementation. Each entity is an HDF5 group:

- `frames`, `local_heightmaps`, and `clip_text_embedding` are float32 datasets.
- `joint_order` and `body_order` are UTF-8 string datasets.
- All remaining JSON fields, including `fps`, `quat_order`, text annotations, scene IDs, object sizes, and metadata,
  are stored in the entity's `__metadata_json__` dataset.

Point `motion_files` at a directory containing this HDF5 layout. Do not point it at a parent containing equivalent
JSON and HDF5 copies, because both files would be loaded as separate motion clips. Legacy HDF5 files using the
`observations/...` layout remain supported as robot-only motions.
