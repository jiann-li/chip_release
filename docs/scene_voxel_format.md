# Scene Voxel Data Format

This document describes the format and coordinate system of the scene occupancy grids stored under
`chip/data/scene_occ/*.npy`.

## File Format
- **Format**: NumPy Binary (`.npy`)
- **Data Type**: `bool`
- **Values**:
  - `True`: Voxel is occupied (contains geometry/obstacle).
  - `False`: Voxel is empty (free space).

## Data Structure
The data is a 3D voxel grid with the following dimensions:
- **Shape**: `(300, 100, 400)` corresponding to `(X, Y, Z)` axes.

## Coordinate System & Spatial Coverage
The dataset uses a **Y-up** coordinate system.

| Axis | Index Dimension | Spatial Range (meters) | Total Length | Resolution (Voxel Count) |
|------|-----------------|------------------------|--------------|--------------------------|
| **X** | 0               | -3.0 to +3.0           | 6.0 m        | 300                      |
| **Y** | 1               | 0.0 to +2.0            | 2.0 m        | 100                      |
| **Z** | 2               | -4.0 to +4.0           | 8.0 m        | 400                      |

## Voxel Resolution
- **Voxel Size**: 0.02 meters (2 cm) per voxel side.
- The grid is uniform in all dimensions.

## Index to World Coordinate Mapping
To convert a voxel index `(i, j, k)` to a world coordinate `(x, y, z)` (representing the bottom-left-back corner of the voxel):

$$
x = -3.0 + (i \times 0.02)
$$
$$
y = 0.0 + (j \times 0.02)
$$
$$
z = -4.0 + (k \times 0.02)
$$

To get the center of the voxel, add half the voxel size ($0.01$) to each coordinate.

## Example Usage (Python)

```python
import numpy as np

# Load the voxel grid
voxels = np.load('data/Scene/scene_name.npy') # Shape: (300, 100, 400)

# Check if a point (x, y, z) is occupied
def is_occupied(point, voxels):
    x, y, z = point

    # Convert to indices
    i = int((x - (-3.0)) / 0.02)
    j = int((y - 0.0) / 0.02)
    k = int((z - (-4.0)) / 0.02)

    # Check bounds
    if (0 <= i < 300) and (0 <= j < 100) and (0 <= k < 400):
        return voxels[i, j, k]
    else:
        return False # Out of bounds
```

## Extracting Height Map
To convert the 3D voxel grid into a 2D height map (representing the floor/obstacle height at each X, Z position):

1. Iterate through each (X, Z) column.
2. Find the highest occupied voxel index along the Y axis.
3. Convert that index to a physical height.

```python
def compute_global_heightmap(voxels, voxel_size=0.02, y_min=0.0):
    """
    Compute 2D global height map from 3D voxels.
    voxels: (X, Y, Z) boolean array
    Returns: (X, Z) float array of heights
    """
    # Transpose to (X, Z, Y) for easier processing along the last axis
    voxels_xzy = voxels.transpose(0, 2, 1) # Shape: (300, 400, 100)

    # Check if any voxel is occupied in the column
    any_occupied = np.any(voxels_xzy, axis=2)

    # Find highest occupied index
    # np.argmax returns the first occurrence of True.
    # To find the last (highest Y), we flip the Y axis.
    flipped_indices = np.argmax(np.flip(voxels_xzy, axis=2), axis=2)
    highest_indices = voxels_xzy.shape[2] - 1 - flipped_indices

    # Initialize height map with floor level (0.0)
    height_map = np.full(any_occupied.shape, y_min, dtype=float)

    # Calculate physical height: y_min + (index + 1) * voxel_size
    # We add 1 to index to represent the top surface of the voxel
    height_map[any_occupied] = y_min + (highest_indices[any_occupied] + 1) * voxel_size

    return height_map
```
