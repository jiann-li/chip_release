"""Read and write CHIP's JSON-compatible HDF5 motion format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

FORMAT_ATTR = "chip_motion_format"
FORMAT_NAME = "json-compatible"
FORMAT_VERSION_ATTR = "chip_motion_format_version"
FORMAT_VERSION = 1
METADATA_DATASET = "__metadata_json__"

ARRAY_FIELDS = ("frames", "local_heightmaps", "clip_text_embedding")
STRING_LIST_FIELDS = ("joint_order", "body_order")
JSON_VALUE_FIELDS = ("clip_text_embedding_meta", "heightmap_metadata")


def _decode_scalar(value: Any) -> Any:
    """Convert HDF5/NumPy scalar values into ordinary Python values."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return _decode_scalar(value.item())
    return value


def _read_dataset(dataset: h5py.Dataset) -> Any:
    value = dataset[()]
    if isinstance(value, np.ndarray) and value.dtype.kind in {"O", "S", "U"}:
        return [_decode_scalar(item) for item in value.tolist()]
    return _decode_scalar(value)


def _decode_json_value(key: str, value: Any) -> Any:
    if key in JSON_VALUE_FIELDS and isinstance(value, str):
        return json.loads(value)
    return value


def is_json_compatible_hdf5(file: h5py.File) -> bool:
    """Return whether a file uses the JSON-compatible entity-group layout."""
    format_name = _decode_scalar(file.attrs.get(FORMAT_ATTR))
    if format_name == FORMAT_NAME:
        return True
    robot = file.get("robot")
    return isinstance(robot, h5py.Group) and "frames" in robot


def read_hdf5_entity(group: h5py.Group) -> dict[str, Any]:
    """Read one HDF5 entity group into the payload accepted by ``JsonMotionData``."""
    payload: dict[str, Any] = {}

    if METADATA_DATASET in group:
        raw_metadata = _read_dataset(group[METADATA_DATASET])
        if not isinstance(raw_metadata, str):
            raise TypeError(f"{group.name}/{METADATA_DATASET} must contain a JSON string.")
        payload.update(json.loads(raw_metadata))

    for key, value in group.attrs.items():
        payload[key] = _decode_json_value(key, _decode_scalar(value))

    for key, item in group.items():
        if key == METADATA_DATASET:
            continue
        if not isinstance(item, h5py.Dataset):
            raise TypeError(f"Unsupported nested HDF5 group: {item.name}")
        payload[key] = _decode_json_value(key, _read_dataset(item))

    if "frames" not in payload:
        raise ValueError(f"HDF5 motion entity {group.name} does not contain `frames`.")
    return payload


def read_hdf5_motion_file(file: h5py.File) -> dict[str, dict[str, Any]]:
    """Read every JSON-compatible entity from an open HDF5 motion file."""
    version = int(file.attrs.get(FORMAT_VERSION_ATTR, FORMAT_VERSION))
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported CHIP HDF5 motion format version: {version}")

    entities = {
        name: read_hdf5_entity(item) for name, item in file.items() if isinstance(item, h5py.Group) and "frames" in item
    }
    if "robot" not in entities:
        raise ValueError("HDF5 motion file must contain a `robot` entity group.")
    return entities


def _dataset_options(array: np.ndarray, compression: str | None, compression_level: int) -> dict[str, Any]:
    if compression is None or array.ndim == 0 or array.size == 0:
        return {}
    options: dict[str, Any] = {"compression": compression, "shuffle": True}
    if compression == "gzip":
        options["compression_opts"] = compression_level
    return options


def write_hdf5_motion_file(
    payload: dict[str, dict[str, Any]],
    output_path: str | Path,
    *,
    compression: str | None = "gzip",
    compression_level: int = 4,
    overwrite: bool = False,
) -> Path:
    """Write a JSON motion payload without changing its loader-visible semantics."""
    if "robot" not in payload:
        raise ValueError("Motion payload must contain a `robot` entity.")
    if compression not in {None, "gzip", "lzf"}:
        raise ValueError(f"Unsupported HDF5 compression: {compression}")
    if not 0 <= compression_level <= 9:
        raise ValueError("gzip compression level must be between 0 and 9.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(output_path, mode) as file:
        file.attrs[FORMAT_ATTR] = FORMAT_NAME
        file.attrs[FORMAT_VERSION_ATTR] = FORMAT_VERSION

        for entity_name, entity_payload in payload.items():
            if not isinstance(entity_payload, dict):
                raise TypeError(f"Motion entity `{entity_name}` must be a mapping.")
            if "frames" not in entity_payload:
                raise ValueError(f"Motion entity `{entity_name}` does not contain `frames`.")

            group = file.create_group(entity_name)
            metadata = {
                key: value
                for key, value in entity_payload.items()
                if key not in ARRAY_FIELDS and key not in STRING_LIST_FIELDS
            }
            group.create_dataset(
                METADATA_DATASET,
                data=json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
                dtype=string_dtype,
            )

            for key in STRING_LIST_FIELDS:
                if key not in entity_payload or entity_payload[key] is None:
                    continue
                values = [str(value) for value in entity_payload[key]]
                group.create_dataset(key, data=np.asarray(values, dtype=object), dtype=string_dtype)

            for key in ARRAY_FIELDS:
                if key not in entity_payload or entity_payload[key] is None:
                    continue
                array = np.asarray(entity_payload[key], dtype=np.float32)
                group.create_dataset(
                    key,
                    data=array,
                    **_dataset_options(array, compression, compression_level),
                )

    return output_path
