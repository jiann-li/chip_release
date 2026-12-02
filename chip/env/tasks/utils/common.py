import json
import pickle

import h5py
import numpy as np
import pandas as pd
import yaml

from chip.utils.motion_hdf5 import is_json_compatible_hdf5, read_hdf5_motion_file


def load_file(path: str):
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
    elif path.endswith(".json") or path.endswith(".txt"):
        with open(path, "r") as f:
            data = json.load(f)
    elif path.endswith(".yaml"):
        with open(path, "r") as f:
            data = yaml.load(f, Loader=yaml.SafeLoader)
    elif path.endswith(".npy") or path.endswith(".npz"):
        data = np.load(path, allow_pickle=True).item()
    elif path.endswith(".hdf5"):
        with h5py.File(path, "r") as f:
            if not is_json_compatible_hdf5(f):
                raise ValueError(f"HDF5 file {path} is not a JSON-compatible CHIP motion file")
            data = read_hdf5_motion_file(f)
    elif path.endswith(".csv"):
        data = pd.read_csv(path)
    else:
        raise NotImplementedError(f"File type {path} not supported")
    return data
