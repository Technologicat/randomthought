#!/usr/bin/env python
"""Convert a Keras 3-format model file (`.keras`) to an `.npz` of its weights, for reading without HDF5.

Run with any Python that has `h5py` and `numpy`; the project's own venv does not need them. For the
reference run, from the repository root:

    python scripts/keras_weights_to_npz.py reference-run/final.keras reference-run/final.weights.npz

A `.keras` file is a zip holding `model.weights.h5`. Every dataset under the model's sublayers (`encoder/`,
`decoder/`) goes into the `.npz` unchanged, keyed by its HDF5 path; the optimizer's state and the metrics are
left out. The key `__source_sha256__` records the SHA-256 of the `.keras` file it came from.
"""

import argparse
import hashlib
import io
import pathlib
import zipfile

import h5py
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("keras_file", type=pathlib.Path, help="the `.keras` model file to read")
    parser.add_argument("npz_file", type=pathlib.Path, help="the `.npz` file to write")
    args = parser.parse_args()

    raw = args.keras_file.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        weights_h5 = archive.read("model.weights.h5")

    arrays = {}
    def collect(name, obj):
        if isinstance(obj, h5py.Dataset) and name.split("/")[0] in ("encoder", "decoder"):
            arrays[name] = obj[()]
    with h5py.File(io.BytesIO(weights_h5), "r") as f:
        f.visititems(collect)

    arrays["__source_sha256__"] = np.array(hashlib.sha256(raw).hexdigest())
    np.savez(args.npz_file, **arrays)
    n_values = sum(a.size for k, a in arrays.items() if not k.startswith("__"))
    print(f"{args.npz_file}: {len(arrays) - 1} arrays, {n_values} values, from {args.keras_file}")

if __name__ == "__main__":
    main()
