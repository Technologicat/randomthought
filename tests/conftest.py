"""Skip the tests whose resources are absent: the reference run (`reference`) and a CUDA GPU (`gpu`)."""

import pathlib

import pytest
import torch

REFERENCE_RUN = pathlib.Path(__file__).resolve().parent.parent / "reference-run"

def pytest_collection_modifyitems(config, items):
    skips = {"reference": (not (REFERENCE_RUN / "final.keras").is_file(),
                           f"the reference run is not in {REFERENCE_RUN}"),
             "gpu": (not torch.cuda.is_available(),
                     "no CUDA GPU")}
    for item in items:
        for marker, (absent, reason) in skips.items():
            if absent and marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))
