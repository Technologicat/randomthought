"""Skip the tests that need a CUDA GPU (`gpu`) where there is none.

The tests marked `dataset` download a dataset; CI deselects them with `-m "not dataset"`, and a local run runs them.
"""

import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The record of the reference run, tracked in the repository: its trained weights and its ELBO history.
REFERENCE_RECORD = ROOT / "runs" / "2023-10-27-variant11-20d"

# Where the tests that need a dataset download it to; gitignored.
DATA = ROOT / "data"

def pytest_collection_modifyitems(config, items):
    skips = {"gpu": (not torch.cuda.is_available(),
                     "no CUDA GPU")}
    for item in items:
        for marker, (absent, reason) in skips.items():
            if absent and marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))
