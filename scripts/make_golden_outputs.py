#!/usr/bin/env python
"""Write the golden outputs of the reference run's model, for `tests/test_cvae.py`.

Loads the trained weights of `runs/2023-10-27-variant11-20d/` into the PyTorch port, and saves its deterministic
outputs on 16 fixed synthetic images (uniform noise): the encoder's `mean` and `logvar`, and the decoder's
output at `z = mean`. Computed in float64 on the CPU, in inference mode.

These are the port's own outputs, so they are only as right as the port was when they were made. Regenerate them
only after `test_transplanted_weights_reproduce_the_reference_elbo` passes, which checks the same model against
the test ELBO the run recorded. From the repository root:

    python scripts/make_golden_outputs.py
"""

import pathlib
import sys

import numpy as np
import torch

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "tests"))
from keras_weights import load_keras_weights  # noqa: E402 -- the loader lives with the tests

from randomthought import CVAE  # noqa: E402

def main():
    weights = np.load(root / "runs" / "2023-10-27-variant11-20d" / "final.weights.npz")
    x = np.random.default_rng(20261215).random((16, 1, 28, 28), dtype=np.float32)

    model = CVAE(latent_dim=20, variant=11)
    load_keras_weights(model, weights)
    model = model.double().eval()
    with torch.no_grad():
        mean, logvar = model.encoder(torch.as_tensor(x, dtype=torch.float64))
        P = model.decoder(mean)

    path = root / "tests" / "data" / "golden_variant11_20d.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, x=x, mean=mean.numpy(), logvar=logvar.numpy(), P=P.numpy())
    print(f"{path}: {path.stat().st_size} bytes")

if __name__ == "__main__":
    main()
