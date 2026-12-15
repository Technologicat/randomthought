# CVAE variant 11, latent dimension 20, trained 2023-10-27

The 20D row of the README's table of final ELBO by latent dimension. Trained in Keras 2.14 on MNIST, before
the code was split out of [extrafeathers](https://github.com/Technologicat/extrafeathers).

**Best test ELBO 1525.10, at epoch 188 of 200.** The saved model is that epoch's.

## The run

- **Code:** extrafeathers commit [`5e869f3`](https://github.com/Technologicat/extrafeathers/commit/5e869f3),
  `demo/vae/`, run as `python -m demo.vae.main`, plus the uncommitted change in `code-env.sh-uncommitted.diff`,
  to `env.sh` only: install notes and CUDA library paths.
- **Model:** `variant = 11`, `latent_dim = 20`, continuous Bernoulli observation model.
- **Training:** 200 epochs over the 60 000 training images, batch size 512 (118 optimizer steps an epoch),
  `mixed_float16`. Adam, with an `ExponentialCyclicalLearningRate` from 2e-4 to 2e-2, gamma 0.9, half-cycle
  236 steps (two epochs), smooth profile. The full optimizer configuration is in `config.json`.

## Files

- `final.weights.npz`: the trained weights, keyed by their HDF5 paths in the Keras file, float32. Converted
  from the run's `final.keras` by `scripts/keras_weights_to_npz.py`; the key `__source_sha256__` records that
  file's SHA-256, `4a5da0b6…6294`. The optimizer's state is left out. `tests/keras_weights.py` loads them into
  the PyTorch port.
- `config.json`, `metadata.json`: as saved inside `final.keras`.
- `elbo.npz`: per epoch, the train and test ELBO, the learning rate at the epoch's end, and the
  generalization-loss and training-progress statistics.
- `elbo.png`: the run's own plot of that history.
