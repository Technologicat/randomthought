# randomthought

Research code: a test bench for CVAE ideas from the literature (`cvae.py`, `resnet.py`, `clr.py`, trained on
MNIST by `demo/main.py`), and a GPU-accelerated WLSQM differentiator for images (`differentiate.py` and its
helpers). The README's PDE accelerator is the motivation, not the contents.

**The port from TensorFlow to PyTorch is in progress**: `briefs/pytorch-port-brief.md` holds the plan, the
decisions and the order of work. A module that still imports TensorFlow is not yet ported, and
`randomthought/__init__.py` re-exports only the ported ones. Steps 1 and 2 (packaging, the differentiator) are
done. In step 3, the model is ported (`layers`, `resnet`, `cvae`, `clr`) and reproduces the reference run's test
ELBO; `plotter`, `perfstats` and the training demo are next.

**Re-exported names must be unique, and none may be the name of a submodule**: the package star-imports its
modules, where a later name silently replaces an earlier one, and a function named like a submodule replaces the
submodule as the package's attribute. `tests/test_package.py` checks this. `differentiate_legacy` is deliberately
not re-exported.

## Setup

```bash
pdm config venv.in_project true
pdm use -f /usr/bin/python3.15
pdm install -G :all          # the library editable, the `viz` and `demo` extras, and the dev tools
```

**The lockfile describes the dev venv, so it targets that venv's Python, 3.15, alone** (`pdm lock -G :all
--python=">=3.15"`; add `--update-reuse` after a dependency edit). Spanning the whole supported range, 3.11–3.15,
it would have to pick versions that still support 3.11, and numpy 2.4 and its SciPy have no 3.15 wheels, so the
venv would build them from source. CI installs with pip and resolves fresh for each Python.

**PyPI's torch wheel for Linux bundles CUDA** (`+cu132` for torch 2.15), and runs on the 580 driver here. CI
takes torch from PyTorch's CPU index instead, so a runner does not download several GB of CUDA libraries it
cannot use; see the comment in `.github/workflows/ci.yml`.

## Checks

```bash
ruff check . --ignore SIM103          # what CI enforces
ruff check . --select SIM103          # CI's advisory pass
flake8 --config ~/.config/flake8 randomthought demo tests
pytest
```

## Tests and their oracles

- **The differentiator against calculus**: exact derivatives of test functions built with SymPy.
- **The CVAE against its own trained weights**: `reference-run/` holds the trained 20D model and its per-epoch
  ELBO history (contents and provenance in the brief, under *The reference run*). It is gitignored, kept beside
  the code on each dev machine, so tests that need it are marked `reference` and skip where it is absent, as in
  CI. A test that needs a CUDA GPU is marked `gpu` and skips without one.
- **The weight transplant reads `reference-run/final.weights.npz`**, converted from `final.keras` once per
  machine, because h5py has no Python 3.15 wheels yet. Run the converter with any Python that has h5py, such as a
  throwaway 3.14 venv: `python scripts/keras_weights_to_npz.py reference-run/final.keras
  reference-run/final.weights.npz`. The test skips while the file is absent; it downloads MNIST into `data/`.

## Training runs

A full run is hours on a laptop GPU. Which machine, and when, is the maintainer's call: the GPUs' rules (clock
caps for fan noise, which machine is free) live in the hardware notes of the dotclaude repo, not here. Outputs go
in `demo/output/`, which is gitignored.
