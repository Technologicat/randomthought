# randomthought

Research code: a test bench for CVAE ideas from the literature (`cvae.py`, `resnet.py`, `clr.py`, trained on
MNIST by `demo/main.py`), and a GPU-accelerated WLSQM differentiator for images (`differentiate.py` and its
helpers). The README's PDE accelerator is the motivation, not the contents.

**The port from TensorFlow to PyTorch is complete** (2026-12-16): the code runs on PyTorch, the ported CVAE
reproduces the reference run, the ablation ladder is trained, its runs recorded in `runs/`, and the README is
revised. `briefs/pytorch-port-brief.md` holds the plan and the decisions, and the stretch goals still open: a sweep
of the intermediate model variants, and a timing run on AMD.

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
- **The CVAE against its own trained weights**: the reference run's trained 20D model, recorded in
  `runs/2023-10-27-variant11-20d/`, loaded into the port (`tests/keras_weights.py`). Two tests:
  - **Golden outputs**, in CI: the model's deterministic outputs on 16 noise images, against
    `tests/data/golden_variant11_20d.npz`. Regenerate that with `scripts/make_golden_outputs.py` only after the
    ELBO test passes, since the golden values are the port's own.
  - **The test ELBO on MNIST**, local-only: against the 1525.10 the run recorded. It downloads MNIST into
    `data/`, so it is marked `dataset`, which CI deselects with `-m "not dataset"` and a local run includes.
- **The docs against GitHub's link rules**: `tests/test_docs.py`, with `spiritlevel`, checks that every
  tracked Markdown file's links and tables of contents resolve. So a push touching only Markdown can fail
  CI, and is worth watching.
- **Markers**: `dataset` as above; `gpu` for a test that needs a CUDA GPU, which skips without one.
- **Runs worth keeping are recorded in `runs/`**, tracked: the trained weights without the optimizer's state,
  the ELBO history, the configuration, and which code produced them. The reference run's weights were converted
  from Keras by `scripts/keras_weights_to_npz.py`, which needs h5py and so a Python other than 3.15 for now.

## Training runs

A full run is hours on a laptop GPU. Which machine, and when, is the maintainer's call: the GPUs' rules (clock
caps for fan noise, which machine is free) live in the hardware notes of the dotclaude repo, not here. Outputs go
in `demo/output/`, which is gitignored.
