# Brief: port randomthought from TensorFlow to PyTorch

**Goal:** a randomthought that runs on a current Python and a current PyTorch, has a test suite, and is
packaged like the rest of the fleet, with its results reproduced rather than inherited.

## Decided (Juha, 2026-12-14)

- **Port from TensorFlow/Keras to PyTorch.** That is essentially the whole job; there is no redesign.
- **randomthought is the next dormant project to revive.** extrafeathers waits for its maintainer, because
  its solvers' correctness has to be confirmed by hand.
- **The README is aspirational.** An AI-based ROM accelerator for 2D PDEs was the goal, and the project
  schedule ran out first. What exists is a test bench for CVAE ideas harvested from the literature, and a
  GPU-accelerated WLSQM differentiator for images.
- **The plain-CVAE baseline is to be retrained once.** No run of it survives. As Juha recalls it, its ELBO
  was negative, the switch to a continuous Bernoulli observation model made most of the difference, and the
  other improvements added at least a couple of hundred points.
- **The reference run is kept beside the code**, in `reference-run/`, ignored by git, on both dev machines.
- **The baseline is variant 0, "classical VAE", with a discrete Bernoulli observation model.** That model no
  longer exists in the code, so it is added back as an option: binarized input, binary cross-entropy.
- **The baseline is trained at both 2D and 20D**, to compare with the README's example runs and with the
  reference run respectively.
- **The improvements' shares are measured separately**, worth the extra runs: the baseline trains at a
  constant learning rate, and a further configuration separates the observation model's share from the
  rest. See *The ablation ladder*.
- **Python 3.11 and up**, the oldest Python with official support, per fleet policy. PyTorch 2.15 has the
  same floor, and ships wheels for 3.11–3.15.
- **No PyPI release.**
- **A convolution fast path for the interior**, checked against the solve path.
- **Mixed precision: whatever works**, preferring the fastest.
- **The stale docstrings get updated in the port**, starting with `resnet.py`'s claim that `main.py` never
  sets the `training` flag.

## What there is

About 10k lines, with roughly 900 TensorFlow/Keras call sites, and no tests.

| module | what it is | TF/Keras sites |
|---|---|---|
| `differentiate.py` | WLSQM on a regular pixel grid: jacobian and hessian of a bitmap, autodifferentiable | 404 |
| `xgesv.py` | batched linear solver for the above | 68 |
| `padding.py`, `smoothing.py` | edge padding; Friedrichs mollifier | 45, 28 |
| `cvae.py` | the CVAE: `make_codec` (variants 0–11), `CVAE`, ELBO loss, continuous Bernoulli | 156 |
| `resnet.py` | residual, identity, projection and convolution blocks; GN dropout | 81 |
| `clr.py` | cyclical learning-rate schedules | 18 |
| `perfstats.py`, `plotter.py`, `util.py` | timing, plots, latent-space visualization | 34, 11, 14 |
| `demo/` | `main.py` trains the CVAE, `test_script.py` plots, `difftest*.py` exercise WLSQM | |

The TensorFlow in use is ordinary: Keras layers (PReLU, convolutions, SpatialDropout, Dense), custom
`Layer`s, a `GradientTape` training loop, `tf.linalg.lu`/`lu_solve`/`solve` and `einsum`, under
`tf.function`. There is no graph-mode control flow (`while_loop`, `cond`, `map_fn`); seven `TensorArray`s.
TensorFlow Probability is used once, for a standard normal in `plotter.py`. MNIST comes from
`tf.keras.datasets`.

**The differentiator factorizes and solves; it does not convolve.** `prepare` assembles each stencil's local
least-squares matrix and LU-factorizes it once, all interior pixels sharing one stencil; `solve_lu` then
solves the batch for each image. In the interior that map is linear and the same at every pixel, so it
equals a weighted 2D [Savitzky–Golay filter](https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter)
(Savitzky & Golay, 1964), which the README should cite.

## The reference run

From before the code was split out of extrafeathers, in `reference-run/`:

- `final.keras`: the trained 20D model, `variant = 11`, 200 epochs, batch size 512, `mixed_float16`.
  Byte-identical to `0188.keras`, the best epoch. Keras 2.14; the weights are a plain `model.weights.h5`
  inside the zip, readable with h5py.
- `elbo.npz`: per-epoch train and test ELBO, learning rate and schedule state. **Best test ELBO 1525.1, at
  epoch 188.**
- `code-extrafeathers-5e869f3.tar`: the code that produced it, plus the one uncommitted `env.sh` change.

**The architecture is drawn in `doc/CSAI-2023-Jeronen.pdf`**: slide 29 has the bottleneck ResNet blocks
(identity, projection, convolution, and their transposes), slide 36 the improved encoder and decoder, with
instance normalization, channel dropout and the skip-VAE links from the code into each decoder level
(Dieng et al. 2019). Check the ported network against them.

The README tabulates the final ELBO by latent dimension: 1362 (2D), 1403, 1433, 1452, 1471, 1483 (7D),
1525 (20D). The reference run is the 20D row.

## How correctness is established

Neither half has tests today, and each has an oracle that needs no TensorFlow.

- **The differentiator against calculus.** `demo/difftest.py` differentiates `sin(x)·cos(y)`, built with
  sympy, and measures the error against the exact derivatives. Its core becomes the test suite: an error
  bound per derivative, in the interior and at the edges, in float32 and float64. The autodiff path that
  `difftest2.py` demonstrates is checked with `torch.autograd.gradcheck`.
- **The CVAE against its own trained weights.** Load `final.keras`'s weights into the PyTorch model and
  recompute the test ELBO on MNIST; it should come out at about 1525.1. This checks, layer by layer, that the
  port computes the same function, and the initializer differences below cannot affect it.
  - **In inference mode**, `model.eval()`: the reference run's `test_step` called the loss with
    `training=False`, so dropout was off.
  - **The ELBO is a single-sample Monte Carlo estimate**, so 1525.1 is one noisy draw and so is the port's
    figure. Set the tolerance from the spread of repeated evaluations of the port, not from a fixed number
    of decimals.
- **The learning-rate schedule against the recorded one.** `elbo.npz` holds the learning rate of every epoch,
  so the ported cyclical schedule can be compared value for value. PyTorch's own `CyclicLR` has no
  counterpart for `clr.py`'s smooth profile, so `clr.py` is ported rather than replaced.
- **Training against the recorded history.** Retrain the 20D model in PyTorch and compare the curve with
  `elbo.npz`, and the result with the README's table. This is what exercises the initializers, the optimizer
  and the learning-rate schedule.

## Order of work

1. **Packaging and tooling.** `pyproject.toml` with PDM, ruff and the house flake8, CI, coverage: the
   `project-setup` and `ci-setup` skills, copying from chandra. `setup.py` goes. CI installs CPU-only torch
   wheels, as Raven's does.
2. **The differentiator** (`differentiate.py`, `xgesv.py`, `padding.py`, `smoothing.py`), with its tests.
   `xgesv.py` may reduce to `torch.linalg.lu_factor`/`lu_solve`; keep it only if a measurement says so.
   Then the convolution fast path for interior pixels, tested against the solve path on the same images.
3. **The CVAE**, then the weight-transplant test. Before relying on that test, check that variant 11 in the
   current `cvae.py` and `resnet.py` builds the same network as the run's code in the tarball. From a skim
   the two differ mostly in API and docstrings.
4. **Retrain the 20D model** and compare with the reference.
5. **Train the ablation ladder**, below, and add its numbers to the README.
6. **Revise the README** to say what the project is, with the ROM accelerator as its motivation.

## The ablation ladder

Each rung changes one thing, so each difference is one improvement's share. Every rung trains at 2D and at
20D, up to a couple of GPU hours a run.

| rung | architecture | observation model | learning rate | isolates |
|---|---|---|---|---|
| A | variant 0 | discrete Bernoulli | constant 1e-4 | the baseline |
| B | variant 0 | continuous Bernoulli | constant 1e-4 | B − A: the observation model |
| C | variant 0 | continuous Bernoulli | cyclical | C − B: the cyclical learning rate |
| full | variant 11 | continuous Bernoulli | cyclical | full − C: the architecture work |

The constant rate is the `Adam(learning_rate=1e-4)` that `demo/main.py` keeps commented out. "Full" is the
retrain of step 4. Rung C is proposed and not yet confirmed: A and B alone measure the observation model's
share, and leave the cyclical learning rate counted with the architecture.

## Port-specific traps

- **Tensor layout.** Keras is NHWC, PyTorch NCHW. Weight shapes differ: a Keras conv kernel is
  `(H, W, in, out)` against PyTorch's `(out, in, H, W)`, a transposed conv's is `(H, W, out, in)` against
  `(in, out, H, W)`, and a Dense kernel is the transpose of a `Linear` weight. The transplant test is what
  catches a mistake here.
- **Initializers.** Keras defaults to Glorot uniform, PyTorch's layers to Kaiming uniform. 33 initializers
  are set explicitly; the rest take the default, and a silent change there shows up only as a worse
  training curve.
- **PReLU.** The models use Keras `PReLU` without `shared_axes`, so it learns one slope per element of its
  input. PyTorch's `nn.PReLU` has one slope in total or one per channel, so the port needs a PReLU of its own.
- **Padding.** Keras `"same"` with stride 2 pads asymmetrically; PyTorch's `padding="same"` refuses stride 2.
- **No batch normalization, deliberately.** `resnet.py` leaves it out, with a TODO linking two accounts of how
  it misfires; the port should not add it in passing. The same module's docstring says `main.py` never sets
  the `training` flag, which is stale: `train_step` and `test_step` both set it.
- **Instance normalization** is Keras `GroupNormalization` with `groups` equal to the channel count, which
  maps to `torch.nn.GroupNorm` with the same `groups`. The default epsilons differ, 1e-3 against 1e-5 as
  far as we recall; check, and set PyTorch's to match, or the transplant test drifts.
- **Mixed precision.** `mixed_float16` becomes `torch.autocast` with a gradient scaler, or bf16 on hardware
  that has it.
- **Replacements for the TensorFlow-only dependencies:** `tfp` → `torch.distributions`; `visualkeras`
  (`demo/visarch.py`) has no direct equivalent; MNIST from `torchvision` or a small loader of its own.

## Where the maintainer's attention is needed

- **Whether rung C is wanted**, which isolates the cyclical learning rate at two more runs.
- **Judging the retrained model**: its curve against the reference, and its samples.
- **The README revision.**
