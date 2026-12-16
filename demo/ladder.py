#!/usr/bin/python
"""Train the ablation ladder: one improvement at a time, from the classical VAE to model variant 11.

Each rung changes one thing from the rung before, so each difference in test ELBO is one improvement's share:

    A:     variant 0, discrete Bernoulli,   constant learning rate 1e-4   (the baseline)
    B:     variant 0, continuous Bernoulli, constant learning rate 1e-4   (B − A: the observation model)
    C:     variant 0, continuous Bernoulli, cyclical learning rate        (C − B: the cyclical learning rate)
    full:  variant 11, continuous Bernoulli, cyclical learning rate       (full − C: the architecture work)

The cyclical schedule's bounds are the ones tuned for each variant (see `main.py`), so `full − C` measures the
architecture work together with the schedule tuned for it. Every rung trains at latent dimension 2 and 20.

Then the variant sweep divides `full − C` among the steps between: variants 1 to 10 at latent dimension 2, each
with the continuous Bernoulli and its own cyclical schedule, so that only the variant changes. These runs are named
`v1-2` to `v10-2`; rung C is variant 0, and the full rung variant 11.

From the top-level `randomthought` directory:

    python -m demo.ladder              # every run not yet completed, one after another
    python -m demo.ladder A-2 B-20     # just these
    python -m demo.ladder v1-2 v2-2    # or these, from the variant sweep

Each run goes in `demo/output/ladder/<rung>-<latent_dim>/`, with its console output in `train.log` there. A run
whose `model/final.pt` exists is complete, and is skipped. The figures are written to disk only (the Agg backend).

Some variants can be unlucky with their random initialization, in either of two ways that `main.py` describes:
the loss becomes NaN early in training, which stops the run, or the training gets stuck, with the test ELBO flat
and every reconstruction blank. Such a run is tried again with a fresh initialization, up to `max_attempts` times
in all, and each failed attempt's log is kept beside the run's directory as `<run>.attempt<k>.log`. Any other
failure stops the ladder.

A run counts as stuck when its test ELBO spans less than `stuck_range` nats over epochs `stuck_epochs`. On
2026-12-16, a stuck run of variant 5 spanned 0.04 nats over epochs 6–10, and the eighteen runs that trained,
across every rung and both latent dimensions, at least 13.
"""

import os
import pathlib
import re
import subprocess
import sys
import time

rungs = {"A": ["--variant", "0", "--observation-model", "discrete_bernoulli", "--learning-rate", "1e-4"],
         "B": ["--variant", "0", "--observation-model", "continuous_bernoulli", "--learning-rate", "1e-4"],
         "C": ["--variant", "0", "--observation-model", "continuous_bernoulli"],
         "full": ["--variant", "11", "--observation-model", "continuous_bernoulli"]}
latent_dims = (2, 20)
sweep_variants = range(1, 11)  # the variants between rung C's (0) and the full rung's (11)
sweep_latent_dim = 2
output_root = pathlib.Path("demo/output/ladder")
max_attempts = 3
stuck_epochs = (6, 10)  # first and last epoch of the window, counting from 1
stuck_range = 1.0  # nats
poll_interval = 15.0  # seconds between looks at a running run's log

def runs():
    """`{name: command-line arguments for demo.main}`: the ladder's rungs, then the variant sweep."""
    def run(name, args, latent_dim):
        return name, [*args, "--latent-dim", str(latent_dim), "--output-dir", str(output_root / name)]
    ladder = [run(f"{rung}-{latent_dim}", args, latent_dim)
              for rung, args in rungs.items() for latent_dim in latent_dims]
    sweep = [run(f"v{variant}-{sweep_latent_dim}",
                 ["--variant", str(variant), "--observation-model", "continuous_bernoulli"], sweep_latent_dim)
             for variant in sweep_variants]
    return dict(ladder + sweep)

def test_elbos(log_text):
    """The test ELBO of each epoch, from a `demo.main` console log."""
    return [float(x) for x in re.findall(r"test (-?[0-9.eE+-]+);", log_text)]

def is_stuck(elbos):
    """Whether a run's test ELBOs, so far, show it stuck: flat to within `stuck_range` over `stuck_epochs`."""
    first, last = stuck_epochs
    if len(elbos) < last:
        return False
    window = elbos[first - 1:last]
    return max(window) - min(window) < stuck_range

def train(args, log_path):
    """Run `demo.main` with `args`, its console output to `log_path`.

    Returns `"done"`, `"nan"` (the loss became NaN), `"stuck"` (stopped, by `is_stuck`), or `"failed"`.
    """
    with open(log_path, "w") as log:
        process = subprocess.Popen([sys.executable, "-m", "demo.main", *args], stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "MPLBACKEND": "Agg", "PYTHONFAULTHANDLER": "1"})
        checked = False
        while process.poll() is None:
            time.sleep(poll_interval)
            if not checked:
                elbos = test_elbos(log_path.read_text(errors="replace"))
                if len(elbos) >= stuck_epochs[1]:
                    checked = True
                    if is_stuck(elbos):
                        process.terminate()
                        process.wait()
                        return "stuck"
    if process.returncode == 0:
        return "done"
    if "loss became NaN" in log_path.read_text(errors="replace"):
        return "nan"
    return "failed"

def main(names):
    all_runs = runs()
    unknown = [name for name in names if name not in all_runs]
    if unknown:
        sys.exit(f"Unknown runs {unknown}; known: {list(all_runs)}")
    for name, args in all_runs.items():
        if names and name not in names:
            continue
        output_dir = output_root / name
        if (output_dir / "model" / "final.pt").is_file():
            print(f"{name}: complete, skipping")
            continue
        # `main.py` clears its output directory at the start, so the log goes beside it until the run is done.
        log_path = output_root / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        reasons = {"nan": "the loss became NaN", "stuck": "the training got stuck"}
        for attempt in range(1, max_attempts + 1):
            print(f"{name}: training, attempt {attempt}; log in {log_path}", flush=True)
            outcome = train(args, log_path)
            if outcome == "done":
                break
            if outcome == "failed":
                sys.exit(f"{name}: failed; see {log_path}")
            failed_log = output_root / f"{name}.attempt{attempt}.log"
            log_path.rename(failed_log)
            print(f"{name}: {reasons[outcome]}; log kept as {failed_log}", flush=True)
        else:
            sys.exit(f"{name}: unlucky in all {max_attempts} attempts; logs kept as {name}.attempt<k>.log")
        log_path.rename(output_dir / "train.log")
        print(f"{name}: done", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
