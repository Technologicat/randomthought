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

Some variants can be unlucky with their random initialization, and then the loss becomes NaN early in training,
which stops the run (see `main.py`). Such a run is tried again with a fresh initialization, up to `max_attempts`
times in all, and each failed attempt's log is kept as `<run>.attempt<k>.log` beside the run's directory. Any
other failure stops the ladder.
"""

import os
import pathlib
import subprocess
import sys

rungs = {"A": ["--variant", "0", "--observation-model", "discrete_bernoulli", "--learning-rate", "1e-4"],
         "B": ["--variant", "0", "--observation-model", "continuous_bernoulli", "--learning-rate", "1e-4"],
         "C": ["--variant", "0", "--observation-model", "continuous_bernoulli"],
         "full": ["--variant", "11", "--observation-model", "continuous_bernoulli"]}
latent_dims = (2, 20)
sweep_variants = range(1, 11)  # the variants between rung C's (0) and the full rung's (11)
sweep_latent_dim = 2
output_root = pathlib.Path("demo/output/ladder")
max_attempts = 3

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
        for attempt in range(1, max_attempts + 1):
            print(f"{name}: training, attempt {attempt}; log in {log_path}", flush=True)
            with open(log_path, "w") as log:
                status = subprocess.run([sys.executable, "-m", "demo.main", *args], stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONFAULTHANDLER": "1"}).returncode
            if status == 0:
                break
            if "loss became NaN" not in log_path.read_text(errors="replace"):
                sys.exit(f"{name}: failed with exit status {status}; see {log_path}")
            failed_log = output_root / f"{name}.attempt{attempt}.log"
            log_path.rename(failed_log)
            print(f"{name}: the loss became NaN; log kept as {failed_log}", flush=True)
        else:
            sys.exit(f"{name}: the loss became NaN in all {max_attempts} attempts")
        log_path.rename(output_dir / "train.log")
        print(f"{name}: done", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
