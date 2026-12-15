"""Configuration for the examples.

`python -m demo.main` takes the CVAE's run settings below from the command line too; see `apply_command_line`.
"""

import argparse

# --------------------------------------------------------------------------------
# Common

fig_format = "png"

# --------------------------------------------------------------------------------
# CVAE

# Run settings. `demo.main` reads these at import.

variant = 11  # the network geometry; see `randomthought.cvae.make_codec`
latent_dim = 20
observation_model = "continuous_bernoulli"  # or "discrete_bernoulli" (the classical VAE's; the images are then binarized)
learning_rate = None  # `None` for the cyclical schedule tuned for the variant, or a number for a constant rate
n_epochs = 200

vae_output_dir = "demo/output/vae/"  # with the trailing slash

elbo_fig_filename = "elbo"

# E.g. "test_sample_0000.png" and so on; each of these must be a unique prefix,
# so that `anim.py` can shellglob over it.
test_sample_fig_basename = "test_sample"
latent_space_fig_basename = "latent_space"
overlay_fig_basename = "dataset"

test_sample_anim_filename = f"evolution_{test_sample_fig_basename}.gif"
latent_space_anim_filename = f"evolution_{latent_space_fig_basename}.gif"
overlay_anim_filename = f"evolution_{overlay_fig_basename}.gif"

# --------------------------------------------------------------------------------
# WLSQM

difftest_output_dir = "demo/output/difftest/"

surfaces_fig_basename = "surfaces"
errors_fig_basename = "errors"

# --------------------------------------------------------------------------------

def apply_command_line(argv) -> None:
    """Override the CVAE's run settings in this module from command-line arguments `argv`.

    Settings not given on the command line keep their values above.
    """
    parser = argparse.ArgumentParser(prog="python -m demo.main", description="Train the CVAE on MNIST.")
    parser.add_argument("--variant", type=int, default=variant)
    parser.add_argument("--latent-dim", type=int, default=latent_dim)
    parser.add_argument("--observation-model", choices=("continuous_bernoulli", "discrete_bernoulli"), default=observation_model)
    parser.add_argument("--learning-rate", type=float, default=learning_rate,
                        help="a constant learning rate; by default, the cyclical schedule tuned for the variant")
    parser.add_argument("--epochs", type=int, default=n_epochs)
    parser.add_argument("--output-dir", default=vae_output_dir)
    args = parser.parse_args(argv)
    globals().update(variant=args.variant,
                     latent_dim=args.latent_dim,
                     observation_model=args.observation_model,
                     learning_rate=args.learning_rate,
                     n_epochs=args.epochs,
                     vae_output_dir=args.output_dir.rstrip("/") + "/")
