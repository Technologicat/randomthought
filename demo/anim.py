#!/usr/bin/python
"""Plot of the evolution of the code points corresponding to the dataset.

Also, make animations.

This script needs a trained VAE model (see `main.py`). After the training finishes,
run this script from the top-level `randomthought` directory as:

    python -m demo.anim

The model snapshots are loaded on the CPU.
"""

import glob
import os
import sys

import imageio

from unpythonic import ETAEstimator

import matplotlib.pyplot as plt

from randomthought import CVAE

from .config import (vae_output_dir, fig_format,
                     test_sample_fig_basename, test_sample_anim_filename,
                     latent_space_fig_basename, latent_space_anim_filename,
                     overlay_fig_basename, overlay_anim_filename)
from .mnist import load_mnist
from randomthought.plotter import plot_latent_image, overlay_datapoints

(train_images, train_labels), (test_images, test_labels) = load_mnist()

# Optionally take a directory name from the command line
# (so that we can create animations of completed models later
#  after the directory has been renamed for archival purposes).
if len(sys.argv) > 1:
    data_dir = sys.argv[1]
else:
    data_dir = vae_output_dir
if data_dir[-1] != os.path.sep:
    data_dir += os.path.sep

# --------------------------------------------------------------------------------
# Animation-making helper

# TODO: use a proper video encoder to save on output file size instead of making a gif animation

def make_animation(output_filename: str, input_glob: str) -> None:
    with imageio.get_writer(output_filename, mode="I") as writer:
        filenames = glob.glob(input_glob)
        if not filenames:
            raise FileNotFoundError(f"No input files for glob '{input_glob}'")
        filenames = sorted(filenames)
        for filename in filenames:
            image = imageio.v2.imread(filename)
            writer.append_data(image)
        image = imageio.v2.imread(filename)
        writer.append_data(image)

# --------------------------------------------------------------------------------
# Easy ones first (the training process already writes the individual animation frames):

make_animation(f"{data_dir}{test_sample_anim_filename}",
               f"{data_dir}{test_sample_fig_basename}*.{fig_format}")
make_animation(f"{data_dir}{latent_space_anim_filename}",
               f"{data_dir}{latent_space_fig_basename}*.{fig_format}")

# --------------------------------------------------------------------------------
# Plot the evolution of the codepoints corresponding to the training dataset

input_snapshots = sorted(glob.glob(f"{data_dir}model/*.pt"))
est = ETAEstimator(len(input_snapshots), keep_last=10)
for model_filename in input_snapshots:
    s = model_filename
    s = s[s.rfind("/") + 1:]
    s = s[:s.rfind(".pt")]
    epoch_str = s

    model = CVAE.load(model_filename, map_location="cpu")

    plt.close(1)

    try:
        epoch = int(epoch_str)
    except ValueError:
        epoch = None

    e = plot_latent_image(21, model=model, epoch=epoch)
    overlay_datapoints(train_images, train_labels, e)

    fig = plt.figure(1)
    fig.savefig(f"{data_dir}{overlay_fig_basename}_{epoch_str}.{fig_format}")
    fig.canvas.draw_idle()   # see source of `plt.savefig`; need this if 'transparent=True' to reset colors

    est.tick()
    print(f"Done {model_filename}, walltime {est.formatted_eta}")

# --------------------------------------------------------------------------------
# Finally, make an animation of the codepoint evolution:

make_animation(f"{data_dir}{overlay_anim_filename}",
               f"{data_dir}{overlay_fig_basename}*.{fig_format}")
