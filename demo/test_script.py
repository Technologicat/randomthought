#!/usr/bin/python
#
# Notes for interactive testing in an IPython session.
#
# For the main scripts, see `main.py` (model training)
# and `anim.py` (create animations from completed training).

import sys

import matplotlib.pyplot as plt

from randomthought import CVAE
from randomthought import plotter

from . import config
from .mnist import load_mnist

(train_images, train_labels), (test_images, test_labels) = load_mnist()

plt.close(1)

# Optionally, take a snapshot ID from the command line.
# E.g. "0153" for epoch 153, or "final" for the final after-training state.
if len(sys.argv) > 1:
    snapshot = sys.argv[1]
else:
    snapshot = "final"

# Load a model snapshot:
model = CVAE.load(f"{config.vae_output_dir}model/{snapshot}.pt")  # or whatever

# plt.ion()  # interactive mode doesn't seem to work well with our heavily customized overlay plot

if model.latent_dim == 2:
    latent_image = plotter.plot_latent_image(21, model=model)
    plotter.overlay_datapoints(train_images, train_labels, latent_image)
else:
    # n = 4000  # in practice fine
    n = test_images.shape[0]  # using all of the data is VERY slow (~10 minutes), but gives the best view.
    plotter.plot_manifold(test_images[:n, :, :, :],
                          test_labels[:n],
                          model=model,
                          methods="all")

fig = plt.figure(1)
fig.savefig(f"{config.vae_output_dir}{config.overlay_fig_basename}_{snapshot}_from_test_script.{config.fig_format}")
fig.canvas.draw_idle()   # see source of `plt.savefig`; need this if 'transparent=True' to reset colors

plt.show()
