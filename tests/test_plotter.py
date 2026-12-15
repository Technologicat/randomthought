"""The plotters: they run on a model and data in PyTorch's layout, and the latent grid is what it says."""

import matplotlib
matplotlib.use("Agg")  # noqa: E402 -- before pyplot is imported anywhere
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from randomthought import CVAE
from randomthought.plotter import (find_adversarial_samples, plot_test_sample_image, normal_grid,
                                   plot_latent_image, overlay_datapoints, plot_manifold)

@pytest.fixture
def model_and_data():
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=0)
    x = np.random.default_rng(0).random((30, 1, 28, 28), dtype=np.float32)
    labels = np.arange(30) % 3
    yield model, x, labels
    plt.close("all")

@pytest.mark.parametrize("kind", ["quantile", "linear"])
def test_normal_grid(kind):
    xx = normal_grid(9, kind=kind, eps=3)
    assert len(xx) == 9
    assert np.allclose(xx[[0, -1]], [-3.0, 3.0])
    assert np.allclose(xx, -xx[::-1])  # symmetric about the origin
    assert xx[4] == pytest.approx(0.0, abs=1e-12)

def test_quantile_grid_is_linear_in_probability():
    xx = normal_grid(9, kind="quantile", eps=3)
    cdf = torch.distributions.Normal(0.0, 1.0).cdf(torch.as_tensor(xx)).numpy()
    assert np.allclose(np.diff(cdf), np.diff(cdf)[0])
    assert not np.allclose(np.diff(xx), np.diff(xx)[0]), "the grid is also linear in z, so this checks nothing"

def test_find_adversarial_samples(model_and_data):
    model, x, labels = model_and_data
    e, ks = find_adversarial_samples(x, model=model)
    assert sorted(ks) == list(range(30)) and e > 0
    e, ks_by_label = find_adversarial_samples(x, labels, model=model)
    assert set(ks_by_label) == {0, 1, 2}
    assert all(np.all(labels[ks] == label) for label, ks in ks_by_label.items())

def test_plotters_run(model_and_data):
    model, x, labels = model_and_data
    model.train()
    plot_test_sample_image(x[:12], model=model, figno=1)
    figdata = plot_latent_image(5, model=model, figno=2)
    overlay_datapoints(x, labels, figdata)
    assert model.training, "plotting changed the model's mode"

def test_plot_manifold_redraws_rather_than_accumulates():
    """Called once an epoch on the same figure, it must replace its Axes, not add to them."""
    pytest.importorskip("openTSNE")
    pytest.importorskip("umap")
    torch.manual_seed(0)
    model = CVAE(latent_dim=4, variant=0)
    x = np.random.default_rng(0).random((60, 1, 28, 28), dtype=np.float32)
    counts = []
    for epoch in range(3):
        plot_manifold(x, np.arange(60) % 3, model=model, k=10, methods="fast", figno=3, epoch=epoch)
        counts.append(len(plt.figure(3).axes))
    assert counts == [counts[0]] * 3, f"Axes in the figure after each call: {counts}"
    plt.close("all")

def test_pause_runs_on_a_noninteractive_backend():
    from randomthought.plotutils import pause
    plt.figure()
    pause(0.001)  # a no-op on Agg
    plt.close("all")

def test_plot_elbo_redraws_rather_than_accumulates():
    """Each call replaces the curves; the learning-rate curve lives on a twin Axes that needs clearing too."""
    from randomthought.plotter import plot_elbo
    for epoch in range(1, 4):
        epochs = np.arange(1, epoch + 1)
        plot_elbo(epochs, 1000.0 + epochs, 990.0 + epochs, epoch=epoch,
                  lr_epochs=np.linspace(0, epoch, 10 * epoch + 1), lrs=np.full(10 * epoch + 1, 1e-3), figno=7)
    fig = plt.figure(7)
    assert [len(ax.get_lines()) for ax in fig.axes] == [2, 1]
    plt.close("all")
