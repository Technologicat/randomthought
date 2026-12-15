"""Cyclical learning rates, against their definition and against the reference run's recorded schedule."""

import numpy as np
import pytest
import torch

from randomthought.clr import (CyclicalLearningRate, Triangular2CyclicalLearningRate,
                               ExponentialCyclicalLearningRate, ScheduledLR)

from conftest import REFERENCE_RUN

@pytest.mark.parametrize("profile", ["linear", "cosine", "smooth"])
def test_cycle_shape(profile):
    schedule = CyclicalLearningRate(lr0=1.0, lr1=3.0, half_cycle_length=10, cycle_profile=profile)
    lr = schedule(torch.arange(41)).numpy()
    assert np.allclose(lr[[0, 20, 40]], 1.0)
    assert np.allclose(lr[[10, 30]], 3.0)
    assert np.allclose(lr[5], 2.0)  # every profile is symmetric about the middle of the half-cycle
    assert np.all((1.0 <= lr) & (lr <= 3.0))

def test_decaying_cycles():
    t2 = Triangular2CyclicalLearningRate(lr0=1.0, lr1=3.0, half_cycle_length=10)
    exp = ExponentialCyclicalLearningRate(lr0=1.0, lr1=3.0, gamma=0.5, half_cycle_length=10)
    peaks = [10, 30, 50]
    assert np.allclose(t2(peaks).numpy(), [3.0, 2.0, 1.5])
    assert np.allclose(exp(peaks).numpy(), t2(peaks).numpy())  # triangular2 is the special case gamma = 1/2

def test_unknown_profile():
    with pytest.raises(ValueError):
        CyclicalLearningRate(lr0=1.0, lr1=3.0, half_cycle_length=10, cycle_profile="sawtooth")

def test_scheduled_lr_runs_step_n_at_schedule_n():
    schedule = CyclicalLearningRate(lr0=1.0, lr1=3.0, half_cycle_length=4)
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=123.0)
    scheduler = ScheduledLR(optimizer, schedule)
    seen = []
    for _ in range(10):
        seen.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert np.allclose(seen, schedule(torch.arange(10)).numpy())

@pytest.mark.reference
def test_schedule_reproduces_the_reference_run():
    """The reference run's schedule, from its saved optimizer configuration, against the learning rate it recorded
    at the end of each epoch: 118 optimizer steps an epoch, 60 000 images in batches of 512."""
    history = np.load(REFERENCE_RUN / "elbo.npz")
    steps_per_epoch = 118
    assert int(history["optimizer_iterations"]) == 200 * steps_per_epoch
    recorded = history["learning_rates"]
    def ported(gamma):
        schedule = ExponentialCyclicalLearningRate(lr0=2e-4, lr1=2e-2, gamma=gamma,
                                                   half_cycle_length=2 * steps_per_epoch,
                                                   cycle_profile="smooth")
        return schedule(steps_per_epoch * np.arange(1, 201)).numpy()
    # The run computed in float32, so agreement is to float32 round-off.
    assert np.allclose(ported(0.9), recorded, rtol=2e-6, atol=0)
    assert not np.allclose(ported(0.85), recorded, rtol=1e-3, atol=0), "a different schedule agrees, so this comparison checks nothing"
