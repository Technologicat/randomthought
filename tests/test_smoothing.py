"""Smoothing by convolution with the Friedrichs mollifier.

The oracle: a symmetric kernel that sums to 1 reproduces a linear function exactly, since the kernel's first
moment vanishes by symmetry. So in the interior ("VALID"), smoothing a plane must return the same plane.
"""

import numpy as np
import pytest
import torch

from randomthought.smoothing import friedrichs_mollifier, smooth_1d, smooth_2d

def plane(ny, nx):
    y, x = torch.meshgrid(torch.arange(ny, dtype=torch.float64), torch.arange(nx, dtype=torch.float64), indexing="ij")
    return 0.3 * x - 0.8 * y + 2.0

def test_mollifier():
    x = np.linspace(-1.5, 1.5, 301)
    m = friedrichs_mollifier(x)
    assert m.max() == pytest.approx(np.exp(-1))
    assert np.all(m[np.abs(x) >= 1] == 0.0)
    assert np.allclose(m, m[::-1])  # symmetric

@pytest.mark.parametrize("N", [1, 3])
def test_smooth_2d_valid_reproduces_a_plane(N):
    f = plane(16, 20)
    out = smooth_2d(N, f, padding="VALID")
    assert out.shape == (16 - 2 * N, 20 - 2 * N)
    assert torch.allclose(out, f[N:-N, N:-N], rtol=0, atol=1e-12)

def test_smooth_2d_attenuates_a_peak():
    # Negative control for the test above: the smoother must actually change data that is not linear.
    f = plane(16, 16)
    f[8, 8] += 10.0
    out = smooth_2d(3, f, padding="VALID")
    peak_excess = out[8 - 3, 8 - 3] - plane(16, 16)[8, 8]  # VALID output index = input index - N
    assert peak_excess < 5.0, "a smoother that returns its input would pass the plane test too"

def test_smooth_2d_same_keeps_the_shape():
    f = plane(16, 20) + 0.01 * torch.randn(16, 20, dtype=torch.float64)
    assert smooth_2d(3, f, padding="SAME").shape == f.shape

def test_smooth_2d_preserve_range():
    f = plane(16, 16) + torch.randn(16, 16, dtype=torch.float64)
    out = smooth_2d(2, f, padding="SAME", preserve_range=True)
    assert out.min() == pytest.approx(float(f.min()))
    assert out.max() == pytest.approx(float(f.max()))

def test_smooth_2d_rejects_unknown_padding():
    with pytest.raises(ValueError):
        smooth_2d(2, plane(8, 8), padding="FULL")

def test_smooth_2d_is_differentiable():
    f = (plane(9, 9) + torch.randn(9, 9, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda f: smooth_2d(2, f, padding="SAME"), (f,))

@pytest.mark.parametrize("N", [1, 3])
def test_smooth_1d_valid_reproduces_a_line(N):
    f = 0.3 * torch.arange(20, dtype=torch.float64) - 1.0
    out = smooth_1d(N, f, padding="VALID")
    assert out.shape == (20 - 2 * N,)
    assert torch.allclose(out, f[N:-N], rtol=0, atol=1e-12)

def test_smooth_1d_rejects_unknown_padding():
    with pytest.raises(ValueError):
        smooth_1d(2, torch.zeros(8, dtype=torch.float64), padding="FULL")

@pytest.mark.parametrize("smooth", [smooth_1d, smooth_2d])
def test_smooth_of_a_constant_is_that_constant(smooth):
    shape = (12,) if smooth is smooth_1d else (12, 12)
    f = torch.full(shape, 2.5, dtype=torch.float64)
    for padding in ("VALID", "SAME"):
        assert torch.equal(smooth(2, f, padding=padding), torch.full_like(smooth(2, f, padding=padding), 2.5))
