"""Padding by polynomial extrapolation.

The oracle: extrapolating a polynomial of degree at most the padding's own degree reproduces it exactly, at the
edges and, along the diagonals, at the corners, since a polynomial in 2D restricted to a line is a polynomial of
the same degree in 1D. So pad a sampled polynomial, and compare with the same polynomial sampled on the larger
grid.
"""

import pytest
import torch

from randomthought.padding import (pad_constant_1d, pad_constant_2d,
                                   pad_linear_1d, pad_linear_2d,
                                   pad_quadratic_1d, pad_quadratic_2d)

PADS_2D = {0: pad_constant_2d, 1: pad_linear_2d, 2: pad_quadratic_2d}
PADS_1D = {0: pad_constant_1d, 1: pad_linear_1d, 2: pad_quadratic_1d}

def poly2d(degree, y, x):
    """A polynomial of the given total degree, with every coefficient up to that degree nonzero."""
    terms = {0: torch.full_like(x, 1.5),
             1: 0.7 * x - 1.3 * y,
             2: 0.4 * x**2 + 0.9 * x * y - 0.6 * y**2}
    return sum(terms[d] for d in range(degree + 1))

def grid(n, pad):
    # Integer coordinates, so that everything below is exact in float64 up to rounding.
    r = torch.arange(-pad, n + pad, dtype=torch.float64)
    return torch.meshgrid(r, r, indexing="ij")

@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("n", [1, 3])
def test_pad_2d_is_exact_for_its_degree(degree, n):
    y, x = grid(8, 0)
    Y, X = grid(8, n)
    padded = PADS_2D[degree](n, poly2d(degree, y, x))
    assert padded.shape == (8 + 2 * n, 8 + 2 * n)
    assert torch.allclose(padded, poly2d(degree, Y, X), rtol=0, atol=1e-9)

@pytest.mark.parametrize("degree", [1, 2])
def test_pad_2d_of_too_low_a_degree_is_not_exact(degree):
    # Negative control: the fixture must be able to tell a right extrapolation from a wrong one.
    y, x = grid(8, 0)
    Y, X = grid(8, 2)
    padded = PADS_2D[degree - 1](2, poly2d(degree, y, x))
    assert not torch.allclose(padded, poly2d(degree, Y, X), rtol=0, atol=1e-9), \
        "this fixture cannot tell a correct extrapolation from one of too low a degree"

@pytest.mark.parametrize("degree", [0, 1, 2])
def test_pad_1d_is_exact_for_its_degree(degree):
    t = torch.arange(8, dtype=torch.float64)
    T = torch.arange(-3, 8 + 3, dtype=torch.float64)
    p = lambda t: sum(c * t**d for d, c in zip(range(degree + 1), (1.5, -0.7, 0.4)))  # noqa: E731 -- a local polynomial
    assert torch.allclose(PADS_1D[degree](3, p(t)), p(T), rtol=0, atol=1e-9)

def test_pad_constant_2d_is_replicate():
    f = torch.randn(5, 7, dtype=torch.float64)
    expected = torch.nn.functional.pad(f[None, None], (2, 2, 2, 2), mode="replicate")[0, 0]
    assert torch.equal(pad_constant_2d(2, f), expected)

def test_pad_is_differentiable():
    f = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda f: pad_quadratic_2d(2, f), (f,))
