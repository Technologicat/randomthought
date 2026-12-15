"""The older WLSQM algorithms, against calculus.

Each kernel fits a local polynomial model, so it reproduces data of its own degree exactly. The `hifi*` functions
use one-sided box stencils at the edges, each of which still determines a quadratic, so they are exact on a
quadratic everywhere, corners included. And `padding="SAME"` extrapolates the data quadratically, which a quadratic
survives exactly.
"""

import math

import numpy as np
import pytest
import torch

from randomthought.differentiate_legacy import (differentiate, fit_quadratic, fit_linear, fit_constant,
                                                hifi_differentiate, hifier_differentiate,
                                                coeffs_diffonly, coeffs_full)

def grid(ny=20, nx=24):
    Y, X = torch.meshgrid(torch.linspace(0, 1, ny, dtype=torch.float64),
                          torch.linspace(0, 1.5, nx, dtype=torch.float64), indexing="ij")
    return X, Y

def quadratic(X, Y):
    """Value and exact derivatives of a quadratic, by name."""
    return {"f": 1.5 + 0.7 * X - 1.3 * Y + 0.4 * X**2 + 0.9 * X * Y - 0.6 * Y**2,
            "dx": 0.7 + 0.8 * X + 0.9 * Y, "dy": -1.3 + 0.9 * X - 1.2 * Y,
            "dx2": torch.full_like(X, 0.8), "dxdy": torch.full_like(X, 0.9), "dy2": torch.full_like(X, -1.2)}

def assert_exact(out, exact, coeffs, *, valid=None):
    for name, i in coeffs.items():
        expected = exact[name] if valid is None else exact[name][valid]
        assert torch.allclose(out[i], expected, rtol=0, atol=1e-9), name

@pytest.mark.parametrize("kernel, coeffs", [(differentiate, coeffs_diffonly), (fit_quadratic, coeffs_full)])
@pytest.mark.parametrize("padding", ["VALID", "SAME"])
def test_quadratic_kernels_are_exact_on_a_quadratic(kernel, coeffs, padding):
    X, Y = grid()
    N = 3
    out = kernel(N, X, Y, quadratic(X, Y)["f"], padding=padding)
    valid = (slice(N, -N), slice(N, -N)) if padding == "VALID" else None
    assert out.shape == (len(coeffs), *(X[valid].shape if valid else X.shape))
    assert_exact(out, quadratic(X, Y), coeffs, valid=valid)

def test_fit_linear_is_exact_on_a_plane():
    X, Y = grid()
    plane = {"f": 2.0 + 0.5 * X - 0.25 * Y, "dx": torch.full_like(X, 0.5), "dy": torch.full_like(X, -0.25)}
    out = fit_linear(2, X, Y, plane["f"], padding="VALID")
    assert_exact(out, plane, {"f": 0, "dx": 1, "dy": 2}, valid=(slice(2, -2), slice(2, -2)))

def test_fit_constant_is_exact_on_a_constant():
    X, Y = grid()
    out = fit_constant(2, X, Y, torch.full_like(X, 3.25), padding="SAME")
    assert out.shape == (1, *X.shape)
    assert torch.allclose(out[0], torch.full_like(X, 3.25), rtol=0, atol=1e-12)

def test_fit_linear_is_not_exact_on_a_quadratic():
    # Negative control: a model of too low a degree must show an error on this fixture, or the exactness tests
    # above prove nothing about the degree. Not in `dx`: on a symmetric stencil the quadratic terms are even, so
    # they project to zero on the odd `dx` and leave it exact. They bias the constant term, by the stencil's
    # second moment times the curvature.
    X, Y = grid()
    out = fit_linear(2, X, Y, quadratic(X, Y)["f"], padding="VALID")
    assert (out[0] - quadratic(X, Y)["f"][2:-2, 2:-2]).abs().max() > 1e-6

@pytest.mark.parametrize("hifi", [hifi_differentiate, hifier_differentiate])
@pytest.mark.parametrize("kernel, coeffs", [(differentiate, coeffs_diffonly), (fit_quadratic, coeffs_full)])
def test_hifi_is_exact_on_a_quadratic_everywhere(hifi, kernel, coeffs):
    X, Y = grid()
    out = hifi(3, X, Y, quadratic(X, Y)["f"], kernel=kernel)
    assert out.shape == (len(coeffs), *X.shape)
    assert_exact(out, quadratic(X, Y), coeffs)

def test_hifier_converges_on_a_smooth_function():
    def max_error(n):
        X, Y = grid(n, n)
        out = hifier_differentiate(3, X, Y, torch.sin(3 * X) * torch.cos(2 * Y))
        return (out[coeffs_diffonly["dx"]] - 3 * torch.cos(3 * X) * torch.cos(2 * Y)).abs().max()
    coarse, fine = max_error(32), max_error(64)
    assert math.log2(coarse / fine) > 0.8  # one-sided stencils at the edges: about first order there

def test_all_zero_data_gives_zeros():
    X, Y = grid()
    assert torch.equal(fit_quadratic(2, X, Y, torch.zeros_like(X), padding="SAME"), torch.zeros(6, *X.shape, dtype=X.dtype))

def test_argument_checks():
    X, Y = grid()
    Z = torch.zeros_like(X)
    with pytest.raises(ValueError):
        differentiate(2, X, Y, Z, padding="FULL")
    with pytest.raises(ValueError):
        differentiate(None, X, Y, Z, padding="VALID")
    with pytest.raises(ValueError):
        differentiate(2, X, Y, Z, padding="VALID", stencil=np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError):
        hifi_differentiate(1, X, Y, Z)
    with pytest.raises(ValueError):
        hifier_differentiate(1, X, Y, Z)
