"""The WLSQM differentiator, against calculus.

Three oracles, none of which needs a reference implementation:

- A quadratic fit reproduces a quadratic polynomial exactly, so its value, jacobian and hessian must come out
  exact at every pixel, edges and corners included.
- On a smooth function, the error must fall with the grid spacing h at the method's order. With `N` fixed in grid
  units, the stencil shrinks with h. In the interior the stencil is symmetric, so the odd terms of the Taylor
  remainder cancel: the function value converges as O(h⁴), and every derivative as O(h²).
- The solvers solve the same systems, so they must agree with each other.
"""

import math

import numpy as np
import pytest
import sympy as sy
import torch

from randomthought.differentiate import (prepare, solve, solve_fast, solve_lu, solve_lu_custom, coeffs_full,
                                         multi_to_linear, linear_to_multi, _correlate_valid)

x_, y_ = sy.symbols("x y")

def derivatives(expr):
    """The exact value, jacobian and hessian of a SymPy expression, as NumPy functions, in `coeffs_full` order."""
    parts = {"f": expr, "dx": sy.diff(expr, x_), "dy": sy.diff(expr, y_),
             "dx2": sy.diff(expr, x_, 2), "dxdy": sy.diff(expr, x_, y_), "dy2": sy.diff(expr, y_, 2)}
    return {k: sy.lambdify((x_, y_), v) for k, v in parts.items()}

def meshgrid(resolution, lo=0.0, hi=math.pi, device="cpu"):
    xx = torch.linspace(lo, hi, resolution, dtype=torch.float64, device=device)
    Y, X = torch.meshgrid(xx, xx, indexing="ij")
    return X, Y

def errors(expr, *, resolution, N, solver=solve, format="A", dtype=torch.float64, low_vram=False, device="cpu"):
    """Max abs error of each output channel, in the interior and over the whole image."""
    fs = derivatives(expr)
    X, Y = meshgrid(resolution, device=device)
    Xn, Yn = X.cpu().numpy(), Y.cpu().numpy()
    Z = torch.as_tensor(fs["f"](Xn, Yn) * np.ones_like(Xn))
    preps, _ = prepare(N, X, Y, dtype=dtype, format=format, low_vram=low_vram)
    out = solver(*preps, Z, low_vram=low_vram).cpu().double().numpy()
    Ni = math.ceil(N)
    result = {}
    for name, i in coeffs_full.items():
        err = np.abs(out[i] - fs[name](Xn, Yn) * np.ones_like(Xn))
        result[name] = (err[Ni:-Ni, Ni:-Ni].max(), err.max())
    return result

QUADRATIC = 1.5 + 0.7 * x_ - 1.3 * y_ + 0.4 * x_**2 + 0.9 * x_ * y_ - 0.6 * y_**2
SMOOTH = sy.sin(x_) * sy.cos(y_)

@pytest.mark.parametrize("p", [2.0, 1.0, 3.0, "inf"])
def test_quadratic_is_reproduced_exactly_everywhere(p):
    fs = derivatives(QUADRATIC)
    X, Y = meshgrid(24)
    Xn, Yn = X.numpy(), Y.numpy()
    preps, _ = prepare(3.5, X, Y, p=p, dtype=torch.float64, low_vram=False)
    out = solve(*preps, fs["f"](Xn, Yn), low_vram=False).numpy()
    for name, i in coeffs_full.items():
        assert np.abs(out[i] - fs[name](Xn, Yn) * np.ones_like(Xn)).max() < 1e-9, name

def test_smooth_function_is_not_reproduced_exactly():
    # Negative control for the test above: a fixture on which the method makes an error, so that the exactness
    # above is a property of quadratic data rather than of the test.
    errs = errors(SMOOTH, resolution=24, N=3.5)
    assert errs["dx2"][1] > 1e-4, "the differentiator reproduced a non-quadratic exactly; the exactness test proves nothing"

@pytest.mark.parametrize("p", [2.0, 1.0, 3.0, 1.5, "inf"])
def test_stencil_is_symmetric(p):
    # The neighborhood is a p-norm ball, symmetric under negation for any p. Without absolute values in the norm,
    # an odd p admits every point with a negative coordinate, and a non-integer p raises negatives to complex powers.
    X, Y = meshgrid(24)
    _, stencil = prepare(3.5, X, Y, p=p, dtype=torch.float64)
    assert {tuple(s) for s in stencil} == {(-a, -b) for a, b in stencil}
    assert (0, 0) in {tuple(s) for s in stencil}

def test_convergence_order_in_the_interior():
    resolutions = (32, 64, 128)
    errs = [errors(SMOOTH, resolution=r, N=4.5) for r in resolutions]
    expected = {"f": 4, "dx": 2, "dy": 2, "dx2": 2, "dxdy": 2, "dy2": 2}
    for name, order in expected.items():
        for coarse, fine in zip(errs, errs[1:]):
            observed = math.log2(coarse[name][0] / fine[name][0])
            assert observed > order - 0.3, f"{name}: observed order {observed:.2f}, expected {order}"

def test_edges_converge():
    # At the edges the stencil is clipped to one side, so the odd terms no longer cancel and the orders drop; but
    # the error must still fall.
    coarse, fine = (errors(SMOOTH, resolution=r, N=4.5) for r in (32, 64))
    for name in coeffs_full:
        assert fine[name][1] < coarse[name][1] / 1.5, name

@pytest.mark.parametrize("low_vram", [False, True])
def test_solvers_agree(low_vram):
    reference = errors(SMOOTH, resolution=32, N=3.5, low_vram=low_vram)
    for solver in (solve_lu, solve_lu_custom):
        other = errors(SMOOTH, resolution=32, N=3.5, solver=solver, format="LUp", low_vram=low_vram)
        for name in coeffs_full:
            assert other[name][1] == pytest.approx(reference[name][1], rel=1e-6), (solver.__name__, name)

def test_low_vram_float32_is_close_to_float64():
    exact = errors(SMOOTH, resolution=32, N=3.5)
    lowp = errors(SMOOTH, resolution=32, N=3.5, dtype=torch.float32, low_vram=True)
    for name in coeffs_full:
        assert lowp[name][0] < 1.5 * exact[name][0] + 1e-4, name

def test_float16_runs_on_the_custom_solver():
    X, Y = meshgrid(24)
    Z = torch.sin(X) * torch.cos(Y)
    (lu, pivots, c, scale, *rest), _ = prepare(3.5, X, Y, dtype=torch.float32, format="LUp")
    half = solve_lu_custom(lu.half(), pivots, c.half(), scale.half(), *rest, Z)
    full = solve_lu(lu, pivots, c, scale, *rest, Z)
    assert half.dtype == torch.float16
    assert torch.allclose(half[0].float(), full[0], atol=0.05)  # the function value, at float16 accuracy

def test_all_zero_data_gives_zeros():
    X, Y = meshgrid(16)
    preps, _ = prepare(2.5, X, Y, dtype=torch.float64)
    assert torch.equal(solve(*preps, torch.zeros(16, 16)), torch.zeros(6, 16, 16, dtype=torch.float64))

def test_solve_is_differentiable():
    X, Y = meshgrid(12)
    preps, _ = prepare(2.5, X, Y, dtype=torch.float64, low_vram=False)
    z = (torch.sin(X) * torch.cos(Y) + 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: solve(*preps, z, low_vram=False), (z,))

def test_index_mappers_roundtrip():
    shape = (5, 7)
    iyix = torch.tensor([[0, 0], [2, 3], [4, 6]])
    assert torch.equal(linear_to_multi(multi_to_linear(iyix, shape=shape), shape=shape), iyix)

def test_prepare_rejects_bad_input():
    X, Y = meshgrid(16)
    with pytest.raises(ValueError):
        prepare(0.5, X, Y)
    with pytest.raises(ValueError):
        prepare(8, X, Y)  # image smaller than one stencil
    with pytest.raises(ValueError):
        prepare(2.5, X, Y, p=0.5)
    with pytest.raises(ValueError):
        prepare(2.5, X, Y, format="LU")

@pytest.mark.gpu
def test_gpu_matches_cpu():
    cpu = errors(SMOOTH, resolution=32, N=3.5)
    gpu = errors(SMOOTH, resolution=32, N=3.5, device="cuda")
    for name in coeffs_full:
        assert gpu[name][1] == pytest.approx(cpu[name][1], rel=1e-6), name


# --------------------------------------------------------------------------------
# The convolution fast path

@pytest.mark.parametrize("low_vram", [False, True])
def test_solve_fast_matches_solve(low_vram):
    X, Y = meshgrid(40)
    Z = torch.sin(X) * torch.cos(Y) + 0.3 * X * Y
    preps, _ = prepare(4.5, X, Y, dtype=torch.float64, low_vram=low_vram)
    assert torch.allclose(solve_fast(*preps, Z, low_vram=low_vram), solve(*preps, Z, low_vram=low_vram), rtol=0, atol=1e-10)

def test_solve_fast_reproduces_a_quadratic_exactly():
    fs = derivatives(QUADRATIC)
    X, Y = meshgrid(24)
    Xn, Yn = X.numpy(), Y.numpy()
    preps, _ = prepare(3.5, X, Y, dtype=torch.float64)
    out = solve_fast(*preps, fs["f"](Xn, Yn)).numpy()
    for name, i in coeffs_full.items():
        assert np.abs(out[i] - fs[name](Xn, Yn) * np.ones_like(Xn)).max() < 1e-9, name

def test_solve_fast_on_a_non_square_image():
    # The interior filter decodes the stencil's linear offsets with the image width; a square image would hide a
    # mix-up of the two axes.
    xx = torch.linspace(0, 2, 30, dtype=torch.float64)
    yy = torch.linspace(0, 1, 17, dtype=torch.float64)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")
    Z = torch.sin(3 * X) * torch.cos(2 * Y)
    preps, _ = prepare(3.5, X, Y, dtype=torch.float64)
    assert torch.allclose(solve_fast(*preps, Z), solve(*preps, Z), rtol=0, atol=1e-10)

def test_correlate_valid_matches_conv2d():
    g = torch.Generator().manual_seed(3)
    z = torch.randn(21, 33, generator=g, dtype=torch.float64)
    kernels = torch.randn(4, 7, 7, generator=g, dtype=torch.float64)
    expected = torch.nn.functional.conv2d(z[None, None], kernels[:, None])[0]
    assert torch.allclose(_correlate_valid(z, kernels), expected, rtol=0, atol=1e-12)

def test_solve_fast_is_differentiable():
    X, Y = meshgrid(12)
    preps, _ = prepare(2.5, X, Y, dtype=torch.float64)
    z = (torch.sin(X) * torch.cos(Y) + 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: solve_fast(*preps, z), (z,))

@pytest.mark.gpu
def test_solve_fast_float32_on_gpu_is_as_accurate_as_solve():
    # A float32 convolution in cuDNN runs in TF32 by default, which loses the second derivatives to cancellation:
    # an interior error of 0.25 at this size, against 1e-3 for `solve`.
    X, Y = meshgrid(512, device="cuda")
    Z = torch.sin(X) * torch.cos(Y)
    exact_dx2 = -Z
    preps, _ = prepare(8.5, X, Y, dtype=torch.float32)
    interior = (slice(9, -9), slice(9, -9))
    fast = (solve_fast(*preps, Z)[3].double() - exact_dx2)[interior].abs().max()
    slow = (solve(*preps, Z)[3].double() - exact_dx2)[interior].abs().max()
    assert fast <= slow, f"solve_fast dx2 error {fast:.1e}, solve's {slow:.1e}"

@pytest.mark.parametrize("low_vram, format", [(True, "LUp"), (False, "A")])
def test_prepare_prints_statistics(capsys, low_vram, format):
    X, Y = meshgrid(16)
    prepare(2.5, X, Y, low_vram=low_vram, format=format, print_statistics=True, indent="  ")
    out = capsys.readouterr().out
    assert "Assembled 49 stencils" in out  # 1 + 4N + 4N², N = 3
    assert out.count("Done in") == (6 if not low_vram else 5)  # one per stage; `neighbors` only without low_vram
