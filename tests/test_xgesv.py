"""The hand-written batched LU solver, against `torch.linalg` and against the factorization identity."""

import pytest
import torch

from randomthought.xgesv import (lu_decompose, lu_solve, lu_unpack, permutation_from_pivots,
                                 lu_decompose_one, lu_solve_one, lu_unpack_one)

def random_systems(batch=7, n=6, dtype=torch.float64, seed=1234):
    g = torch.Generator().manual_seed(seed)
    # Diagonally weighted, so well conditioned, but with a zero leading entry in one system: that row must be
    # pivoted away, or the decomposition divides by zero.
    a = torch.randn(batch, n, n, generator=g, dtype=dtype) + n * torch.eye(n, dtype=dtype)
    a[0, 0, 0] = 0.0
    b = torch.randn(batch, n, generator=g, dtype=dtype)
    return a, b

def test_decompose_factorizes():
    a, _ = random_systems()
    lu, p = lu_decompose(a)
    l, u = lu_unpack(lu)  # noqa: E741 -- the conventional name of the factor
    assert torch.allclose(torch.gather(a, 1, p[:, :, None].expand_as(a)), l @ u, rtol=0, atol=1e-12)
    assert torch.equal(torch.diagonal(l, dim1=1, dim2=2), torch.ones(a.shape[:2], dtype=a.dtype))

def test_decompose_pivots_the_largest_magnitude():
    a, _ = random_systems()
    lu, p = lu_decompose(a)
    # Partial pivoting keeps every multiplier in L at most 1 in magnitude.
    l, _ = lu_unpack(lu)  # noqa: E741 -- the conventional name of the factor
    assert torch.abs(l).max() <= 1.0
    # That alone cannot tell pivoting from none on matrices this diagonally weighted. System 0 can: with a zero
    # leading entry it cannot be decomposed without pivoting.
    assert p[0, 0] != 0, "system 0 has a zero leading entry, so its first pivot must come from another row"

def test_solve_matches_torch():
    a, b = random_systems()
    lu, p = lu_decompose(a)
    assert torch.allclose(lu_solve(lu, p, b), torch.linalg.solve(a, b), rtol=0, atol=1e-12)

def test_permutation_from_pivots_makes_torch_lu_usable_here():
    a, b = random_systems()
    lu, pivots = torch.linalg.lu_factor(a)
    p = permutation_from_pivots(pivots)
    l, u = lu_unpack(lu)  # noqa: E741 -- the conventional name of the factor
    assert torch.allclose(torch.gather(a, 1, p[:, :, None].expand_as(a)), l @ u, rtol=0, atol=1e-12)
    assert torch.allclose(lu_solve(lu, p, b), torch.linalg.solve(a, b), rtol=0, atol=1e-12)

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_solve_runs_where_torch_has_no_kernel(dtype):
    # What the module is for. The accuracy is that of the dtype, so compare loosely against float64.
    a, b = random_systems()
    lu, p = lu_decompose(a.to(dtype))
    x = lu_solve(lu, p, b.to(dtype))
    assert x.dtype == dtype
    tol = {torch.float16: 2e-2, torch.bfloat16: 1e-1, torch.float32: 1e-5}[dtype]
    assert torch.allclose(x.double(), torch.linalg.solve(a, b), rtol=0, atol=tol)

def test_solve_is_differentiable():
    a, b = random_systems(batch=2, n=4)
    lu, p = lu_decompose(a)
    lu.requires_grad_(True)
    b.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda lu, b: lu_solve(lu, p, b), (lu, b))

def test_one_system_wrappers():
    a, b = random_systems(batch=1)
    lu, p = lu_decompose_one(a[0])
    assert lu.shape == a.shape[1:] and p.shape == b.shape[1:]
    l, u = lu_unpack_one(lu)  # noqa: E741 -- the conventional name of the factor
    assert torch.allclose(a[0][p], l @ u, rtol=0, atol=1e-12)
    assert torch.allclose(lu_solve_one(lu, p, b[0]), torch.linalg.solve(a[0], b[0]), rtol=0, atol=1e-12)

def test_shape_errors():
    with pytest.raises(ValueError):
        lu_decompose(torch.zeros(3, 4))
    with pytest.raises(ValueError):
        lu_solve(torch.zeros(2, 3, 3), torch.zeros(2, 4, dtype=torch.int64), torch.zeros(2, 3))
