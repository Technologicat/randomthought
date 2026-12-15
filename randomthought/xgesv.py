"""A simple partial pivoting (row swap) linear equation system solver based on LU decomposition.

Usually, `torch.linalg.solve`, or `torch.linalg.lu_factor` and `torch.linalg.lu_solve`, are preferable, but
they have no kernel for float16 or bfloat16, on the CPU or on CUDA (PyTorch 2.15). Of course float16 doesn't
have much accuracy, but in some use cases it can be useful to explore whether it would be enough, to obtain a
possible speedup. (For the WLSQM systems of `differentiate`, it was not.)

The recommended way is:

  1) Ignore the decomposition routines here and use the much faster `torch.linalg.lu_factor`, then convert
     its pivots with `permutation_from_pivots` (its `LU` is in the packed format used here).
  2) Cast your `LU` to the desired dtype.
  3) If the dtype is not supported by PyTorch's kernels, use the `lu_solve` routine from here.

As usual, we separate the solving process into decomposition and triangular solve stages.
This allows reusing the decomposition when solving a new RHS with the same matrix
(or in the batched version, a new set of RHSs with the same set of matrices).

(And as you already know, as a bonus, the LU decomposition gives you the determinant - it is the product of
the diagonal of the packed LU, up to the sign of the permutation.)

This is a port of the basic functionality of:
  https://github.com/Technologicat/pylu/blob/master/pylu/dgesv.pxd

This solver is based on high-level tensor operations, so it can run with any supported dtype. Note this also
means it's slower than PyTorch's native kernels - so this can be used for testing whether float16 accuracy would
be enough for your use case, but the performance is likely slower than the native kernel on float32.
"""

__all__ = ["lu_decompose",  # batched, many independent equation systems
           "lu_solve",
           "lu_unpack",
           "permutation_from_pivots",
           "lu_decompose_one",  # one equation system
           "lu_solve_one",
           "lu_unpack_one"]

import typing

import torch


# --------------------------------------------------------------------------------
# Batched versions, for many independent equation systems.

def lu_unpack(lu: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """[debug] Decode packed format produced by `lu_decompose`.

    lu: rank-3 tensor, [batch, n, n]. Batch of packed LU decompositions from `lu_decompose`.

    Returns a tuple of rank-3 tensors, `(l, u)`.
    """
    if lu.ndim != 3 or lu.shape[1] != lu.shape[2]:
        raise ValueError(f"Expected `lu` to be a tensor of shape [batch, n, n], got {list(lu.shape)}")
    n = lu.shape[-1]
    eye = torch.eye(n, dtype=lu.dtype, device=lu.device)
    return torch.tril(lu, diagonal=-1) + eye, torch.triu(lu)


def permutation_from_pivots(pivots: torch.Tensor) -> torch.Tensor:
    """Convert the pivots of `torch.linalg.lu_factor` into the permutation vector used here.

    `torch.linalg.lu_factor` returns its permutation LAPACK-style, as a sequence of row interchanges: at step `i`,
    row `i` was swapped with row `pivots[i] - 1` (1-based). This module, like PyLU, uses a permutation vector `p`
    such that `(P A)[i] = A[p[i]]`.

    `pivots`: rank-2 tensor, [batch, n], or rank-1, [n], integer.

    Returns `p`, of the same shape, int64.
    """
    pivots = pivots.to(torch.int64) - 1
    p = torch.arange(pivots.shape[-1], device=pivots.device).expand_as(pivots).clone()
    for i in range(pivots.shape[-1]):
        target = pivots[..., i:i + 1]  # keep the last dimension, for gather/scatter
        pi = p[..., i:i + 1].clone()
        p[..., i:i + 1] = torch.gather(p, -1, target)
        p.scatter_(-1, target, pi)
    return p


def lu_decompose(a: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """LU decompose a batch of `n × n` matrices, using partial pivoting (row swaps).

    Produces matrices `L` and `U`, and a row-swapping permutation matrix `P`, such that::

      P A = L U

    The permutation matrix `P` is actually encoded as a permutation vector `p`.

    `a`: rank-3 tensor, [batch, n, n]. A batch of square matrices to be LU decomposed.

    Returns: `(lu, p)`, where
       `lu`: rank-3 tensor, [batch, n, n]; the `L` and `U` matrices.

             The storage format is packed so that the diagonal elements of `L` are implicitly 1 (not stored).
             The diagonal of `lu` stores the diagonal elements of `U`.

             That is, `lu = L + U - eye`.

       `p`: rank-2 tensor, [batch, n], int64; permutation vectors used in partial pivoting.
    """
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError(f"Expected `a` to be a tensor of shape [batch, n, n], got {list(a.shape)}")
    batch, n = a.shape[0], a.shape[1]
    lu = a.clone()  # decomposed in-place
    p = torch.arange(n, device=a.device).repeat(batch, 1)
    m = torch.arange(batch, device=a.device)

    for k in range(n):
        # Pivot: find row `r` such that `|a_rk| = max( |a_sk|, s = k, k+1, ..., n-1 )` (note 0-based indexing).
        # `argmax` returns the first maximal value, as the strict comparison in PyLU's scan does.
        r = k + torch.argmax(torch.abs(lu[:, k:, k]), dim=1)  # [batch]

        # Swap elements `k` and `r` of permutation vector `p`
        pk = p[:, k].clone()
        p[:, k] = p[m, r]
        p[m, r] = pk

        # Physically swap also the corresponding rows of A.
        #
        # This may seem a silly way to do it (why not indirect via p?), but it makes future accesses faster,
        # because then we won't need to use the permutation vector p when accessing A or lu.
        #
        # (It is still needed for accessing the RHS vector when solving the actual equation system.)
        rowk = lu[:, k, :].clone()
        lu[:, k, :] = lu[m, r, :]
        lu[m, r, :] = rowk

        # # TODO: Fail gracefully if the pivoted lu[k, k] is below some tolerance
        # # TODO: make the tolerance depend on dtype
        # if lu[k, k] <= 1e-6:
        #     return False

        # Each element below is updated once, from values this step does not write, so updating a row at a time
        # gives the same result, rounding included, as updating element by element.
        for i in range(k + 1, n):
            lu[:, i, k] = lu[:, i, k] / lu[:, k, k]
            lu[:, i, k + 1:] = lu[:, i, k + 1:] - lu[:, i, k:k + 1] * lu[:, k, k + 1:]

    return lu, p


def lu_solve(lu: torch.Tensor, p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve a batch of linear equation systems after the matrices have been LU-decomposed.

    `lu`: rank-3 tensor, [batch, n, n]. Batch of packed LU decompositions from `lu_decompose`.
    `p`: rank-2 tensor, [batch, n]. Permutation vector from `lu_decompose`.
    `b`: rank-2 tensor, [batch, n]. Right-hand side of `A x = b`.

    The equation to be solved is::

      A x = b

    in the form::

      P A x = P b

    where P is a permutation matrix (that permutes rows), and `P A = L U`. Hence::

      L U x = P b

    This equation is equivalent with the system::

      L y = P b
      U x = y

    We first solve `L y = P b` and then `U x = y`.

    Returns `x`, a rank-2 tensor [batch, n]; solution for `P A x = P b`.

    Differentiable with regard to `lu` and `b`.
    """
    if lu.ndim != 3 or lu.shape[1] != lu.shape[2]:
        raise ValueError(f"Expected `lu` to be a tensor of shape [batch, n, n], got {list(lu.shape)}")
    n = lu.shape[1]
    for name, tensor in (("p", p), ("b", b)):
        if tensor.ndim != 2 or tensor.shape[1] != n:
            raise ValueError(f"Expected {name} to be a tensor of shape [batch, n], and from `lu`, n = {n}; got {list(tensor.shape)}")

    # Built a component at a time, in a list rather than in-place, so that autograd can follow it.
    pb = torch.gather(b, 1, p)  # x := P b

    # Solve `L y = P b` by forward substitution.
    y = []
    for i in range(n):
        yi = pb[:, i]
        for j in range(i):
            yi = yi - lu[:, i, j] * y[j]
        y.append(yi)

    # Solve `U x = y` by backward substitution.
    x = [None] * n
    for i in range(n - 1, -1, -1):
        xi = y[i]
        for j in range(i + 1, n):
            xi = xi - lu[:, i, j] * x[j]
        x[i] = xi / lu[:, i, i]
    return torch.stack(x, dim=1)


# --------------------------------------------------------------------------------
# Non-batched versions, for one equation system.
#
# Thin wrappers over the batched versions, with a batch of one.

def lu_unpack_one(lu: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """[debug] Decode packed format produced by `lu_decompose_one`.

    lu: rank-2 tensor, [n, n]. Packed LU decomposition from `lu_decompose_one`.

    Returns a tuple of rank-2 tensors, `(l, u)`.
    """
    if lu.ndim != 2 or lu.shape[0] != lu.shape[1]:
        raise ValueError(f"Expected `lu` to be a tensor of shape [n, n], got {list(lu.shape)}")
    l, u = lu_unpack(lu.unsqueeze(0))  # noqa: E741 -- `l` is the conventional name of the factor
    return l[0], u[0]


def lu_decompose_one(a: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """LU decompose an `n × n` matrix, using partial pivoting (row swaps).

    Like `lu_decompose`, which see, but for one matrix: `a` is [n, n], and the returned `lu` is [n, n] and `p` is [n].
    """
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected `a` to be a tensor of shape [n, n], got {list(a.shape)}")
    lu, p = lu_decompose(a.unsqueeze(0))
    return lu[0], p[0]


def lu_solve_one(lu: torch.Tensor, p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve a linear equation system after the matrix has been LU-decomposed.

    Like `lu_solve`, which see, but for one system: `lu` is [n, n], `p` and `b` are [n], and so is the result.
    """
    if lu.ndim != 2 or lu.shape[0] != lu.shape[1]:
        raise ValueError(f"Expected `lu` to be a tensor of shape [n, n], got {list(lu.shape)}")
    return lu_solve(lu.unsqueeze(0), p.unsqueeze(0), b.unsqueeze(0))[0]
