"""Older WLSQM differentiation algorithms, each fitting with one stencil shared by a whole region of the image.

Superseded by `differentiate.prepare` and its solvers, which give every pixel near an edge a stencil of its own,
and are more accurate near the corners. Kept so that results obtained with these remain reproducible, and not
re-exported by the package: import them from `randomthought.differentiate_legacy`.

The kernels (`differentiate`, `fit_quadratic`, `fit_linear`, `fit_constant`) fit with one stencil over the whole
image, so they either lose the edges (`padding="VALID"`), or extrapolate the data past them (`padding="SAME"`).
The high-level functions (`hifi_differentiate`, `hifier_differentiate`) run a kernel separately on each edge
and corner, with a one-sided stencil on the actual data.
"""

__all__ = ["hifier_differentiate",  # Second best algorithm, not as accurate near corners, slower, uses less VRAM. Recommended for low-VRAM setups.
           "hifi_differentiate",   # Third best algorithm, a variant of the second.
           "differentiate",  # kernel for `hifi*`, can also be used separately for interior-only (fast), or with low-quality extrapolation at edges
           "fit_quadratic",  # kernel for `hifi*`; like `differentiate`, but compute function values too
           "fit_linear",  # kernel for `hifi*`; like `fit_quadratic`, but perform a locally linear fit instead
           "fit_constant",  # kernel for `hifi*`; like `fit_quadratic`, but perform a locally constant fit instead
           "coeffs_diffonly",  # for interpreting output of `differentiate`
           "coeffs_full"]  # for interpreting output of all other algorithms

import typing

import numpy as np

import torch

from .padding import pad_quadratic_2d, pad_linear_2d

coeffs_diffonly = {"dx": 0, "dy": 1, "dx2": 2, "dxdy": 3, "dy2": 4}  # for interpreting output of `differentiate`
coeffs_full = {"f": 0, "dx": 1, "dy": 2, "dx2": 3, "dxdy": 4, "dy2": 5}  # for interpreting output of all other algorithms

Array = typing.Union[np.ndarray, torch.Tensor]


# --------------------------------------------------------------------------------
# Basic API. Slower, not as accurate in corners.
#
# See `wlsqm.pdf` in the `python-wlsqm` docs for details on the algorithm.

def make_interior_stencil(N: int) -> np.ndarray:
    """Return an array of integer offset pairs for a square-shaped stencil of (2N + 1)×(2N + 1) points.

    `N`: neighborhood size parameter (how many grid spacings on each axis)

    Return value is a rank-2 np-array of shape [n_neighbors, 2], each row `[Δy, Δx]`.
    """
    if N is None or N < 1:
        raise ValueError(f"Must specify N ≥ 1, got {N}")
    neighbors = [[iy, ix] for iy in range(-N, N + 1)
                          for ix in range(-N, N + 1)]  # if not (iy == 0 and ix == 0) ...but including the center point does no harm.
    return np.array(neighbors, dtype=int)


# The four kernels differ only in the basis of the local model. Each basis function takes the offsets `dx`, `dy`
# from the center pixel, in scaled space (where the furthest distance in the stencil is 1); `scale` gives the
# factor that undoes the derivative scaling for each component, from `xscale` and `yscale`.
#
# Essentially, the quadratic surrogate is based on the Taylor series of our function `f`::
#
#   f(xk, yk) ≈ f(xi, yi) + ∂f/∂x dx + ∂f/∂y dy + ∂²f/∂x² (1/2 dx²) + ∂²f/∂x∂y dx dy + ∂²f/∂y² (1/2 dy²)
#            =: f(xi, yi) + ∂f/∂x c[k,0] + ∂f/∂y c[k,1] + ∂²f/∂x² c[k,2] + ∂²f/∂x∂y c[k,3] + ∂²f/∂y² c[k,4]
#
# where the c[k,i] are known geometric factors. Given a neighborhood around a given center point (xi, yi)
# with 6 or more pixels (xk, yk, fk), we can write a linear equation system that yields approximate
# derivatives of the quadratic surrogate at the center point (xi, yi).
#
# Because we are solving for 5 coefficients, we must use at least 6 neighbors to make the fitting problem
# overdetermined (hence "least squares meshfree method"). Note that we are not actually solving an
# overdetermined *linear equation system*. Although our *problem* is overdetermined, it turns out that
# we can solve this problem using an appropriately constructed linear equation system with a square matrix.
# See the `python-wlsqm` docs for details.
#
# Also, the surrogate is *not* an exact truncation of the Taylor series of `f`, in the following sense:
#
# If we were to later fit a higher-order surrogate, and compare the result to the quadratic surrogate,
# also all the lower-order approximate derivatives would have slightly different values (even though the
# algorithm is completely deterministic). This is unlike in a Taylor series, where increasing the order
# adds more terms, but does not change the values of the ones already computed. The surrogate is
# least-squares optimal, at the given order (and *only* at that order), absorbing also the truncation
# error into the coefficients.
#
# `differentiate` fits no constant term: it fits the differences `f[g[n,k]] - f[n]` from the center value,
# taking `f[n]` as exact. The `fit_*` kernels fit the constant too, treating `f[n]` as missing, and take the
# neighbors' values as given (we least-squares over them anyway, so it doesn't matter if they're noisy); see
# `wlsqm_gen.pdf` in the `python-wlsqm` docs. (The function value at the center point can actually be used, simply
# by including the center point `[0, 0]` in the stencil. Then it's treated as one of the `f[g[n,k]]`, just like
# the actual neighbors. Only the constant term is nonzero at the center.)
_BASES = {
    "diffonly": (lambda dx, dy: [dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2],
                 lambda xs, ys: [xs, ys, xs**2, xs * ys, ys**2]),
    "quadratic": (lambda dx, dy: [torch.ones_like(dx), dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2],
                  lambda xs, ys: [1.0, xs, ys, xs**2, xs * ys, ys**2]),
    "linear": (lambda dx, dy: [torch.ones_like(dx), dx, dy],
               lambda xs, ys: [1.0, xs, ys]),
    "constant": (lambda dx, dy: [torch.ones_like(dx)],
                 lambda xs, ys: [1.0]),
}

def _fit(basis: str, N: typing.Optional[int], X: Array, Y: Array, Z: Array, *,
         padding: str, stencil: typing.Optional[np.ndarray]) -> torch.Tensor:
    """[internal helper] The kernel shared by `differentiate` and the `fit_*` functions, which see."""
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    if stencil is None and N is None:
        raise ValueError("Must specify exactly one of `stencil` or `N`; neither was given.")
    if stencil is not None and N is not None:
        raise ValueError("Cannot specify both a custom `stencil` and `N`. When using a custom `stencil`, please call with `N=None`.")
    if stencil is not None and padding.upper() == "SAME":
        raise ValueError("Cannot use `padding='SAME'` with a custom `stencil`. Please use `padding='VALID'`.")
    Z = torch.as_tensor(Z)
    dtype = Z.dtype if Z.is_floating_point() else torch.float64
    Z = Z.to(dtype)
    X = torch.as_tensor(X, device=Z.device).to(torch.float64)
    Y = torch.as_tensor(Y, device=Z.device).to(torch.float64)
    if padding.upper() == "SAME":
        X = pad_linear_2d(N, X)
        Y = pad_linear_2d(N, Y)
        Z = pad_quadratic_2d(N, Z)
    for name, tensor in (("X", X), ("Y", Y), ("Z", Z)):
        if tensor.ndim != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {tensor.ndim}")
        if not (tensor.shape[0] >= 2 and tensor.shape[1] >= 2):
            raise ValueError(f"Expected `{name}` to be at least of size [2 2]; got {list(tensor.shape)}")

    # Generic offset distance stencil for all neighbors.
    neighbors = stencil if stencil is not None else make_interior_stencil(N)  # [#k, 2]
    min_yoffs, max_yoffs = int(np.min(neighbors[:, 0])), int(np.max(neighbors[:, 0]))
    min_xoffs, max_xoffs = int(np.min(neighbors[:, 1])), int(np.max(neighbors[:, 1]))

    # Derivative scaling for numerical stability: x' := x / xscale  ⇒  d/dx → (1 / xscale) d/dx'.
    #
    # We choose xscale to make magnitudes near 1. Similarly for y. We base the scaling on the grid spacing in raw coordinate space,
    # defining the furthest distance in the stencil (along each coordinate axis) in the scaled space as 1.
    xscale = float(X[0, 1] - X[0, 0]) * max(abs(min_xoffs), abs(max_xoffs))
    yscale = float(Y[1, 0] - Y[0, 0]) * max(abs(min_yoffs), abs(max_yoffs))

    # Scale the data values to [-1, 1], too. All-zero data stays as is.
    zscale = torch.max(torch.abs(Z))
    zscale = torch.where(zscale > 0, zscale, torch.ones_like(zscale))
    Z = Z / zscale

    # Since we have a uniform grid in this application, the distance matrix of neighbors for each point is the same,
    # so we need to assemble only one. Any node in the interior is fine, since the local topology and geometry are
    # the same for all of them.
    iy, ix = -min_yoffs, -min_xoffs
    dx = X[iy + neighbors[:, 0], ix + neighbors[:, 1]] - X[iy, ix]  # [#k]
    dy = Y[iy + neighbors[:, 0], ix + neighbors[:, 1]] - Y[iy, ix]  # [#k]
    # A stencil with no extent along an axis has nothing to scale; the constant basis does not use the offsets.
    dx = dx / xscale if xscale else dx
    dy = dy / yscale if yscale else dy
    terms, scales = _BASES[basis]
    c = torch.stack(terms(dx, dy), dim=-1).to(dtype)  # [#k, #rows]

    # Tensor viewpoint. Define the indices as follows:
    #   `n`: pixel in batch,
    #   `k`: neighbor,
    #   `i`: row of MLS equation system "A x = b"
    #   `j`: column of MLS equation system "A x = b"
    # and let `f[n] = f(x[n], y[n])`, and `g[n,k]` the (global) pixel index of neighbor `k` of pixel `n`.
    #
    # Then, in the general case, the MLS equation systems for the batch are given by:
    #   A[n,i,j] = ∑k( c[n,k,i] * c[n,k,j] )
    #   b[n,i] = ∑k( f[g[n,k]] * c[n,k,i] )          (with `f[g[n,k]] - f[n]` in place of `f[g[n,k]]` for `differentiate`)
    #
    # On a uniform grid, c[n1,k,i] = c[n2,k,i] =: c[k,i] for any n1, n2, so this simplifies to:
    #   A[i,j] = ∑k( c[k,i] * c[k,j] )
    #   b[n,i] = ∑k( f[g[n,k]] * c[k,i] )
    #
    # In practice we still have to chop the edges, which modifies the pixel indexing slightly.
    # Since we use a single stencil, we can form the equations for the interior part only, whereas
    # for the neighbor data values we need to use the full original data.
    A = c.T @ c  # A[i,j] = ∑k( c[k,i] * c[k,j] )

    # The index sets for the neighbor data. First, we index the function value data linearly:
    f = Z.reshape(-1)
    # Then determine the linear indices of the valid (interior) points:
    ny, nx = Z.shape
    all_multi_to_linear = torch.arange(ny * nx, device=Z.device).reshape(ny, nx)  # C storage order
    interior_multi_to_linear = all_multi_to_linear[-min_yoffs:(ny - max_yoffs), -min_xoffs:(nx - max_xoffs)]  # take the valid part
    interior_idx = interior_multi_to_linear.reshape(-1)  # [n_interior_points]
    offset_idx = torch.as_tensor(neighbors[:, 0] * nx + neighbors[:, 1], device=Z.device)  # [#k], linear index *offset* of each neighbor
    gnk = interior_idx.unsqueeze(1) + offset_idx.unsqueeze(0)  # [n_interior_points, #k], an "outer sum"

    fgnk = f[gnk]  # [n_interior_points, #k]
    if basis == "diffonly":
        fgnk = fgnk - f[interior_idx].unsqueeze(1)
    bs = fgnk @ c  # [n_interior_points, #rows]

    # The solution of the linear systems (one per pixel, all with the same matrix) yields the jacobian and hessian
    # of the surrogate.
    df = torch.linalg.solve(A, bs.T)  # [#rows, n_interior_points]

    # Undo the derivative scaling,  d/dx' → d/dx
    scale = torch.tensor(scales(xscale, yscale), dtype=dtype, device=Z.device).unsqueeze(-1)  # for broadcasting
    df = df / scale
    return df.reshape(df.shape[0], *interior_multi_to_linear.shape) * zscale


def differentiate(N: typing.Optional[int], X: Array, Y: Array, Z: Array, *,
                  padding: str, stencil: typing.Optional[np.ndarray] = None) -> torch.Tensor:
    """[kernel] Fit a 2nd order surrogate polynomial to data values on a meshgrid, to estimate derivatives.

    Each pixel is associated with a local quadratic model (in an overlapping patch of pixels).

    Note the distance matrix `A` (generated automatically) is 5×5 regardless of `N`, but for large `N`,
    assembly takes longer because there are more contributions to each matrix element.

    `N`: neighborhood size parameter (how many grid spacings on each axis)
    `X`, `Y`, `Z`: data in meshgrid format for x, y, and function value, respectively

    `padding`: similar to convolution operations, one of:
        "VALID": Operate in the interior only. This chops off `N` points at the edges on each axis.
        "SAME": Preserve data tensor dimensions. Automatically use local extrapolation to estimate
                `X`, `Y`, and `Z` outside the edges.

    `stencil`: Optional: rank-2 np.array of integer offsets `[[Δy0, Δx0], [Δy1, Δx1], ...]`, in grid units.
               This explicitly specifies which grid points to include to estimate the local model.

               When specified:
                 - Only the `padding="VALID"` mode is available (if you need edges too, consider
                   the higher level API `hifi_differentiate` or `hifier_differentiate`),
                 - `N` must be `None`,
                 - This custom `stencil` is used instead of automatically constructing a centered stencil
                   based on the value of `N`.
               The position of the valid part is automatically determined based on the stencil.

    Computes in the dtype of `Z` (float64 if `Z` is not floating-point), on its device.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    dx, dy, dx2, dxdy, dy2, in that order.
    """
    return _fit("diffonly", N, X, Y, Z, padding=padding, stencil=stencil)


# --------------------------------------------------------------------------------
# Fit also function values.
#
# See `wlsqm_gen.pdf` in the `python-wlsqm` docs for details on the algorithm.

def fit_quadratic(N: typing.Optional[int], X: Array, Y: Array, Z: Array, *,
                  padding: str, stencil: typing.Optional[np.ndarray] = None) -> torch.Tensor:
    """[kernel] Like `differentiate`, but fit function values too.

    Each pixel is associated with a local quadratic model (in an overlapping patch of pixels).

    As well as estimating derivatives, this can be used as a local least squares denoiser.

    Note the distance matrix `A` (generated automatically) is 6×6 regardless of `N`, but for large `N`,
    assembly takes longer because there are more contributions to each matrix element.

    The parameters are as for `differentiate`.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    f, dx, dy, dx2, dxdy, dy2, in that order.
    """
    return _fit("quadratic", N, X, Y, Z, padding=padding, stencil=stencil)


def fit_linear(N: typing.Optional[int], X: Array, Y: Array, Z: Array, *,
               padding: str, stencil: typing.Optional[np.ndarray] = None) -> torch.Tensor:
    """[kernel] Like `fit_quadratic`, but fit function values and first derivatives only.

    Each pixel is associated with a local linear model (in an overlapping patch of pixels).

    This can be used as a local least squares denoiser.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    f, dx, dy, in that order.
    """
    return _fit("linear", N, X, Y, Z, padding=padding, stencil=stencil)


def fit_constant(N: typing.Optional[int], X: Array, Y: Array, Z: Array, *,
                 padding: str, stencil: typing.Optional[np.ndarray] = None) -> torch.Tensor:
    """[kernel] Like `fit_quadratic`, but fit function values only.

    Each pixel is associated with a local constant model (in an overlapping patch of pixels).

    This can be used as a local least squares denoiser.

    Return value is a rank-3 tensor of shape `[1, ny, nx]` (for API consistency with the other kernels).
    The only channel is the function value.
    """
    return _fit("constant", N, X, Y, Z, padding=padding, stencil=stencil)


# --------------------------------------------------------------------------------
# Improved edge handling
#
# Not as good as `prepare`/`solve`, but better than extrapolation with `padding="SAME"`.
#
# We provide two variants, `hifi_differentiate` and `hifier_differentiate`. The quality difference is in the name. :)

def _assemble(*, interior, top, bottom, left, right, ul, ur, ll, lr) -> torch.Tensor:
    """[internal helper] Assemble the output of `hifi*` from its parts. Data format is [channels, rows, columns]."""
    # 1) Assemble padded top and bottom edges, with corners.
    fulltop = torch.cat([ul, top, ur], dim=2)  # e.g. [[5, 10, 10], [5, 10, 236], [5, 10, 10]] -> [5, 10, 256]
    fullbottom = torch.cat([ll, bottom, lr], dim=2)
    # 2) Assemble middle part, padding left and right.
    widened = torch.cat([left, interior, right], dim=2)  # e.g. [[5, 236, 10], [5, 236, 236], [5, 236, 10]] -> [5, 236, 256]
    # 3) Assemble the final tensor.
    return torch.cat([fulltop, widened, fullbottom], dim=1)  # e.g. [[5, 10, 256], [5, 236, 256], [5, 10, 256]] -> [5, 256, 256]


def hifi_differentiate(N: int, X: Array, Y: Array, Z: Array, *,
                       kernel: typing.Callable = differentiate) -> torch.Tensor:
    """[high-level] Like `differentiate` or `fit_quadratic`, but treat the edges using asymmetric stencils.

    This combines the accuracy advantage of `padding="VALID"` with the range of `padding="SAME"`.
    The results won't be *fully* accurate near the edges, but they do come from the actual data,
    so in general they should be better than a simple quadratic extrapolation (which is what
    `differentiate` and `fit_quadratic` use when `padding="SAME"`).

    `N`: Neighborhood size; must be ≥ 2 to make the equation system solvable also near the corners.
         (There must be at least 6 points in the stencil for `differentiate`, 7 for `fit_quadratic`,
          after the central `(2 * N + 1, 2 * N + 1)` stencil is clipped to the data region.)

    `kernel`: One of the WLSQM differentiation functions, such as `differentiate` or `fit_quadratic`.
    """
    if N < 2:
        raise ValueError(f"`hifi_differentiate` requires N ≥ 2; got {N}.")
    Z = torch.as_tensor(Z)
    X = torch.as_tensor(X, device=Z.device)
    Y = torch.as_tensor(Y, device=Z.device)
    ny, nx = Z.shape

    def stencil(yrange, xrange):
        return np.array([[iy, ix] for iy in yrange for ix in xrange], dtype=int)
    def run(rows, cols, yrange, xrange, expected_shape):
        out = kernel(N=None, X=X[rows, cols], Y=Y[rows, cols], Z=Z[rows, cols], padding="VALID",
                     stencil=stencil(yrange, xrange))
        assert tuple(out.shape[1:]) == expected_shape, out.shape
        return out

    full, lo, hi = slice(None), slice(None, 2 * N), slice(-2 * N, None)
    both, down, up = range(-N, N + 1), range(0, N + 1), range(-N, 1)
    return _assemble(interior=run(full, full, both, both, (ny - 2 * N, nx - 2 * N)),
                     top=run(lo, full, down, both, (N, nx - 2 * N)),
                     bottom=run(hi, full, up, both, (N, nx - 2 * N)),
                     left=run(full, lo, both, down, (ny - 2 * N, N)),
                     right=run(full, hi, both, up, (ny - 2 * N, N)),
                     ul=run(lo, lo, down, down, (N, N)),
                     ur=run(lo, hi, down, up, (N, N)),
                     ll=run(hi, lo, up, down, (N, N)),
                     lr=run(hi, hi, up, up, (N, N)))


def hifier_differentiate(N: int, X: Array, Y: Array, Z: Array, *,
                         kernel: typing.Callable = differentiate) -> torch.Tensor:
    """[high-level] Like `hifi_differentiate`, but with specialized stencils for each row/column near the edge.

    This is slower, but uses all the data near the edges, for a much more accurate estimate especially
    when the data is noisy.

    At the corners, we do a simple approximation based on averaging the two applicable edge handlers at each corner.
    """
    if N < 2:
        raise ValueError(f"`hifier_differentiate` requires N ≥ 2; got {N}.")
    Z = torch.as_tensor(Z)
    X = torch.as_tensor(X, device=Z.device)
    Y = torch.as_tensor(Y, device=Z.device)
    ny, nx = Z.shape

    def intarray(x):
        return np.array(x, dtype=int)
    def run(rows, cols, stencil):
        return kernel(N=None, X=X[rows, cols], Y=Y[rows, cols], Z=Z[rows, cols], padding="VALID", stencil=stencil)

    # The interior can be handled uniformly, so it costs just one differentiator dispatch (for a large amount of data).
    interior = run(slice(None), slice(None), make_interior_stencil(N))
    assert tuple(interior.shape[1:]) == (ny - 2 * N, nx - 2 * N), interior.shape

    # Treat the edges.
    #
    # E.g. for N = 2 at the top edge, we can customize the stencil for each row like this:
    #
    #   row 0  row 1  row 2 ... (look as much up as we have data available)
    #   ++x++  +++++  +++++
    #   +++++  ++x++  +++++
    #   +++++  +++++  ++x++
    #          +++++  +++++
    #                 +++++
    #
    # Compare `hifi_differentiate`, which uses the "row 0" type of stencil for all rows near the upper edge.
    # Our strategy costs N differentiator dispatches per edge.
    def treat_top(ix_start=-N, ix_stop=N + 1, datax_start=0, datax_stop=None):
        rows = []
        for row in range(N):
            this_row = run(slice(None, N + row + 1), slice(datax_start, datax_stop),
                           intarray([[iy, ix] for iy in range(-row, N + 1) for ix in range(ix_start, ix_stop)]))
            assert this_row.shape[1] == 1, this_row.shape  # one row
            rows.append(this_row)
        return torch.cat(rows, dim=1)

    def treat_bottom(ix_start=-N, ix_stop=N + 1, datax_start=0, datax_stop=None):
        rows = []
        for row in range(-N, 0):
            this_row = run(slice(-(N - row), None), slice(datax_start, datax_stop),
                           intarray([[iy, ix] for iy in range(-N, -row) for ix in range(ix_start, ix_stop)]))
            assert this_row.shape[1] == 1, this_row.shape  # one row
            rows.append(this_row)
        return torch.cat(rows, dim=1)

    #  col0  col1  col2  ... (look as much to the left as we have data available)
    #   +++  ++++  +++++
    #   +++  ++++  +++++
    #   x++  +x++  ++x++
    #   +++  ++++  +++++
    #   +++  ++++  +++++
    def treat_left(iy_start=-N, iy_stop=N + 1, datay_start=0, datay_stop=None):
        cols = []
        for col in range(N):
            this_col = run(slice(datay_start, datay_stop), slice(None, N + col + 1),
                           intarray([[iy, ix] for iy in range(iy_start, iy_stop) for ix in range(-col, N + 1)]))
            assert this_col.shape[2] == 1, this_col.shape  # one column
            cols.append(this_col)
        return torch.cat(cols, dim=2)

    def treat_right(iy_start=-N, iy_stop=N + 1, datay_start=0, datay_stop=None):
        cols = []
        for col in range(-N, 0):
            this_col = run(slice(datay_start, datay_stop), slice(-(N - col), None),
                           intarray([[iy, ix] for iy in range(iy_start, iy_stop) for ix in range(-N, -col)]))
            assert this_col.shape[2] == 1, this_col.shape  # one column
            cols.append(this_col)
        return torch.cat(cols, dim=2)

    top, bottom = treat_top(), treat_bottom()
    left, right = treat_left(), treat_right()
    assert tuple(top.shape[1:]) == tuple(bottom.shape[1:]) == (N, nx - 2 * N), (top.shape, bottom.shape)
    assert tuple(left.shape[1:]) == tuple(right.shape[1:]) == (ny - 2 * N, N), (left.shape, right.shape)

    # The most accurate solution in the corners would be to use a per-pixel customized stencil,
    # at a cost of N² differentiator dispatches per corner (one for each pixel in the corner region).
    #
    # Let's try a cheaper solution, which also allows us to reuse the edge handlers: use both applicable
    # variants of edge treatment, and average them, at a cost of 2*N dispatches per corner.
    #
    # That is, e.g. at the upper left, with N = 2, average the result from these stencils (top edge treatment):
    #
    #   row 0  row 1  row 2 ... (to accommodate corner, look only to the right)
    #     x++    +++    +++
    #     +++    x++    +++
    #     +++    +++    x++
    #            +++    +++
    #                   +++
    #
    # with the result from these (left edge treatment):
    #
    #   col 0 col 1  col 2 ... (to accommodate corner, look only down)
    #     x++  +x++  ++x++
    #     +++  ++++  +++++
    #     +++  ++++  +++++
    #
    # Feeding in a data region of size [2 * N, 2 * N] then yields a result of size [N, N].
    #
    # The quality is worst at the corner pixel, where both stencils coincide, and are only of size [N + 1, N + 1].
    # There's not much that can be done about that, except use a larger neighborhood and risk numerical instability.
    # Even the optimal N² method would have this limitation.
    ul = (treat_top(ix_start=0, datax_stop=2 * N) + treat_left(iy_start=0, datay_stop=2 * N)) / 2
    ur = (treat_top(ix_stop=1, datax_start=-2 * N) + treat_right(iy_start=0, datay_stop=2 * N)) / 2
    ll = (treat_bottom(ix_start=0, datax_stop=2 * N) + treat_left(iy_stop=1, datay_start=-2 * N)) / 2
    lr = (treat_bottom(ix_stop=1, datax_start=-2 * N) + treat_right(iy_stop=1, datay_start=-2 * N)) / 2
    for corner in (ul, ur, ll, lr):
        assert tuple(corner.shape[1:]) == (N, N), corner.shape

    return _assemble(interior=interior, top=top, bottom=bottom, left=left, right=right, ul=ul, ur=ur, ll=ll, lr=lr)
