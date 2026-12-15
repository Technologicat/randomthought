"""Older WLSQM differentiation algorithms, which extrapolate the image past its edges.

Superseded by `differentiate.prepare` and its solvers, which clip the stencil at the edges instead, and are more
accurate near corners. Kept so that results obtained with these remain reproducible.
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

import tensorflow as tf

from .padding import pad_quadratic_2d, pad_linear_2d

coeffs_diffonly = {"dx": 0, "dy": 1, "dx2": 2, "dxdy": 3, "dy2": 4}  # for interpreting output of `differentiate`
coeffs_full = {"f": 0, "dx": 1, "dy": 2, "dx2": 3, "dxdy": 4, "dy2": 5}  # for interpreting output of all other algorithms


# --------------------------------------------------------------------------------
# Basic API. Slower, not as accurate in corners.
#
# See `wlsqm.pdf` in the `python-wlsqm` docs for details on the algorithm.

# helper function
def make_interior_stencil(N: int) -> np.array:
    """Return an array of integer offset pairs for a square-shaped stencil of N×N points.

    `N`: neighborhood size parameter (how many grid spacings on each axis)

    Return value is a rank-2 np-array of shape [n_neighbors, 2].
    """
    if N is None or N < 1:
        raise ValueError(f"Must specify N ≥ 1, got {N}")
    neighbors = [[iy, ix] for iy in range(-N, N + 1)
                          for ix in range(-N, N + 1)]  # if not (iy == 0 and ix == 0) ...but including the center point does no harm.
    neighbors = np.array(neighbors, dtype=int)
    return neighbors


def differentiate(N: typing.Optional[int],
                  X: typing.Union[np.array, tf.Tensor],
                  Y: typing.Union[np.array, tf.Tensor],
                  Z: typing.Union[np.array, tf.Tensor],
                  *,
                  padding: str,
                  stencil: np.array = None) -> tf.Tensor:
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

    `stencil`: Optional: rank-2 np.array of integer offsets `[[Δx0, Δy0], [Δx1, Δy1], ...]`, in grid units.
               This explicitly specifies which grid points to include to estimate the local model.

               When specified:
                 - Only the `padding="VALID"` mode is available (if you need edges too, consider
                   the higher level API `hifi_differentiate` or `hifier_differentiate`),
                 - `N` is ignored,
                 - This custom `stencil` is used instead of automatically constructing a centered stencil
                   based on the value of `N`.
               The position of the valid part is automatically determined based on the stencil.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    dx, dy, dx2, dxdy, dy2, in that order.
    """
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    if stencil is None and N is None:
        raise ValueError("Must specify exactly one of `stencil` or `N`; neither was given.")
    if stencil is not None and N is not None:
        raise ValueError("Cannot specify both a custom `stencil` and `N`. When using a custom `stencil`, please call with `N=None`.")
    if stencil is not None and padding.upper() == "SAME":
        raise ValueError("Cannot use `padding='SAME'` with a custom `stencil`. Please use `padding='VALID'`.")
    if padding.upper() == "SAME":
        assert N is not None
        X = pad_linear_2d(N, X)
        Y = pad_linear_2d(N, Y)
        Z = pad_quadratic_2d(N, Z)
    for name, tensor in (("X", X), ("Y", Y), ("Z", Z)):
        shape = tf.shape(tensor)
        if len(shape) != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {len(shape)}")
        if not (int(shape[0]) >= 2 and int(shape[1]) >= 2):
            raise ValueError(f"Expected `{name}` to be at least of size [2 2]; got {shape}")

    # Generic offset distance stencil for all neighbors.
    neighbors = stencil if stencil is not None else make_interior_stencil(N)  # [#k, 2]
    min_yoffs = np.min(neighbors[:, 0])
    max_yoffs = np.max(neighbors[:, 0])
    min_xoffs = np.min(neighbors[:, 1])
    max_xoffs = np.max(neighbors[:, 1])
    max_abs_yoffs = max(abs(min_yoffs), abs(max_yoffs))
    max_abs_xoffs = max(abs(min_xoffs), abs(max_xoffs))

    # Derivative scaling for numerical stability: x' := x / xscale  ⇒  d/dx → (1 / xscale) d/dx'.
    #
    # We choose xscale to make magnitudes near 1. Similarly for y. We base the scaling on the grid spacing in raw coordinate space,
    # defining the furthest distance in the stencil (along each coordinate axis) in the scaled space as 1.
    #
    # We need to cast to `float` in case `tf` decides to give us a scalar tensor instead of a bare scalar. This happens when `X` and `Y` are padded.
    xscale = float(X[0, 1] - X[0, 0]) * max_abs_xoffs
    yscale = float(Y[1, 0] - Y[0, 0]) * max_abs_yoffs

    # Scale the data values to [-1, 1], too.
    zscale = tf.reduce_max(tf.abs(Z)).numpy()
    Z = Z / zscale

    def cki(dx, dy):
        """Compute the `c[k, i]` coefficients for surrogate fitting.

        Essentially, the quadratic surrogate is based on the Taylor series of our function `f`::

          f(xk, yk) ≈ f(xi, yi) + ∂f/∂x dx + ∂f/∂y dy + ∂²f/∂x² (1/2 dx²) + ∂²f/∂x∂y dx dy + ∂²f/∂y² (1/2 dy²)
                   =: f(xi, yi) + ∂f/∂x c[k,0] + ∂f/∂y c[k,1] + ∂²f/∂x² c[k,2] + ∂²f/∂x∂y c[k,3] + ∂²f/∂y² c[k,4]

        where the c[k,i] are known geometric factors. Given a neighborhood around a given center point (xi, yi)
        with 6 or more pixels (xk, yk, fk), we can write a linear equation system that yields approximate
        derivatives of the quadratic surrogate at the center point (xi, yi).

        Because we are solving for 5 coefficients, we must use at least 6 neighbors to make the fitting problem
        overdetermined (hence "least squares meshfree method"). Note that we are not actually solving an
        overdetermined *linear equation system*. Although our *problem* is overdetermined, it turns out that
        we can solve this problem using an appropriately constructed linear equation system with a square matrix.
        See the `python-wlsqm` docs for details.

        Also, the surrogate is *not* an exact truncation of the Taylor series of `f`, in the following sense:

        If we were to later fit a higher-order surrogate, and compare the result to the quadratic surrogate,
        also all the lower-order approximate derivatives would have slightly different values (even though the
        algorithm is completely deterministic). This is unlike in a Taylor series, where increasing the order
        adds more terms, but does not change the values of the ones already computed. The surrogate is
        least-squares optimal, at the given order (and *only* at that order), absorbing also the truncation
        error into the coefficients.

        `dx`, `dy`: offset distance in raw coordinate space. Either:
            - `float`, for a single pair of pixels
            - rank-1 `np.array`, for a batch of pixel pairs

        Return value:
            For float input: `c[i]`, rank-1 `np.array` of shape `(5,)`
            For array input with `k` elements: `c[k, i]`, rank-2 `np.array` of shape `(n, 5)`
        """
        dx = dx / xscale  # LHS: offset in scaled space (where the furthest distance in the stencil is 1)
        dy = dy / yscale
        return np.array([dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2]).T

    # Since we have a uniform grid in this application, the distance matrix of neighbors for each point is the same,
    # so we need to assemble only one.

    iy, ix = -min_yoffs, -min_xoffs  # Any node in the interior is fine, since the local topology and geometry are the same for all of them.
    # # This is what we want to do, but this crashes (invalid slice) if we hand it a padded `X` (which becomes a `tf.Tensor`):
    # dx = X[iy + neighbors[:, 0], ix + neighbors[:, 1]] - X[iy, ix]  # [#k]
    # dy = Y[iy + neighbors[:, 0], ix + neighbors[:, 1]] - Y[iy, ix]  # [#k]
    # So let's do it the `tf` way instead:
    indices = tf.constant(list(zip(iy + neighbors[:, 0], ix + neighbors[:, 1])))
    dx = tf.gather_nd(X, indices) - X[iy, ix]  # [#k]
    dy = tf.gather_nd(Y, indices) - Y[iy, ix]  # [#k]

    # Tensor viewpoint. Define the indices as follows:
    #   `n`: pixel in batch,
    #   `k`: neighbor,
    #   `i`: row of MLS equation system "A x = b"
    #   `j`: column of MLS equation system "A x = b"
    # and let `f[n] = f(x[n], y[n])`.
    #
    # Then, in the general case, the MLS equation systems for the batch are given by:
    #   A[n,i,j] = ∑k( c[n,k,i] * c[n,k,j] )
    #   b[n,i] = ∑k( (f[g[n,k]] - f[n]) * c[n,k,i] )
    #
    # where `g[n,k]` is the (global) pixel index, of neighbor `k` of pixel `n`.
    #
    # On a uniform grid, c[n1,k,i] = c[n2,k,i] =: c[k,i] for any n1, n2, so this simplifies to:
    #   A[i,j] = ∑k( c[k,i] * c[k,j] )
    #   b[n,i] = ∑k( (f[g[n,k]] - f[n]) * c[k,i] )
    #
    # In practice we still have to chop the edges, which modifies the pixel indexing slightly.
    # Since we use a single stencil, we can form the equations for the interior part only, whereas
    # for the neighbor data values we need to use the full original data.

    # Assemble `A`:
    c = cki(dx, dy)  # [#k, 5]
    A = tf.einsum("ki,kj->ij", c, c)  # A[i,j] = ∑k( c[k,i] * c[k,j] )

    # # In other words:
    # A = np.zeros((5, 5))
    # iy, ix = N, N
    # for offset_y, offset_x in neighbors:
    #     dx = X[iy + offset_y, ix + offset_x] - X[iy, ix]
    #     dy = Y[iy + offset_y, ix + offset_x] - Y[iy, ix]
    #     c = cki(dx, dy)
    #     for j in range(5):
    #         for n in range(5):
    #             A[j, n] += c[j] * c[n]
    # A = tf.constant(A)

    # Form the right-hand side for each pixel. This is the only part that depends on the data values f.
    #
    # As per the above summary, we need to compute:
    #   b[n,i] = ∑k( (f[g[n,k]] - f[n]) * c[k,i] )
    #
    # Let
    #   df[n,k] := f[g[n,k]] - f[n]
    # Then
    #   b[n,i] = ∑k( df[n,k] * c[k,i] )
    # which can be implemented as:
    #   b = tf.einsum("nk,ki->ni", df, c)
    #
    # The tricky part is computing the index sets for df. First, we index the function value data linearly:
    f = tf.reshape(Z, [-1])

    # Then determine the multi-indices for the interior points:
    npoints = tf.reduce_prod(tf.shape(X))
    all_multi_to_linear = tf.reshape(tf.range(npoints), tf.shape(X))  # e.g. [0, 1, 2, 3, 4, 5, ...] -> [[0, 1, 2], [3, 4, 5], ...]; C storage order assumed

    ystart = -min_yoffs
    ystop = -max_yoffs if max_yoffs else None
    xstart = -min_xoffs
    xstop = -max_xoffs if max_xoffs else None
    interior_multi_to_linear = all_multi_to_linear[ystart:ystop, xstart:xstop]  # take the valid part

    interior_idx = tf.reshape(interior_multi_to_linear, [-1])  # [n_interior_points], linear index of each interior pixel
    # linear index, C storage order: i = iy * size_x + ix
    offset_idx = neighbors[:, 0] * tf.shape(X)[1] + neighbors[:, 1]  # [#k], linear index *offset* for each neighbor in the neighborhood

    # Compute index sets for df. Use broadcasting to create an "outer sum" [n,1] + [1,k] -> [n,k].
    n = tf.expand_dims(interior_idx, axis=1)  # [n_interior_points, 1]
    offset_idx = tf.expand_dims(offset_idx, axis=0)  # [1, #k]
    gnk = n + offset_idx  # [n_interior_points, #k], linear index of each neighbor of each interior pixel

    # Now we can evaluate df, and finally b.
    df = tf.gather(f, gnk) - tf.gather(f, n)  # [n_interior_points, #k]
    # bs = tf.einsum("nk,ki->ni", df, c)  # This would be clearer...
    bs = tf.einsum("nk,ki->in", df, c)  # ...but this is the ordering `tf.linalg.solve` wants (components on axis 0, batch on axis 1).
    # (This ordering is when solving many RHS for the same LHS matrix.)

    # # In other words:
    # ny, nx = np.shape(X)
    # bs = []
    # for iy in range(N, ny - N):
    #     for ix in range(N, nx - N):
    #         b = np.zeros((5,))
    #         for offset_y, offset_x in neighbors:
    #             dx = X[iy + offset_y, ix + offset_x] - X[iy, ix]
    #             dy = Y[iy + offset_y, ix + offset_x] - Y[iy, ix]
    #             dz = Z[iy + offset_y, ix + offset_x] - Z[iy, ix]  # function value delta
    #             c = cki(dx, dy)
    #             for j in range(5):
    #                 b[j] += dz * c[j]
    #         bs.append(b)
    # bs = tf.stack(bs, axis=1)

    # The solution of the linear systems (one per pixel) yields the jacobian and hessian of the surrogate.
    df = tf.linalg.solve(A, bs)  # [5, n_interior_points]

    # Undo the derivative scaling,  d/dx' → d/dx
    scale = tf.constant([xscale, yscale, xscale**2, xscale * yscale, yscale**2], dtype=df.dtype)
    scale = tf.expand_dims(scale, axis=-1)  # for broadcasting
    df = df / scale

    df = tf.reshape(df, (5, *tf.shape(interior_multi_to_linear)))
    return df * zscale


# --------------------------------------------------------------------------------
# Fit also function values.
#
# See `wlsqm_gen.pdf` in the `python-wlsqm` docs for details on the algorithm.

def fit_quadratic(N: typing.Optional[int],
                  X: typing.Union[np.array, tf.Tensor],
                  Y: typing.Union[np.array, tf.Tensor],
                  Z: typing.Union[np.array, tf.Tensor],
                  *,
                  padding: str,
                  stencil: np.array = None) -> tf.Tensor:
    """[kernel] Like `differentiate`, but fit function values too.

    Each pixel is associated with a local quadratic model (in an overlapping patch of pixels).

    As well as estimating derivatives, this can be used as a local least squares denoiser.

    Note the distance matrix `A` (generated automatically) is 6×6 regardless of `N`, but for large `N`,
    assembly takes longer because there are more contributions to each matrix element.

    `N`: neighborhood size parameter (how many grid spacings on each axis)
    `X`, `Y`, `Z`: data in meshgrid format for x, y, and function value, respectively

    `padding`: similar to convolution operations, one of:
        "VALID": Operate in the interior only. This chops off `N` points at the edges on each axis.
        "SAME": Preserve data tensor dimensions. Automatically use local extrapolation to estimate
                `X`, `Y`, and `Z` outside the edges.

    `stencil`: Optional: rank-2 np.array of integer offsets `[[Δx0, Δy0], [Δx1, Δy1], ...]`, in grid units.
               This explicitly specifies which grid points to include to estimate the local model.

               When specified:
                 - Only the `padding="VALID"` mode is available (if you need edges too, consider
                   the higher level API `hifi_differentiate` or `hifier_differentiate`),
                 - `N` is ignored,
                 - This custom `stencil` is used instead of automatically constructing a centered stencil
                   based on the value of `N`.
               The position of the valid part is automatically determined based on the stencil.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    f, dx, dy, dx2, dxdy, dy2, in that order.
    """
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    if stencil is None and N is None:
        raise ValueError("Must specify exactly one of `stencil` or `N`; neither was given.")
    if stencil is not None and N is not None:
        raise ValueError("Cannot specify both a custom `stencil` and `N`. When using a custom `stencil`, please call with `N=None`.")
    if stencil is not None and padding.upper() == "SAME":
        raise ValueError("Cannot use `padding='SAME'` with a custom `stencil`. Please use `padding='VALID'`.")
    if padding.upper() == "SAME":
        assert N is not None
        X = pad_linear_2d(N, X)
        Y = pad_linear_2d(N, Y)
        Z = pad_quadratic_2d(N, Z)
    for name, tensor in (("X", X), ("Y", Y), ("Z", Z)):
        shape = tf.shape(tensor)
        if len(shape) != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {len(shape)}")
        if not (int(shape[0]) >= 2 and int(shape[1]) >= 2):
            raise ValueError(f"Expected `{name}` to be at least of size [2 2]; got {repr(shape)}")

    neighbors = stencil if stencil is not None else make_interior_stencil(N)  # [#k, 2]
    min_yoffs = np.min(neighbors[:, 0])
    max_yoffs = np.max(neighbors[:, 0])
    min_xoffs = np.min(neighbors[:, 1])
    max_xoffs = np.max(neighbors[:, 1])
    max_abs_yoffs = max(abs(min_yoffs), abs(max_yoffs))
    max_abs_xoffs = max(abs(min_xoffs), abs(max_xoffs))

    xscale = float(X[0, 1] - X[0, 0]) * max_abs_xoffs
    yscale = float(Y[1, 0] - Y[0, 0]) * max_abs_yoffs

    zscale = tf.reduce_max(tf.abs(Z)).numpy()
    Z = Z / zscale

    def cki(dx, dy):
        dx = dx / xscale
        dy = dy / yscale
        one = tf.ones_like(dx)  # for the constant term of the fit
        return np.array([one, dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2]).T

    iy, ix = -min_yoffs, -min_xoffs  # Any node in the interior is fine, since the local topology and geometry are the same for all of them.
    indices = tf.constant(list(zip(iy + neighbors[:, 0], ix + neighbors[:, 1])))
    dx = tf.gather_nd(X, indices) - X[iy, ix]  # [#k]
    dy = tf.gather_nd(Y, indices) - Y[iy, ix]  # [#k]

    # Definitions as before. In the general case, the MLS equation systems for the batch are now given by:
    #   A[n,i,j] = ∑k( c[n,k,i] * c[n,k,j] )
    #   b[n,i] = ∑k( f[g[n,k]] * c[n,k,i] )
    #
    # where `g[n,k]` is the (global) pixel index, of neighbor `k` of pixel `n`.
    #
    # On a uniform grid, c[n1,k,i] = c[n2,k,i] =: c[k,i] for any n1, n2, so this simplifies to:
    #   A[i,j] = ∑k( c[k,i] * c[k,j] )
    #   b[n,i] = ∑k( f[g[n,k]] * c[k,i] )
    #
    # Note we now have a constant term in the fit (there's one more value for the index `k`),
    # and `f[n]` is no longer needed in `b`. We essentially take the `f[g[n,k]]` as given
    # (we will least-squares over them anyway, so it doesn't matter if they're noisy),
    # and treat `f[n]` as missing. We then attempt to fit a constant term as an approximation
    # for `f[n]`. Details in `wlsqm_gen.pdf`.
    #
    # (Note that the function value at the center point can actually be used, simply by including
    #  the center point `[0, 0]` in the stencil. Then it's treated as one of the `f[g[n,k]]`,
    #  just like the actual neighbors. Only the constant term is nonzero at the center.)

    # Assemble `A`:
    c = cki(dx, dy)  # [#k, #rows]
    A = tf.einsum("ki,kj->ij", c, c)  # A[i,j] = ∑k( c[k,i] * c[k,j] )

    # Form the right-hand side for each pixel. This is the only part that depends on the data values f.
    #
    # As per the above summary, we need to compute:
    #   b[n,i] = ∑k( f[g[n,k]] * c[k,i] )
    #
    # which can be implemented as:
    #   b = tf.einsum("nk,ki->ni", fgnk, c)
    #
    # The tricky part is computing the index sets for df. First, we index the function value data linearly:
    f = tf.reshape(Z, [-1])

    # Then determine the multi-indices for the interior points:
    npoints = tf.reduce_prod(tf.shape(X))
    all_multi_to_linear = tf.reshape(tf.range(npoints), tf.shape(X))  # e.g. [0, 1, 2, 3, 4, 5, ...] -> [[0, 1, 2], [3, 4, 5], ...]; C storage order assumed

    ystart = -min_yoffs
    ystop = -max_yoffs if max_yoffs else None
    xstart = -min_xoffs
    xstop = -max_xoffs if max_xoffs else None
    interior_multi_to_linear = all_multi_to_linear[ystart:ystop, xstart:xstop]  # take the valid part

    interior_idx = tf.reshape(interior_multi_to_linear, [-1])  # [n_interior_points], linear index of each interior pixel
    # linear index, C storage order: i = iy * size_x + ix
    offset_idx = neighbors[:, 0] * tf.shape(X)[1] + neighbors[:, 1]  # [#k], linear index *offset* for each neighbor in the neighborhood

    # Compute index sets for df. Use broadcasting to create an "outer sum" [n,1] + [1,k] -> [n,k].
    n = tf.expand_dims(interior_idx, axis=1)  # [n_interior_points, 1]
    offset_idx = tf.expand_dims(offset_idx, axis=0)  # [1, #k]
    gnk = n + offset_idx  # [n_interior_points, #k], linear index of each neighbor of each interior pixel

    # Now we can evaluate df, and finally b.
    fgnk = tf.gather(f, gnk)  # [n_interior_points, #k]
    bs = tf.einsum("nk,ki->in", fgnk, c)

    df = tf.linalg.solve(A, bs)  # [nrows, n_interior_points]

    # Undo the derivative scaling,  d/dx' → d/dx
    scale = tf.constant([1.0, xscale, yscale, xscale**2, xscale * yscale, yscale**2], dtype=df.dtype)
    scale = tf.expand_dims(scale, axis=-1)  # for broadcasting
    df = df / scale

    nrows = tf.get_static_value(tf.shape(c), partial=True)[2]  # components of fit (6 for quadratic in 2D)
    df = tf.reshape(df, (nrows, *tf.shape(interior_multi_to_linear)))
    return df * zscale


def fit_linear(N: typing.Optional[int],
               X: typing.Union[np.array, tf.Tensor],
               Y: typing.Union[np.array, tf.Tensor],
               Z: typing.Union[np.array, tf.Tensor],
               *,
               padding: str,
               stencil: np.array = None) -> tf.Tensor:
    """[kernel] Like `fit_quadratic`, but fit function values and first derivatives only.

    Each pixel is associated with a local linear model (in an overlapping patch of pixels).

    This can be used as a local least squares denoiser.

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    f, dx, dy, in that order.
    """
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    if stencil is None and N is None:
        raise ValueError("Must specify exactly one of `stencil` or `N`; neither was given.")
    if stencil is not None and N is not None:
        raise ValueError("Cannot specify both a custom `stencil` and `N`. When using a custom `stencil`, please call with `N=None`.")
    if stencil is not None and padding.upper() == "SAME":
        raise ValueError("Cannot use `padding='SAME'` with a custom `stencil`. Please use `padding='VALID'`.")
    if padding.upper() == "SAME":
        assert N is not None
        X = pad_linear_2d(N, X)
        Y = pad_linear_2d(N, Y)
        Z = pad_quadratic_2d(N, Z)
    for name, tensor in (("X", X), ("Y", Y), ("Z", Z)):
        shape = tf.shape(tensor)
        if len(shape) != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {len(shape)}")
        if not (int(shape[0]) >= 2 and int(shape[1]) >= 2):
            raise ValueError(f"Expected `{name}` to be at least of size [2 2]; got {shape}")

    neighbors = stencil if stencil is not None else make_interior_stencil(N)  # [#k, 2]
    min_yoffs = np.min(neighbors[:, 0])
    max_yoffs = np.max(neighbors[:, 0])
    min_xoffs = np.min(neighbors[:, 1])
    max_xoffs = np.max(neighbors[:, 1])
    max_abs_yoffs = max(abs(min_yoffs), abs(max_yoffs))
    max_abs_xoffs = max(abs(min_xoffs), abs(max_xoffs))

    xscale = float(X[0, 1] - X[0, 0]) * max_abs_xoffs
    yscale = float(Y[1, 0] - Y[0, 0]) * max_abs_yoffs

    zscale = tf.reduce_max(tf.abs(Z)).numpy()
    Z = Z / zscale

    def cki(dx, dy):
        dx = dx / xscale
        dy = dy / yscale
        one = tf.ones_like(dx)  # for the constant term of the fit
        return np.array([one, dx, dy]).T

    iy, ix = -min_yoffs, -min_xoffs  # Any node in the interior is fine, since the local topology and geometry are the same for all of them.
    indices = tf.constant(list(zip(iy + neighbors[:, 0], ix + neighbors[:, 1])))
    dx = tf.gather_nd(X, indices) - X[iy, ix]  # [#k]
    dy = tf.gather_nd(Y, indices) - Y[iy, ix]  # [#k]

    # Assemble `A`:
    c = cki(dx, dy)  # [#k, 3]
    A = tf.einsum("ki,kj->ij", c, c)  # A[i,j] = ∑k( c[k,i] * c[k,j] )

    # Form the right-hand side for each point.
    #   b[n,i] = ∑k( f[g[n,k]] * c[k,i] )
    f = tf.reshape(Z, [-1])

    npoints = tf.reduce_prod(tf.shape(X))
    all_multi_to_linear = tf.reshape(tf.range(npoints), tf.shape(X))  # e.g. [0, 1, 2, 3, 4, 5, ...] -> [[0, 1, 2], [3, 4, 5], ...]; C storage order assumed

    ystart = -min_yoffs
    ystop = -max_yoffs if max_yoffs else None
    xstart = -min_xoffs
    xstop = -max_xoffs if max_xoffs else None
    interior_multi_to_linear = all_multi_to_linear[ystart:ystop, xstart:xstop]  # take the valid part

    interior_idx = tf.reshape(interior_multi_to_linear, [-1])  # [n_interior_points], linear index of each interior pixel
    # linear index, C storage order: i = iy * size_x + ix
    offset_idx = neighbors[:, 0] * tf.shape(X)[1] + neighbors[:, 1]  # [#k], linear index *offset* for each neighbor in the neighborhood

    # Compute index sets for df. Use broadcasting to create an "outer sum" [n,1] + [1,k] -> [n,k].
    n = tf.expand_dims(interior_idx, axis=1)  # [n_interior_points, 1]
    offset_idx = tf.expand_dims(offset_idx, axis=0)  # [1, #k]
    gnk = n + offset_idx  # [n_interior_points, #k], linear index of each neighbor of each interior pixel

    # Now we can evaluate df, and finally b.
    fgnk = tf.gather(f, gnk)  # [n_interior_points, #k]
    bs = tf.einsum("nk,ki->in", fgnk, c)

    df = tf.linalg.solve(A, bs)  # [nrows, n_interior_points]

    # Undo the derivative scaling,  d/dx' → d/dx
    scale = tf.constant([1.0, xscale, yscale], dtype=df.dtype)
    scale = tf.expand_dims(scale, axis=-1)  # for broadcasting
    df = df / scale

    nrows = tf.get_static_value(tf.shape(c), partial=True)[2]  # components of fit (3 for linear in 2D)
    df = tf.reshape(df, (nrows, *tf.shape(interior_multi_to_linear)))
    return df * zscale


def fit_constant(N: typing.Optional[int],
                 X: typing.Union[np.array, tf.Tensor],
                 Y: typing.Union[np.array, tf.Tensor],
                 Z: typing.Union[np.array, tf.Tensor],
                 *,
                 padding: str,
                 stencil: np.array = None) -> tf.Tensor:
    """[kernel] Like `fit_quadratic`, but fit function values only.

    Each pixel is associated with a local constant model (in an overlapping patch of pixels).

    This can be used as a local least squares denoiser.

    Return value is a rank-3 tensor of shape `[1, ny, nx]` (for API consistency with the other kernels).
    The only channel is the function value.
    """
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    if stencil is None and N is None:
        raise ValueError("Must specify exactly one of `stencil` or `N`; neither was given.")
    if stencil is not None and N is not None:
        raise ValueError("Cannot specify both a custom `stencil` and `N`. When using a custom `stencil`, please call with `N=None`.")
    if stencil is not None and padding.upper() == "SAME":
        raise ValueError("Cannot use `padding='SAME'` with a custom `stencil`. Please use `padding='VALID'`.")
    if padding.upper() == "SAME":
        assert N is not None
        X = pad_linear_2d(N, X)
        Y = pad_linear_2d(N, Y)
        Z = pad_quadratic_2d(N, Z)
    for name, tensor in (("X", X), ("Y", Y), ("Z", Z)):
        shape = tf.shape(tensor)
        if len(shape) != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {len(shape)}")
        if not (int(shape[0]) >= 2 and int(shape[1]) >= 2):
            raise ValueError(f"Expected `{name}` to be at least of size [2 2]; got {shape}")

    neighbors = stencil if stencil is not None else make_interior_stencil(N)  # [#k, 2]
    min_yoffs = np.min(neighbors[:, 0])
    max_yoffs = np.max(neighbors[:, 0])
    min_xoffs = np.min(neighbors[:, 1])
    max_xoffs = np.max(neighbors[:, 1])

    zscale = tf.reduce_max(tf.abs(Z)).numpy()
    Z = Z / zscale

    # TODO: this is stupid, rewrite the whole kernel for the piecewise constant case.
    def cki(dx, dy):
        one = tf.ones_like(dx)  # for the constant term of the fit
        return np.array([one]).T

    iy, ix = -min_yoffs, -min_xoffs  # Any node in the interior is fine, since the local topology and geometry are the same for all of them.
    indices = tf.constant(list(zip(iy + neighbors[:, 0], ix + neighbors[:, 1])))
    dx = tf.gather_nd(X, indices) - X[iy, ix]  # [#k]
    dy = tf.gather_nd(Y, indices) - Y[iy, ix]  # [#k]

    # Assemble `A`:
    c = cki(dx, dy)  # [#k, 1]
    A = tf.einsum("ki,kj->ij", c, c)  # A[i,j] = ∑k( c[k,i] * c[k,j] )

    # Form the right-hand side for each point.
    #   b[n,i] = ∑k( f[g[n,k]] * c[k,i] )
    f = tf.reshape(Z, [-1])

    npoints = tf.reduce_prod(tf.shape(X))
    all_multi_to_linear = tf.reshape(tf.range(npoints), tf.shape(X))  # e.g. [0, 1, 2, 3, 4, 5, ...] -> [[0, 1, 2], [3, 4, 5], ...]; C storage order assumed

    ystart = -min_yoffs
    ystop = -max_yoffs if max_yoffs else None
    xstart = -min_xoffs
    xstop = -max_xoffs if max_xoffs else None
    interior_multi_to_linear = all_multi_to_linear[ystart:ystop, xstart:xstop]  # take the valid part

    interior_idx = tf.reshape(interior_multi_to_linear, [-1])  # [n_interior_points], linear index of each interior pixel
    # linear index, C storage order: i = iy * size_x + ix
    offset_idx = neighbors[:, 0] * tf.shape(X)[1] + neighbors[:, 1]  # [#k], linear index *offset* for each neighbor in the neighborhood

    # Compute index sets for df. Use broadcasting to create an "outer sum" [n,1] + [1,k] -> [n,k].
    n = tf.expand_dims(interior_idx, axis=1)  # [n_interior_points, 1]
    offset_idx = tf.expand_dims(offset_idx, axis=0)  # [1, #k]
    gnk = n + offset_idx  # [n_interior_points, #k], linear index of each neighbor of each interior pixel

    # Now we can evaluate df, and finally b.
    fgnk = tf.gather(f, gnk)  # [n_interior_points, #k]
    bs = tf.einsum("nk,ki->in", fgnk, c)

    df = tf.linalg.solve(A, bs)  # [nrows, n_interior_points]

    nrows = tf.get_static_value(tf.shape(c), partial=True)[2]  # components of fit (1 for piecewise constant)
    df = tf.reshape(df, (nrows, *tf.shape(interior_multi_to_linear)))
    return df * zscale


# --------------------------------------------------------------------------------
# Improved edge handling
#
# Not as good as `prepare`/`solve`, but better than extrapolation with `padding="SAME"`.
#
# We provide two variants, `hifi_differentiate` and `hifier_differentiate`. The quality difference is in the name. :)

def hifi_differentiate(N: int,
                       X: typing.Union[np.array, tf.Tensor],
                       Y: typing.Union[np.array, tf.Tensor],
                       Z: typing.Union[np.array, tf.Tensor],
                       *,
                       kernel: typing.Callable = differentiate):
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

    intarray = lambda x: np.array(x, dtype=int)
    ny, nx = tf.shape(Z).numpy()

    interior_stencil = intarray([[iy, ix] for iy in range(-N, N + 1)
                                          for ix in range(-N, N + 1)])
    interior = kernel(N=None, X=X, Y=Y, Z=Z, padding="VALID", stencil=interior_stencil)
    assert (tf.shape(interior).numpy()[1:] == (ny - 2 * N, nx - 2 * N)).all(), tf.shape(interior)

    top_stencil = intarray([[iy, ix] for iy in range(0, N + 1)
                                     for ix in range(-N, N + 1)])
    top = kernel(N=None, X=X[:(2 * N), :], Y=Y[:(2 * N), :], Z=Z[:(2 * N), :], padding="VALID", stencil=top_stencil)
    assert (tf.shape(top).numpy()[1:] == (N, nx - 2 * N)).all(), tf.shape(top)

    bottom_stencil = intarray([[iy, ix] for iy in range(-N, 1)
                                        for ix in range(-N, N + 1)])
    bottom = kernel(N=None, X=X[-(2 * N):, :], Y=Y[-(2 * N):, :], Z=Z[-(2 * N):, :], padding="VALID", stencil=bottom_stencil)
    assert (tf.shape(bottom).numpy()[1:] == (N, nx - 2 * N)).all(), tf.shape(bottom)

    left_stencil = intarray([[iy, ix] for iy in range(-N, N + 1)
                                      for ix in range(0, N + 1)])
    left = kernel(N=None, X=X[:, :(2 * N)], Y=Y[:, :(2 * N)], Z=Z[:, :(2 * N)], padding="VALID", stencil=left_stencil)
    assert (tf.shape(left).numpy()[1:] == (ny - 2 * N, N)).all(), tf.shape(left)

    right_stencil = intarray([[iy, ix] for iy in range(-N, N + 1)
                                       for ix in range(-N, 1)])
    right = kernel(N=None, X=X[:, -(2 * N):], Y=Y[:, -(2 * N):], Z=Z[:, -(2 * N):], padding="VALID", stencil=right_stencil)
    assert (tf.shape(right).numpy()[1:] == (ny - 2 * N, N)).all(), tf.shape(right)

    ul_stencil = intarray([[iy, ix] for iy in range(0, N + 1)
                                    for ix in range(0, N + 1)])
    ul = kernel(N=None, X=X[:(2 * N), :(2 * N)], Y=Y[:(2 * N), :(2 * N)], Z=Z[:(2 * N), :(2 * N)], padding="VALID", stencil=ul_stencil)
    assert (tf.shape(ul).numpy()[1:] == (N, N)).all(), tf.shape(ul)

    ur_stencil = intarray([[iy, ix] for iy in range(0, N + 1)
                                    for ix in range(-N, 1)])
    ur = kernel(N=None, X=X[:(2 * N), -(2 * N):], Y=Y[:(2 * N), -(2 * N):], Z=Z[:(2 * N), -(2 * N):], padding="VALID", stencil=ur_stencil)
    assert (tf.shape(ur).numpy()[1:] == (N, N)).all(), tf.shape(ur)

    ll_stencil = intarray([[iy, ix] for iy in range(-N, 1)
                                    for ix in range(0, N + 1)])
    ll = kernel(N=None, X=X[-(2 * N):, :(2 * N)], Y=Y[-(2 * N):, :(2 * N)], Z=Z[-(2 * N):, :(2 * N)], padding="VALID", stencil=ll_stencil)
    assert (tf.shape(ll).numpy()[1:] == (N, N)).all(), tf.shape(ll)

    lr_stencil = intarray([[iy, ix] for iy in range(-N, 1)
                                    for ix in range(-N, 1)])
    lr = kernel(N=None, X=X[-(2 * N):, -(2 * N):], Y=Y[-(2 * N):, -(2 * N):], Z=Z[-(2 * N):, -(2 * N):], padding="VALID", stencil=lr_stencil)
    assert (tf.shape(lr).numpy()[1:] == (N, N)).all(), tf.shape(lr)

    # Assemble the output.
    # Data format is [channels, rows, columns].

    # 1) Assemble padded top and bottom edges, with corners.
    fulltop = tf.concat([ul, top, ur], axis=2)  # e.g. [[5, 10, 10], [5, 10, 236], [5, 10, 10]] -> [5, 10, 256]
    fullbottom = tf.concat([ll, bottom, lr], axis=2)

    # 2) Assemble middle part, padding left and right.
    widened = tf.concat([left, interior, right], axis=2)  # e.g. [[5, 236, 10], [5, 236, 236], [5, 236, 10]] -> [5, 236, 256]

    # 3) Assemble the final tensor.
    padded = tf.concat([fulltop, widened, fullbottom], axis=1)  # e.g. [[5, 10, 256], [5, 236, 256], [5, 10, 256]] -> [5, 256, 256]
    return padded


def hifier_differentiate(N: int,
                         X: typing.Union[np.array, tf.Tensor],
                         Y: typing.Union[np.array, tf.Tensor],
                         Z: typing.Union[np.array, tf.Tensor],
                         *,
                         kernel: typing.Callable = differentiate):
    """[high-level] Like `hifi_differentiate`, but with specialized stencils for each row/column near the edge.

    This is slower, but uses all the data near the edges, for a much more accurate estimate especially
    when the data is noisy.

    At the corners, we do a simple approximation based on averaging the two applicable edge handlers at each corner.
    """
    if N < 2:
        raise ValueError(f"`hifi_differentiate` requires N ≥ 2; got {N}.")

    intarray = lambda x: np.array(x, dtype=int)
    ny, nx = tf.shape(Z).numpy()

    # The interior can be handled uniformly, so it costs just one differentiator dispatch (for a large amount of data).
    interior_stencil = intarray([[iy, ix] for iy in range(-N, N + 1)
                                          for ix in range(-N, N + 1)])
    interior = kernel(N=None, X=X, Y=Y, Z=Z, padding="VALID", stencil=interior_stencil)
    assert (tf.shape(interior).numpy()[1:] == (ny - 2 * N, nx - 2 * N)).all(), tf.shape(interior)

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
    #
    def treat_top(ix_start=-N, ix_stop=N + 1, datax_start=0, datax_stop=None):
        rows = []
        for row in range(N):
            top_stencil = intarray([[iy, ix] for iy in range(-row, N + 1)
                                             for ix in range(ix_start, ix_stop)])
            this_row = kernel(N=None,
                              X=X[:(N + row + 1), datax_start:datax_stop],
                              Y=Y[:(N + row + 1), datax_start:datax_stop],
                              Z=Z[:(N + row + 1), datax_start:datax_stop],
                              padding="VALID", stencil=top_stencil)
            assert tf.shape(this_row).numpy()[1] == 1, tf.shape(this_row)  # one row
            rows.append(this_row)
        return tf.concat(rows, axis=1)
    top = treat_top()
    assert (tf.shape(top).numpy()[1:] == (N, nx - 2 * N)).all(), tf.shape(top)

    def treat_bottom(ix_start=-N, ix_stop=N + 1, datax_start=0, datax_stop=None):
        rows = []
        for row in range(-N, 0):
            bottom_stencil = intarray([[iy, ix] for iy in range(-N, -row)
                                                for ix in range(ix_start, ix_stop)])
            this_row = kernel(N=None,
                              X=X[-(N - row):, datax_start:datax_stop],
                              Y=Y[-(N - row):, datax_start:datax_stop],
                              Z=Z[-(N - row):, datax_start:datax_stop],
                              padding="VALID", stencil=bottom_stencil)
            assert tf.shape(this_row).numpy()[1] == 1, tf.shape(this_row)  # one row
            rows.append(this_row)
        return tf.concat(rows, axis=1)
    bottom = treat_bottom()
    assert (tf.shape(bottom).numpy()[1:] == (N, nx - 2 * N)).all(), tf.shape(bottom)

    #  col0  col1  col2  ... (look as much to the left as we have data available)
    #   +++  ++++  +++++
    #   +++  ++++  +++++
    #   x++  +x++  ++x++
    #   +++  ++++  +++++
    #   +++  ++++  +++++
    def treat_left(iy_start=-N, iy_stop=N + 1, datay_start=0, datay_stop=None):
        cols = []
        for col in range(N):
            left_stencil = intarray([[iy, ix] for iy in range(iy_start, iy_stop)
                                              for ix in range(-col, N + 1)])
            this_col = kernel(N=None,
                              X=X[datay_start:datay_stop, :(N + col + 1)],
                              Y=Y[datay_start:datay_stop, :(N + col + 1)],
                              Z=Z[datay_start:datay_stop, :(N + col + 1)],
                              padding="VALID", stencil=left_stencil)
            assert tf.shape(this_col).numpy()[2] == 1, tf.shape(this_col)  # one column
            cols.append(this_col)
        return tf.concat(cols, axis=2)
    left = treat_left()
    assert (tf.shape(left).numpy()[1:] == (ny - 2 * N, N)).all(), tf.shape(left)

    def treat_right(iy_start=-N, iy_stop=N + 1, datay_start=0, datay_stop=None):
        cols = []
        for col in range(-N, 0):
            right_stencil = intarray([[iy, ix] for iy in range(iy_start, iy_stop)
                                               for ix in range(-N, -col)])
            this_col = kernel(N=None,
                              X=X[datay_start:datay_stop, -(N - col):],
                              Y=Y[datay_start:datay_stop, -(N - col):],
                              Z=Z[datay_start:datay_stop, -(N - col):],
                              padding="VALID", stencil=right_stencil)
            assert tf.shape(this_col).numpy()[2] == 1, tf.shape(this_col)  # one column
            cols.append(this_col)
        return tf.concat(cols, axis=2)
    right = treat_right()
    assert (tf.shape(right).numpy()[1:] == (ny - 2 * N, N)).all(), tf.shape(right)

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
    ul1 = treat_top(ix_start=0, datax_stop=2 * N)
    ul2 = treat_left(iy_start=0, datay_stop=2 * N)
    ul = (ul1 + ul2) / 2
    assert (tf.shape(ul).numpy()[1:] == (N, N)).all(), tf.shape(ul)

    ur1 = treat_top(ix_stop=1, datax_start=-2 * N)
    ur2 = treat_right(iy_start=0, datay_stop=2 * N)
    ur = (ur1 + ur2) / 2
    assert (tf.shape(ur).numpy()[1:] == (N, N)).all(), tf.shape(ur)

    ll1 = treat_bottom(ix_start=0, datax_stop=2 * N)
    ll2 = treat_left(iy_stop=1, datay_start=-2 * N)
    ll = (ll1 + ll2) / 2
    assert (tf.shape(ll).numpy()[1:] == (N, N)).all(), tf.shape(ll)

    lr1 = treat_bottom(ix_stop=1, datax_start=-2 * N)
    lr2 = treat_right(iy_stop=1, datay_start=-2 * N)
    lr = (lr1 + lr2) / 2
    assert (tf.shape(lr).numpy()[1:] == (N, N)).all(), tf.shape(lr)

    # Assemble the output.
    # Data format is [channels, rows, columns].

    # 1) Assemble padded top and bottom edges, with corners.
    fulltop = tf.concat([ul, top, ur], axis=2)  # e.g. [[5, 10, 10], [5, 10, 236], [5, 10, 10]] -> [5, 10, 256]
    fullbottom = tf.concat([ll, bottom, lr], axis=2)

    # 2) Assemble middle part, padding left and right.
    widened = tf.concat([left, interior, right], axis=2)  # e.g. [[5, 236, 10], [5, 236, 236], [5, 236, 10]] -> [5, 236, 256]

    # 3) Assemble the final tensor.
    padded = tf.concat([fulltop, widened, fullbottom], axis=1)  # e.g. [[5, 10, 256], [5, 236, 256], [5, 10, 256]] -> [5, 256, 256]
    return padded
