"""Numerically approximate the jacobian and hessian of a pixel image.

This module uses the weighted least squares meshfree (WLSQM) method, fitting a local quadratic surrogate model.
The derivatives of the surrogate are then approximations of the derivatives of the original tensor.

The method is a variant of MLS, "moving least squares". The "moving" in the name is an anachronism; a classical
serial CPU implementation would solve the local systems one by one, thus explicitly "moving" the neighborhood.

This method produces approximations for the denoised function value, the jacobian, and the hessian in one go,
by solving local 6×6 linear equation systems.

This is basically a technique demo; this can be GPU-accelerated, so we can use it to evaluate the spatial
derivatives in the PDE residual in a physically informed loss for up to 2nd order PDEs.

A potential issue is that the VAE output might contain some noise, so to be safe, we need a method that can handle noisy input.

The algorithm here (`prepare`, then `solve`) is fully autodifferentiable, so that you can differentiate the
spatial jacobian and hessian with regard to e.g. neural network parameters (if a neural network produced the
input bitmap image), but how useful that is depends on exactly how your parameters affect the pixels. This is
an area that needs to be explored more fully.

In the interior of the image, every pixel uses the same stencil, so there the whole computation is a linear,
translation-invariant filter: a weighted 2D Savitzky–Golay filter (Savitzky & Golay, 1964). `solve_fast` uses
this, computing the interior by convolution and solving only near the edges.

We need only the very basics here, but we can take some VRAM and computation time saving shortcuts, because
we operate on a cartesian pixel grid. A complete Cython implementation of WLSQM on arbitrary point clouds,
and documentation, can be found at:
    https://github.com/Technologicat/python-wlsqm

The older algorithms, which extrapolate the image past its edges instead of clipping the stencil there, are in
`differentiate_padded`.
"""

__all__ = ["prepare", "solve",  # The recommended algorithm: accurate, fast, uses a lot of VRAM.
           "solve_fast",  # like `solve`, but the interior by convolution: several times faster
           "solve_lu", "solve_lu_custom",  # alternative solve steps
           "multi_to_linear", "linear_to_multi",  # Conversion between meshgrid multi-index and linear index.
           "coeffs_full"]  # for interpreting the output

import gc
import math
import typing

from unpythonic import si_prefix, timer

import numpy as np

import torch

from .xgesv import permutation_from_pivots, solve as lusolve

coeffs_full = {"f": 0, "dx": 1, "dy": 2, "dx2": 3, "dxdy": 4, "dy2": 5}  # for interpreting the output of the solvers


def sizeof_tensor(x: torch.Tensor, *, to_human: bool = True) -> typing.Union[int, str]:
    """[debug utility] Get the size of a `torch.Tensor`, in bytes.

    This is the memory required for storing the actual data values.
    If you need to measure the Python object overhead, use `sys.getsizeof(x)`.

    `to_human`: If `True`, return results as a string with an SI prefix (kB, MB, GB, ...).
                If `False`, return the raw int value in bytes.
    """
    size = x.element_size() * x.nelement()
    if not to_human:
        return size
    return f"{si_prefix(size, precision=3, always_separate=True)}B"


# --------------------------------------------------------------------------------
# Advanced API. Fastest GPU implementation. Best results. Needs most VRAM.
#
# You most likely want just `prepare` and `solve`.

def multi_to_linear(iyix: typing.Union[np.ndarray, torch.Tensor], *, shape: typing.Sequence[int]):
    """[DOF mapper] Convert meshgrid multi-index to linear index.

    We assume C storage order (column index changes fastest).

    `iyix`: rank-2 array or tensor of meshgrid multi-indices, `[[iy0, ix0], [iy1, ix1], ...]`.
            Index offsets are fine, too.
    `shape`: `[ny, nx]`.

    Returns: rank-1 array or tensor (as the input) of linear indices, `[idx0, idx1, ...]`.
             If input was offsets, returns offsets.
    """
    nx = int(shape[1])
    return iyix[:, 0] * nx + iyix[:, 1]

def linear_to_multi(idx: torch.Tensor, *, shape: typing.Sequence[int]):
    """[DOF mapper] Convert linear index to meshgrid multi-index.

    We assume C storage order (column index changes fastest).

    Signed index offsets cannot be recovered uniquely (e.g. for 256×256, should +511 be
    (+1, +255), or (+2, -1)?), so this only works for indices, not index offsets.

    `idx`: rank-1 tensor of linear indices, `[idx0, idx1, ...]`.
    `shape`: `[ny, nx]`.

    Returns: rank-2 tensor of meshgrid multi-indices, `[[iy0, ix0], [iy1, ix1], ...]`.
    """
    nx = int(shape[1])
    return torch.stack([torch.div(idx, nx, rounding_mode="floor"), torch.remainder(idx, nx)], dim=1)


def _half_precision(dtype: torch.dtype) -> torch.dtype:
    """The storage dtype for the coefficient tensor `c` in low-VRAM mode: half the precision of `dtype`."""
    return torch.float32 if dtype == torch.float64 else torch.float16

def _assemble_a(c: torch.Tensor,
                point_to_stencil: torch.Tensor,
                dtype: torch.dtype,
                format: str) -> typing.Union[torch.Tensor, typing.Tuple[torch.Tensor, torch.Tensor]]:
    """[internal helper] Assemble the system matrix.

    The formula is::

      A[n,i,j] = ∑k( c[n,k,i] * c[n,k,j] )

    For the parameters, see `prepare`.

    Returns a tensor of shape [npoints, 6, 6] (format "A"), or the pair `(LU, pivots)` of
    `torch.linalg.lu_factor`, of shapes [npoints, 6, 6] and [npoints, 6] (format "LUp").
    """
    # On a *uniform* meshgrid, it is enough to do the assembly for each stencil once.
    # Here the `c` that comes in has shape [#stencils, #k, #rows].
    #
    # Even for large neighborhood sizes `N`, the number of unique stencils is
    # a couple thousand at most; hence we don't need to save VRAM here.
    #
    # We always use float64 to compute the elements of `A` for optimal accuracy, even if our storage `dtype`
    # happens to be float16. There aren't that many instances even for large stencils, so even at 1:32 speed,
    # this is fine.
    c64 = c.to(torch.float64)
    A = torch.einsum("ski,skj->sij", c64, c64)  # -> [#stencils, #rows, #cols]

    if format == "A":
        # Replicate so that each pixel gets its own copy.
        # `A` doesn't take much VRAM, and it's easy to send this format to the linear system solver.
        return A.to(dtype)[point_to_stencil]  # [#n, #rows, #cols]
    # format == "LUp":
    # Compute the LU decompositions before replicating. `A` is rather small, so we do this at float64 precision.
    # Neither `torch.linalg.lu_factor` nor `lu_solve` has a float16 kernel; `solve_lu_custom` takes those.
    LU, pivots = torch.linalg.lu_factor(A)
    return LU.to(dtype)[point_to_stencil], pivots[point_to_stencil]


def prepare(N: float,
            X: typing.Union[np.ndarray, torch.Tensor],
            Y: typing.Union[np.ndarray, torch.Tensor],
            *,
            p: typing.Union[float, str] = 2.0,
            dtype: torch.dtype = torch.float32,
            format: str = "A",
            low_vram: bool = True,
            low_vram_batch_size: int = 8192,
            print_statistics: bool = False,
            indent: str = ""):
    """Prepare for differentiation on a meshgrid.

    Each pixel is associated with a local quadratic model (in an overlapping patch of pixels).

    This is the recommended algorithm provided in this module. For what to do after `prepare`, see `solve`.

    This function precomputes the surrogate fitting coefficient tensor `c`, and the pixelwise `A` matrices.
    The stencils are built on the CPU, the rest on the device of `X`: pass `X` and `Y` as CUDA tensors to
    run on the GPU.

    NOTE: For large `N` and/or large input image resolution, this can take a lot of VRAM.

    `N`: Neighborhood size parameter (in grid spacings).

         The edges and corners of the input image are handled by clipping the stencil to the data region
         (to use as much data for each pixel as exists within distance `N` on each axis).

         Non-integer values can be useful with float values of `p` (see below). This affects the shape
         of the outer edge of the neighborhood. (E.g., with `p = 2.0`, integer `N` has a 1-pixel protrusion
         along the cardinal directions, although otherwise the stencil is a good approximation of a round shape.
         Using e.g. `N=11.5` instead of `N=11` can avoid this.)

    `X`, `Y`: Data in meshgrid format for x and y coordinates, respectively.

              The shapes of `X` and `Y` must match.

              The grid spacing must be uniform.

              You can control the accuracy and memory use of the distance computations by feeding
              in `X` and `Y` as tensors with the desired dtype.

    `p`: The p for p-norm that is used for deciding whether a grid point in the local [-N, N]²
         box belongs to the stencil.

         Either a float >= 1.0, or the string "inf" (p-infinity norm, keep the whole box).

         Particularly useful is the default `p=2.0`, i.e. Euclidean distance, yielding round neighborhoods.
         This is the most isotropic possible, avoiding directional artifacts when the surrogate fitter is
         used for denoising noisy function data.

    `dtype`: The desired data type for the outputs `A`, `c`, and `scale`.
             Outputs containing indices are int32, except `neighbors`, which is int64.

             The `dtype` parameter effectively sets both the storage and compute dtype of the solution
             that will be used by the `solve` functions (when called with the preparation returned by
             this function).

    `format`: One of "A" or "LUp":
        "A": Format expected by `solve` and `solve_fast`. Recommended.
             The returned `tensors` (see below) are `(A, c, scale, point_to_stencil, stencils, neighbors)`.

        "LUp": Format expected by `solve_lu` and `solve_lu_custom` (which can run also at float16).
             The returned `tensors` (see below) are `(LU, pivots, c, scale, point_to_stencil, stencils, neighbors)`,
             where `LU` and `pivots` are as from `torch.linalg.lu_factor`.

        The returned tensors can be passed to the matching solver, which runs completely on the device.

    `low_vram`: If `True`, perform the following:

                  - Store the coefficient tensor `c` in half precision relative to `dtype`
                    (float16 if `dtype` is float32, and float32 if `dtype` is float64).

                    This makes `A` slightly less precise, but not much, while it halves the VRAM
                    requirements for the largest tensor.

                  - Do not store `neighbors` (the returned `neighbors` will be `None`).

                    This is compatible with the `low_vram` mode of the `solve` functions;
                    the solvers will then compute neighbor indices on-the-fly for each batch
                    of pixels separately, to save VRAM.

    `low_vram_batch_size`: Kept so that calls written for the batched assembly still run; the system matrices
                           are now assembled per stencil, which needs no batching.

    `print_statistics`: If `True`, print on stdout how much memory (usually VRAM) the
                        various tensors used during the preparation process use.

                        This of course only succeeds if there is enough memory to
                        actually allocate those tensors. The idea is to help give
                        a rough intuition of the scaling behavior.

                        This option also prints wall time taken for various stages
                        of preparation.

    `indent`: If `print_statistics=True`, prefix string for messages, usually some number of spaces.
              If `print_statistics=False`, this parameter is ignored.

    As long as `N`, `X` and `Y` remain constant, and the desired `dtype` remains the same,
    the same preparation can be reused.

    The complete return value is `(tensors, stencil)`, where:
      - `tensors` is as explained under the parameter `format`,
      - `stencil` is a rank-2 np-array `[[iy0, ix0], [iy1, ix1], ...]`, containing the multi-index offsets (int)
         of grid points belonging to the stencil in the interior part of the image. This is intended
         mainly for information (e.g. `len(stencil)` gives the number of neighbors used), and for plotting
         an example stencil onto a meshgrid plot. Choose a grid point `[i, j]`, and then::

             idxs = np.array([i, j]) + stencil
             plt.scatter(X[idxs[:, 0], idxs[:, 1]], Y[idxs[:, 0], idxs[:, 1]], c="k", marker="o")
    """
    if N < 1:
        raise ValueError(f"Must specify N ≥ 1, got {N}")
    X = torch.as_tensor(X)
    Y = torch.as_tensor(Y, device=X.device)
    # The image must be at least [2 * N + 1, 2 * N + 1] pixels, to have at least one pixel in the interior, so that our division into regions is applicable.
    for name, tensor in (("X", X), ("Y", Y)):
        if tensor.ndim != 2:
            raise ValueError(f"Expected `{name}` to be a rank-2 tensor; got rank {tensor.ndim}")
        if not (tensor.shape[0] >= 2 * N + 1 and tensor.shape[1] >= 2 * N + 1):
            raise ValueError(f"Expected `{name}` to be at least of size [(2 * N + 1) (2 * N + 1)]; got N = {N} and {list(tensor.shape)}")
    if X.shape != Y.shape:
        raise ValueError(f"Expected `X` and `Y` to have the same shape; got {list(X.shape)} and {list(Y.shape)}")
    if not ((isinstance(p, float) and p >= 1.0) or (isinstance(p, str) and p == "inf")):
        raise ValueError(f"Expected `p` to be either a float >= 1 or the string 'inf'; got {p}")
    if format not in ("A", "LUp"):
        raise ValueError(f"Unknown format '{format}'; known: 'A', 'LUp'.")
    device = X.device

    def intarray(x):
        return np.array(x, dtype=np.int64)

    # Allow fractional radius, but build box for the next integer size.
    radius = N
    N = math.ceil(N)

    if p == "inf":
        # We know that |iy| ≤ N, |ix| ≤ N in the whole box, so we could skip the check,
        # but it's a better contract if the function that is supposed to do checking actually checks.
        def belongs_to_neighborhood(iy, ix):  # infinity norm
            return max(abs(iy), abs(ix)) <= radius
    else:  # isinstance(p, float) and p >= 1.0:
        def belongs_to_neighborhood(iy, ix):  # p-norm, general case
            return (abs(iy)**p + abs(ix)**p)**(1 / p) <= radius

    # --------------------------------------------------------------------------------
    # Topology-specific stencil assembly

    shape = tuple(X.shape)  # assumption: shape(X) == shape(Y) == shape(Z)  (Z not accessible here)
    npoints = shape[0] * shape[1]

    if print_statistics:
        print(f"{indent}Data tensor size: {list(shape)} ({npoints} pixels)")

    with timer() as tim:
        if print_statistics:
            print(f"{indent}Assemble stencils for N = {radius:0.3g}, p = {p if p == 'inf' else f'{p:0.3g}'}...")
        all_multi_to_linear = np.arange(npoints).reshape(shape)  # e.g. [[0, 1, 2], [3, 4, 5], ...]; C storage order assumed

        # Adapt the uniform [2 * N + 1, 2 * N + 1] stencil for each pixel, by clipping it into the data region.
        # Note that clipping to the data region is only needed near edges and corners.
        #
        # To save some VRAM, we store only unique stencils. Because we work on a meshgrid:
        #  1) We can store each unique stencil as a list of linear index *offsets*, taking advantage of the uniform grid topology,
        #  2) When using such as offset format, only relatively few unique stencils appear.
        #
        # To handle edges and corners optimally, using as much of the data as possible, each corner needs a different stencil
        # for each pixel (N² of them), and the remaining part of each row or column (N of them) near an edge needs a different stencil.
        # So in total, we have 1 + 4 * N + 4 * N² unique stencils (where the 1 is for the interior). Crucially, this is independent
        # of the input image resolution.
        #
        # We create a per-pixel indirection tensor, mapping pixel linear index to the index of the appropriate unique stencil.
        #
        # For large stencils (e.g. at `N = 8`, (2 * N + 1)² = 289 points), the indirection saves a lot of VRAM, mainly because
        # we only need to store one copy of the stencil for the interior part, which makes up most of the input image.
        stencils = []  # list of index-offset arrays, of varying length; padded into one tensor below
        point_to_stencil = np.zeros([npoints], dtype=np.int64) - 1  # -1 = uninitialized, to catch bugs
        stencil_first_point = []  # stencil id -> global index of one point that uses it
        def register_stencil(stencil: np.ndarray, for_points: np.ndarray) -> int:  # set up indirection
            stencils.append(stencil)
            stencil_id = len(stencils) - 1
            point_to_stencil[for_points] = stencil_id
            stencil_first_point.append(int(for_points[0]))
            return stencil_id

        # Interior - one stencil for all pixels; this case handles almost all of the image.
        interior_idx = all_multi_to_linear[N:-N, N:-N].reshape(-1)  # linear index of each interior pixel (C storage order)
        interior_stencil = intarray([[iy, ix] for iy in range(-N, N + 1)
                                              for ix in range(-N, N + 1)
                                              if belongs_to_neighborhood(iy, ix)])  # multi-index offsets
        orig_interior_stencil = interior_stencil  # for returning to caller
        if print_statistics:
            print(f"{indent}    Interior (1 stencil, {len(orig_interior_stencil)} points)...")
        interior_stencil = multi_to_linear(interior_stencil, shape=shape)  # corresponding linear index offsets
        register_stencil(interior_stencil, interior_idx)

        # The interior stencil already accounts for the desired shape (p-norm `p`), so each clipped stencil is a cut
        # of it to the data region.
        oy, ox = orig_interior_stencil[:, 0], orig_interior_stencil[:, 1]

        # Edges - one stencil per row or column (N of them each, so typically 8).
        for row in range(N):  # top
            register_stencil(interior_stencil[oy >= -row], all_multi_to_linear[row, N:-N].reshape(-1))
        for row in range(-N, 0):  # bottom
            register_stencil(interior_stencil[oy < -row], all_multi_to_linear[row, N:-N].reshape(-1))
        for col in range(N):  # left
            register_stencil(interior_stencil[ox >= -col], all_multi_to_linear[N:-N, col].reshape(-1))
        for col in range(-N, 0):  # right
            register_stencil(interior_stencil[ox < -col], all_multi_to_linear[N:-N, col].reshape(-1))

        # Corners - one stencil per pixel (N² of them each, so typically 64).
        for rows, ymask in ((range(N), lambda row: oy >= -row),
                            (range(-N, 0), lambda row: oy < -row)):
            for cols, xmask in ((range(N), lambda col: ox >= -col),
                                (range(-N, 0), lambda col: ox < -col)):
                for row in rows:
                    for col in cols:
                        register_stencil(interior_stencil[ymask(row) & xmask(col)],
                                         np.array([all_multi_to_linear[row, col]]))

        assert len(stencils) == 1 + 4 * N + 4 * N**2  # interior, edges, corners
        assert not (point_to_stencil == -1).any()  # every pixel of the input image should now have a stencil associated with it
    if print_statistics:
        print(f"{indent}    Assembled {len(stencils)} stencils in total.")
        print(f"{indent}    Done in {tim.dt:0.6g}s.")

    # Clipped stencils are shorter than the interior one. To store them all in one tensor, we pad each to the length
    # of the interior stencil with the offset 0, which points at the pixel itself, and record which entries are padding.
    # The padding's rows of the coefficient tensor `c` are then zeroed, so that they contribute nothing to `A` or `b`.
    with timer() as tim:
        if print_statistics:
            print(f"{indent}Pad stencils to a common length...")
        K = len(interior_stencil)
        stencils_padded = np.zeros([len(stencils), K], dtype=np.int32)
        mask = np.zeros([len(stencils), K], dtype=bool)
        for s, stencil in enumerate(stencils):
            stencils_padded[s, :len(stencil)] = stencil
            mask[s, :len(stencil)] = True
        stencils = torch.as_tensor(stencils_padded, device=device)
        mask = torch.as_tensor(mask, device=device)
        point_to_stencil = torch.as_tensor(point_to_stencil, dtype=torch.int32, device=device)
        stencil_first_point = torch.as_tensor(stencil_first_point, device=device)
        if print_statistics:
            print(f"{indent}    Memory usage:")
            print(f"{indent}        point_to_stencil: {sizeof_tensor(point_to_stencil)}, {point_to_stencil.dtype}")
            print(f"{indent}        stencils: {sizeof_tensor(stencils)}, {stencils.dtype}")
    if print_statistics:
        print(f"{indent}    Done in {tim.dt:0.6g}s.")

    # Build the distance matrices.
    #
    # First apply derivative scaling for numerical stability: x' := x / xscale  ⇒  d/dx → (1 / xscale) d/dx'.
    #
    # We choose xscale to make magnitudes near 1. Similarly for yscale. We base the scaling on the grid spacing in raw coordinate space,
    # defining the furthest distance in the stencil (along each coordinate axis) in the scaled space as 1.
    #
    # We assume a uniform grid spacing. The choice of `xscale`/`yscale` depends on it, but below, we also do some specializations to a
    # uniform meshgrid that allow us to save gigabytes of VRAM compared to the general case.
    xscale = float(X[0, 1] - X[0, 0]) * N
    yscale = float(Y[1, 0] - Y[0, 0]) * N

    # Linear indices (not offsets!) of neighbors (in stencil) for each pixel; resolution² * (2 * N + 1)² * 8 bytes.
    # The first term is the base linear index of each pixel; the second is the linear index offset of each of its neighbors.
    #
    # `neighbors[n, k]` is the global index of neighbor `k` (local index) of pixel `n` (global index).
    #
    # We need this even on a meshgrid, because we need to look up actual neighbor data values when assembling the load
    # vector `b`. If there is VRAM to keep a full copy, there's no point in recomputing it every time `solve` is called;
    # but if VRAM is low, then it's better to save the memory, and recompute per batch.
    if not low_vram:
        with timer() as tim:
            if print_statistics:
                print(f"{indent}Compute neighbors for each point...")
            neighbors = _neighbors(point_to_stencil, stencils, 0, npoints)
            if print_statistics:
                print(f"{indent}    Memory usage:")
                print(f"{indent}        neighbors: {sizeof_tensor(neighbors)}, {neighbors.dtype}")  # Spoiler: this tensor is moderately large (can be a few hundred MB).
        if print_statistics:
            print(f"{indent}    Done in {tim.dt:0.6g}s.")
    else:
        neighbors = None

    # Specifically on a meshgrid, the signed distances depend only on the stencil, not on the pixel:
    #   `dx[stencil_id, k]`: signed x distance of neighbor `k` (local index) in stencil `stencil_id`. Similarly for `dy[stencil_id, k]`.
    # This saves a couple hundred MB of VRAM compared to computing them per pixel.
    with timer() as tim:
        if print_statistics:
            print(f"{indent}Compute signed distances in each stencil...")
        Xf = X.reshape(-1)
        Yf = Y.reshape(-1)
        ps_neighbors = stencil_first_point.unsqueeze(-1) + stencils  # neighbor global indices for each stencil
        dx = Xf[ps_neighbors] - Xf[stencil_first_point].unsqueeze(-1)  # signed x distances in each stencil
        dy = Yf[ps_neighbors] - Yf[stencil_first_point].unsqueeze(-1)
        if print_statistics:
            print(f"{indent}    Memory usage:")
            print(f"{indent}        dx: {sizeof_tensor(dx)}, {dx.dtype}")
            print(f"{indent}        dy: {sizeof_tensor(dy)}, {dy.dtype}")
    if print_statistics:
        print(f"{indent}    Done in {tim.dt:0.6g}s.")

    # Finally, the surrogate fitting coefficient tensor is the following `c`.
    #
    # Specifically on a *uniform* meshgrid, it is enough to store `c[stencil_id, k, i]`, as it only depends on the distances `dx` and `dy`.
    # This can save a gigabyte of VRAM, compared to storing it per pixel as general topologies need.
    #
    # Note, however, that we will then have to indirect from pixel global index `n` to `stencil_id` when assembling the equations.
    with timer() as tim:
        if print_statistics:
            print(f"{indent}Assemble coefficient tensor...")
        c = _cnki(dx / xscale, dy / yscale, mask,  # LHS: offsets in scaled space
                  storage_dtype=_half_precision(dtype) if low_vram else dtype)
        del dx
        del dy
        gc.collect()

        # Scaling factors to undo the derivative scaling,  d/dx' → d/dx.  `solve` needs this to postprocess its results.
        scale = torch.tensor([1.0, xscale, yscale, xscale**2, xscale * yscale, yscale**2], dtype=dtype, device=device)

        if print_statistics:
            print(f"{indent}    Memory usage:")
            print(f"{indent}        c: {sizeof_tensor(c)}, {c.dtype}")
            print(f"{indent}        scale: {sizeof_tensor(scale)}, {scale.dtype}")
    if print_statistics:
        print(f"{indent}    Done in {tim.dt:0.6g}s.")

    # The `A` matrices can be preassembled. They must be stored per-pixel (for easy use with linear system solver), but the size is only 6×6,
    # so at float32, we need 36 * 4 bytes * resolution² = 144 * resolution², which is only 38 MB at 512×512, and at 1024×1024, only 151 MB.
    with timer() as tim:
        if print_statistics:
            print(f"{indent}Assemble system matrix ({c.shape[0]} instances)...")  # (there are #stencils instances)
        assembled = _assemble_a(c, point_to_stencil, dtype, format)
        if print_statistics:
            print(f"{indent}    Memory usage:")
            if format == "A":
                print(f"{indent}        A: {sizeof_tensor(assembled)}, {assembled.dtype}")
            else:
                print(f"{indent}        LU: {sizeof_tensor(assembled[0])}, {assembled[0].dtype}")
                print(f"{indent}        pivots: {sizeof_tensor(assembled[1])}, {assembled[1].dtype}")
    if print_statistics:
        print(f"{indent}    Done in {tim.dt:0.6g}s.")

    if format == "A":
        return (assembled, c, scale, point_to_stencil, stencils, neighbors), orig_interior_stencil
    LU, pivots = assembled
    return (LU, pivots, c, scale, point_to_stencil, stencils, neighbors), orig_interior_stencil


def _cnki(dx: torch.Tensor, dy: torch.Tensor, mask: torch.Tensor, *, storage_dtype: torch.dtype) -> torch.Tensor:
    """[internal helper] Compute the quadratic surrogate fitting coefficient tensor `c[s, k, i]`.

    `dx`, `dy`: rank-2 tensors, `[#stencils, #k]`: signed x and y distance, in scaled space, from the center of
                stencil `s` to its neighbor `k`.
    `mask`: rank-2 bool tensor, `[#stencils, #k]`: `False` for padding entries, whose rows of `c` are zeroed.
    `storage_dtype`: dtype of the result. The terms are computed at the precision of `dx` and `dy`, and only then
                     cast, which is better for the accuracy of the second-order terms.

    Returns: rank-3 tensor `c[s, k, i]`, where `i` is the component of the surrogate fit `(f, dx, dy, dx2, dxdy, dy2)`.
    """
    c = torch.stack([torch.ones_like(dx), dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2], dim=-1)
    c = c * mask.unsqueeze(-1).to(c.dtype)
    return c.to(storage_dtype)


def _neighbors(point_to_stencil: torch.Tensor, stencils: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """[internal helper] Global indices of the stencil neighbors of pixels `start ... stop - 1`: `[#batch, #k]`."""
    idx = torch.arange(start, stop, device=stencils.device)
    return idx.unsqueeze(-1) + stencils[point_to_stencil[start:stop]]


def _assemble_b(c: torch.Tensor,
                point_to_stencil: torch.Tensor,
                stencils: torch.Tensor,
                neighbors: typing.Optional[torch.Tensor],
                z: torch.Tensor,
                low_vram: bool,
                low_vram_batch_size: int) -> torch.Tensor:
    """[internal helper] Assemble the load vector.

    The formula is::

      b[n,i] = ∑k( z[neighbors[n,k]] * c[n,k,i] )

    For the parameters, see `solve`, except:

    `z`: *Linearized* (rank-1, linear numbering of DOFs) representation of the original `z` data.

         `solve` does this reshaping automatically, so this is mainly important for
         debugging and unit-testing of `_assemble_b` itself.

    Returns a tensor of shape [npoints, 6], containing the pixelwise loads.
    """
    npoints = z.shape[0]
    # `b` is assembled in the dtype of the data `z`, though `A` is assembled in float64: this runs at each solve, not
    # just once at preparation, so the extra VRAM and time would be paid every time.
    def assemble(start: int, stop: int, neighbors_batch: torch.Tensor) -> torch.Tensor:
        zgnk = z[neighbors_batch]  # [#batch, #k]: data value at neighbor `k` (local numbering) of pixel `n` (global numbering)
        cb = c[point_to_stencil[start:stop]].to(z.dtype)  # [#stencils, #k, #rows] -> [#batch, #k, #rows]
        return torch.einsum("nk,nki->ni", zgnk, cb)  # -> [#batch, #rows]

    if not low_vram:  # `neighbors` is precomputed. No batching.
        assert neighbors is not None
        return assemble(0, npoints, neighbors)
    # In low VRAM mode, we assemble `b` in batches (over the pixels), computing `neighbors` on the fly.
    assert neighbors is None
    batch_size = min(npoints, low_vram_batch_size)
    return torch.cat([assemble(start, min(start + batch_size, npoints),
                               _neighbors(point_to_stencil, stencils, start, min(start + batch_size, npoints)))
                      for start in range(0, npoints, batch_size)])


def _normalize(z: torch.Tensor, dtype: torch.dtype) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """[internal helper] Cast `z` to `dtype`, linearize it, and scale it into [-1, 1].

    Returns `(z, zmax)`. All-zero data is left as is, with `zmax = 1`, where dividing by its zero maximum would
    have made every result NaN.
    """
    z = z.to(dtype).reshape(-1)
    zmax = torch.max(torch.abs(z))
    zmax = torch.where(zmax > 0, zmax, torch.ones_like(zmax))
    return z / zmax, zmax

def _postprocess(sol: torch.Tensor, scale: torch.Tensor, zmax: torch.Tensor, shape: typing.Sequence[int]) -> torch.Tensor:
    """[internal helper] Undo the scalings of `prepare` and `_normalize`; reshape `[#n, #rows]` to `[#rows, ny, nx]`."""
    sol = sol / scale  # return derivatives from scaled x, y (as set up by `prepare`) to raw x, y
    sol = zmax * sol  # return from scaled z to raw z
    return sol.T.reshape(sol.shape[1], shape[0], shape[1])


def solve(a: torch.Tensor,
          c: torch.Tensor,
          scale: torch.Tensor,
          point_to_stencil: torch.Tensor,
          stencils: torch.Tensor,
          neighbors: typing.Optional[torch.Tensor],
          z: typing.Union[np.ndarray, torch.Tensor],
          low_vram: bool = True,
          low_vram_batch_size: int = 8192) -> torch.Tensor:
    """[kernel] Assemble and solve system that was prepared using `prepare`.

    Each pixel is associated with a local quadratic model (in an overlapping patch of pixels).

    This uses `torch.linalg.solve`, and is the recommended algorithm.

    `a`, `c`, `scale`, `point_to_stencil`, `stencils`, `neighbors`: Outputs from `prepare` with `format="A"`, which see.
    `z`: function value data in 2D meshgrid format.

         For computations, `z` is automatically cast into the proper dtype, and moved to the device of `a`.

    `low_vram`: If `True`, attempt to save VRAM by batching the load vector assembly process
                over the pixels.

    `low_vram_batch_size`: If `low_vram=True`, this is the batch size for assembling the load vector.
                           Decrease this to trade off speed for lower VRAM usage.

                           If `low_vram=False`, this parameter is ignored.

    This function runs completely on the device of its inputs, and is differentiable w.r.t. `z`, so it can be used
    e.g. inside a loss function for a neural network that predicts `z` (if such a loss function
    happens to need the spatial derivatives of `z`, as estimated from image data).

    Return value is a rank-3 tensor of shape `[channels, ny, nx]`, where `channels` are
    f, dx, dy, dx2, dxdy, dy2, in that order.
    """
    z = torch.as_tensor(z, device=a.device)
    shape = z.shape
    z, zmax = _normalize(z, a.dtype)
    b = _assemble_b(c, point_to_stencil, stencils, neighbors, z, low_vram, low_vram_batch_size)  # -> [#n, #rows]
    sol = torch.linalg.solve(a, b)  # -> [#n, #rows]  (one RHS for each LHS matrix)
    return _postprocess(sol, scale, zmax, shape)


def solve_lu(lu: torch.Tensor,
             pivots: torch.Tensor,
             c: torch.Tensor,
             scale: torch.Tensor,
             point_to_stencil: torch.Tensor,
             stencils: torch.Tensor,
             neighbors: typing.Optional[torch.Tensor],
             z: typing.Union[np.ndarray, torch.Tensor],
             low_vram: bool = True,
             low_vram_batch_size: int = 8192) -> torch.Tensor:
    """[kernel] Assemble and solve system that was prepared using `prepare`.

    Like `solve`, which see, but with the LU decompositions precomputed by `prepare`, using `torch.linalg.lu_solve`.

    `lu`, `pivots`, `c`, `scale`, `point_to_stencil`, `stencils`, `neighbors`: Outputs from `prepare` with
    `format="LUp"`, which see.
    """
    z = torch.as_tensor(z, device=lu.device)
    shape = z.shape
    z, zmax = _normalize(z, lu.dtype)
    b = _assemble_b(c, point_to_stencil, stencils, neighbors, z, low_vram, low_vram_batch_size)  # -> [#n, #rows]
    sol = torch.linalg.lu_solve(lu, pivots, b.unsqueeze(-1)).squeeze(-1)  # [#n, #rows, 1] -> [#n, #rows]
    return _postprocess(sol, scale, zmax, shape)


def solve_lu_custom(lu: torch.Tensor,
                    pivots: torch.Tensor,
                    c: torch.Tensor,
                    scale: torch.Tensor,
                    point_to_stencil: torch.Tensor,
                    stencils: torch.Tensor,
                    neighbors: typing.Optional[torch.Tensor],
                    z: typing.Union[np.ndarray, torch.Tensor],
                    low_vram: bool = True,
                    low_vram_batch_size: int = 8192) -> torch.Tensor:
    """[kernel] Assemble and solve system that was prepared using `prepare`.

    Like `solve_lu`, which see, but using the custom LU solver kernel of `xgesv`, which can run also at float16
    and bfloat16, for which PyTorch has no LU kernel. Generally that is not very useful: this problem tends to
    need float32 for acceptable accuracy.

    `lu`, `pivots`, `c`, `scale`, `point_to_stencil`, `stencils`, `neighbors`: Outputs from `prepare` with
    `format="LUp"`, which see. To run at float16, cast `lu`, `c` and `scale` to float16.
    """
    z = torch.as_tensor(z, device=lu.device)
    shape = z.shape
    z, zmax = _normalize(z, lu.dtype)
    b = _assemble_b(c, point_to_stencil, stencils, neighbors, z, low_vram, low_vram_batch_size)  # -> [#n, #rows]
    sol = lusolve(lu, permutation_from_pivots(pivots), b)  # -> [#n, #rows]
    return _postprocess(sol, scale, zmax, shape)


def _correlate_valid(z: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    """[internal helper] Correlate `z` [ny, nx] with each of `kernels` [C, k, k]; only the valid part: [C, ny - k + 1, nx - k + 1].

    By FFT, so the cost does not grow with the kernel size.
    """
    # Not `conv2d`: the derivative kernels sum to zero, so their result is a cancellation, and in float32 on an
    # NVIDIA GPU cuDNN runs a convolution in TF32 by default, with a 10-bit mantissa. Measured at 512², N = 8.5: an
    # interior error of 0.25 in the second derivatives, against 3e-4 without TF32. In float64, cuDNN took 12-45 ms
    # on a laptop 4090 where this takes 1-4 ms.
    #
    # Correlation is convolution with the flipped kernel. The FFT convolution is circular, which corrupts only the
    # first `k - 1` rows and columns of the full result, and those are exactly the ones outside the valid part.
    ny, nx = z.shape
    k = kernels.shape[-1]
    full = torch.fft.irfft2(torch.fft.rfft2(z) * torch.fft.rfft2(kernels.flip(-1, -2), s=(ny, nx)), s=(ny, nx))
    return full[:, k - 1:, k - 1:]


def solve_fast(a: torch.Tensor,
               c: torch.Tensor,
               scale: torch.Tensor,
               point_to_stencil: torch.Tensor,
               stencils: torch.Tensor,
               neighbors: typing.Optional[torch.Tensor],
               z: typing.Union[np.ndarray, torch.Tensor],
               low_vram: bool = True,
               low_vram_batch_size: int = 8192) -> torch.Tensor:
    """[kernel] Like `solve`, which see, but computing the interior of the image by convolution.

    Takes the same inputs as `solve`, from `prepare` with `format="A"`, and returns the same result, up to
    rounding: the interior is computed in float64, and only then cast to the dtype of `a`.

    In the interior, every pixel uses the same stencil, so the solution there is the same linear combination of
    the neighbors' data values at every pixel: a correlation with one kernel per output channel, which is a
    weighted 2D Savitzky–Golay filter. Only the pixels within `N` of an edge, whose stencils are clipped, are
    solved one by one. The larger the image relative to `N`, the larger the saving.

    `neighbors`, `low_vram` and `low_vram_batch_size` concern only the edge pixels, and are accepted for symmetry
    with `solve`; the edge pixels are few enough to assemble in one go.
    """
    z = torch.as_tensor(z, device=a.device)
    shape = z.shape
    ny, nx = shape
    z, zmax = _normalize(z, a.dtype)

    # Stencil 0 is the interior stencil, by construction in `prepare`; the first interior pixel is at row and
    # column `N`, which recovers `N` from the preparation alone.
    is_interior = point_to_stencil == 0
    N = int(torch.nonzero(is_interior)[0, 0]) // nx

    # The interior filter: for the data values `zk` of the stencil, the solution is `A⁻¹ cᵀ zk`, so the rows of
    # `W = A⁻¹ cᵀ` are the kernels, one per output channel. `A` is assembled from `c` as `_assemble_a` does.
    c0 = c[0].to(torch.float64)  # [#k, #rows]; the interior stencil has no padding
    W = torch.linalg.solve(c0.T @ c0, c0.T)  # [#rows, #k]

    # Lay each kernel out on the (2N + 1)² box. A linear offset `off = iy * nx + ix`, with `|ix| ≤ N` and
    # `nx ≥ 2N + 1`, decodes uniquely: `0 ≤ ix + N < nx`, so `iy` is the floor of `(off + N) / nx`.
    offsets = stencils[0]
    iy = torch.div(offsets + N, nx, rounding_mode="floor")
    ix = offsets - iy * nx
    kernels = torch.zeros(W.shape[0], 2 * N + 1, 2 * N + 1, dtype=torch.float64, device=a.device)
    kernels[:, iy + N, ix + N] = W
    interior = _correlate_valid(z.to(torch.float64).reshape(ny, nx), kernels).to(a.dtype)  # [#rows, ny - 2N, nx - 2N]

    # The edge pixels, solved as `solve` does.
    edge_idx = torch.nonzero(~is_interior)[:, 0]
    edge_neighbors = edge_idx.unsqueeze(-1) + stencils[point_to_stencil[edge_idx]]  # [#edge, #k]
    b = torch.einsum("nk,nki->ni", z[edge_neighbors], c[point_to_stencil[edge_idx]].to(z.dtype))
    edge_sol = torch.linalg.solve(a[edge_idx], b)  # [#edge, #rows]

    # Assemble the two, out of place so that autograd can follow.
    sol = torch.zeros(ny * nx, W.shape[0], dtype=a.dtype, device=a.device)
    interior_idx = torch.nonzero(is_interior)[:, 0]  # in C order, as the rows of the interior block are
    sol = sol.index_put((interior_idx,), interior.reshape(W.shape[0], -1).T)
    sol = sol.index_put((edge_idx,), edge_sol)
    return _postprocess(sol, scale, zmax, shape)
