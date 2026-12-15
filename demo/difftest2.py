"""Example of autodiff through a derivative field of a pixel image computed using WLSQM.

WLSQM produces the *spatial* jacobian and hessian of a pixel image, as well as the least-squares
fitted function values. The output is `[f, dx, dy, dx2, dxdy, dy2]`.

Autodiff can then produce the jacobian *of the WLSQM results* w.r.t. the *parameters*:
`d/da [f, dx, dy, dx2, dxdy, dy2]`.

This allows computing things like the derivative of a PDE residual w.r.t. neural network parameters,
allowing optimization against a physics-based loss.

For example, to use WLSQM plus a neural network as an AI solver for the 2D Poisson equation
in the unit square::

    d²z/dx² + d²z/dy² = f,  Ω = (0, 1)²

we can let a neural network produce candidate pixel images `z`. In the loss function, we then include
the physics loss term `λ ∑_pixels [dx2 + dy2 - load]²`, where `λ > 0` is a penalty parameter.

In the training process, autodiff against this loss computes `d/da [λ ∑_pixels [dx2 + dy2 - load]²]`,
which allows the optimizer to find neural network coefficients `a` that produce only pixel images that
fulfill the Poisson equation (in the mean squared error sense). Using various different load functions
in the training data then allows the neural network to learn to approximate the Laplace operator.

(Of course, to solve a boundary value problem, one must also enforce boundary conditions;
we gloss over this detail here. Note that WLSQM isn't very accurate near the edges anyway.)

There are other interesting applications, too. For example, we can specialize a VAE generative model
to produce only images that fulfill a given PDE. This *should* yield better AI outputs with less
training data, due to the physics-informed loss function - we are feeding in /a priori/ information
about the physics that guides the model toward generating the kind of outputs we want.

However, both those applications are beyond the scope here; this script is only a very basic
demonstration of the autodifferentiability of the WLSQM solver.

To run, issue the following command at the top-level directory of the project::

    python -m demo.difftest2
"""

from unpythonic import timer

import numpy as np
import torch

from randomthought.differentiate import prepare, solve_lu as solve, coeffs_full
# from randomthought import smoothing


def main():
    # --------------------------------------------------------------------------------
    # Parameters

    # Input image resolution (in pixels per axis; the image is square).
    resolution = 128

    # WLSQM stencil parameters. See `difftest.py`.
    N, p = 3.5, 2.0

    # Batch size is *pixels* per batch.
    #
    # NOTE: If you want the per-pixel jacobian (`torch.autograd.functional.jacobian`, not just the gradient of the
    # sum over the pixels), then autodiff is *very* VRAM hungry. On a 6 GB card, with TensorFlow, the largest that
    # worked was `resolution = 64` with `batch_size = 32`.
    #
    # The forward pass doesn't use that much memory, and neither does the gradient of the sum over the pixels
    # (which is what one would use in a loss function anyway).
    #
    batch_size = 2048  # 8192

    # Used for both storage and compute of the solution.
    # Note most GPUs will run at 1:32 speed at float64, but the accuracy is much better.
    solution_dtype = torch.float32

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------------------------------------

    xx = np.linspace(0, 1, resolution)
    yy = xx
    X, Y = np.meshgrid(xx, yy)

    print("Setup...")
    # For improved accuracy, we can `prepare` using `float64` coordinate data regardless of the solution `dtype`.
    preps, stencil = prepare(N, torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device), p=p,
                             dtype=solution_dtype,  # compute and storage of the solution
                             format="LUp",
                             low_vram=True, low_vram_batch_size=batch_size,
                             print_statistics=True, indent=" " * 4)

    # DEBUG
    def print_stencil(stencil):  # [[y0, x0], ...]
        miny = np.min(stencil[:, 0])
        maxy = np.max(stencil[:, 0])
        minx = np.min(stencil[:, 1])
        maxx = np.max(stencil[:, 1])
        stencil += np.array([-miny, -minx])
        mask = np.zeros([maxy - miny + 1, maxx - minx + 1], dtype=int)
        for y, x in stencil:
            mask[y, x] = 1
        for row in mask:
            for element in row:
                print("X" if element else " ", end="")
            print()
    print(f"Stencil shape (N = {N:0.3g}, p = {p:0.3g}):")
    print_stencil(stencil)

    print("Spatial jacobian and hessian via WLSQM (with autograd enabled)...")
    # a = torch.tensor(1.0, dtype=solution_dtype, device=device, requires_grad=True)  # simple scalar parameter for demonstration
    a = torch.ones(X.shape, dtype=solution_dtype, device=device, requires_grad=True)
    def fit_surrogate(Z):
        # `dZ` = *spatial* jacobian and hessian of pixel image, via WLSQM: [f, dx, dy, dx2, dxdy, dy2]
        dZ = solve(*preps, Z, low_vram=True, low_vram_batch_size=batch_size)
        if Z.dtype == torch.float64:
            return dZ  # fitted f, original 1st and 2nd derivatives. For noise-free data at float64, this is ok.
        # Refitting helps output accuracy at float32.
        ddx = solve(*preps, dZ[1], low_vram=True, low_vram_batch_size=batch_size)
        ddy = solve(*preps, dZ[2], low_vram=True, low_vram_batch_size=batch_size)
        # return torch.stack([dZ[0], dZ[1], dZ[2], ddx[1], 0.5 * (ddx[2] + ddy[1]), ddy[2]])  # fitted f, original 1st derivatives, refitted 2nd derivatives
        return torch.stack([dZ[0], ddx[0], ddy[0], ddx[1], 0.5 * (ddx[2] + ddy[1]), ddy[2]])  # fitted f, refitted 1st and 2nd derivatives

    with timer() as tim:
        # Here we must cast the coordinate data to the solution dtype,
        # because we will use them in the expression for `Z`.
        X = torch.as_tensor(X, dtype=solution_dtype, device=device)
        Y = torch.as_tensor(Y, dtype=solution_dtype, device=device)
        # This is where we set up the actual `Z` data (which depends on the demo parameter `a`).
        #
        # Z = torch.sin(a * X) * torch.cos(Y)
        Z = a * X**2 + Y

        # TODO: Real NN application considerations:
        #  - Masking - there may be obstacles in the pixel image that are outside PDE domain (so in those parts the residual doesn't matter).
        #  - Regularize the CVAE by using the "consistently regularized VAE" training approach, using snapshots from nearby time instants as the augmented data.
        #    This should regularize the latent space layout so that a small Δt corresponds to a small hop in the latent space.

        # TODO: In a real NN application, we would here concatenate the pixels from several images
        # (from the same minibatch) and their `preps` appropriately. Basically, concatenate all of
        # the tensors on axis 0 (the batch axis), except leave `stencils` and `neighbors` alone.
        # See `prepare`.
        #
        # Another, maybe easier, way would be to WLSQM one minibatch member at a time, and stack
        # the results (e.g. the laplacian here).
        #
        # For the first approach, we need to slightly modify the `solve` routines; they need to accept
        # flattened `z`, too. Then they become agnostic as to which minibatch member each pixel comes from.
        # Concatenating the `point_to_stencil` tensors sets up the correct stencils (since all images in
        # a minibatch are the same size, we can reuse the same stencils for each).
        dZ = fit_surrogate(Z)

        # out = dZ[0]  # or whatever you need to keep from `dZ`, for example...
        out = (dZ[3] + dZ[5])**2  # ...the spatial laplacian of the data, squared
        # out = smoothing.smooth_2d(int(np.ceil(N)), out, padding="VALID")
    print(f"    Done in {tim.dt:0.6g}s.")

    print("Autodiff w.r.t. parameters...")
    with timer() as tim:
        # For a scalar field `thing`, size [resolution, resolution]:
        #   `torch.autograd.functional.jacobian`: d/da[thing] *pixelwise, for each pixel* -> field, [resolution, resolution]
        #   `thing.sum().backward()`, then `a.grad`: ∑_pixels [d/da[thing]]                  -> scalar result
        # https://pytorch.org/docs/stable/autograd.html
        #
        # NOTE: For the polynomial example, with a *scalar* `a`, the result should be 8 per pixel, up to the accuracy of WLSQM:
        #   d/da[@a=1.0] [∇²(a X² + Y)]² = d/da[@a=1.0] [2 a]² = d/da[@a=1.0] [4 a²] = [8 a][@a=1.0] = 8
        out.sum().backward()
        doutda = a.grad  # ∑_pixels [d(out)/da]
        # If we have just one scalar parameter `a`, then we should divide by the number of pixels.
        # doutda /= resolution**2  # normalize result for scalar `a`
        #
        # With one `a` for each pixel, as here, the pixels are *not* independent: WLSQM couples each pixel to the
        # neighbors in its stencil, so `a[q]` affects the laplacian at every pixel `p` whose stencil reaches `q`.
        # Writing `L` for the linear map from `Z` to the laplacian, and with `lap = 2` for this `Z`, the gradient is
        #   d/da[q] ∑_p lap[p]² = ∑_p 2 lap[p] L[p, q] X[q]² = 4 X[q]² ∑_p L[p, q]
        # In the interior, `L` is translation-invariant, so its column sums equal the sum of its kernel, which is zero
        # for a derivative operator: the interior gradient is zero. Summed over all `q`, these per-pixel gradients
        # give back the derivative for a scalar `a`, so their average over the image is still 8.
        doutda = doutda.cpu().numpy()
        print(f"    Average per-pixel value is {np.mean(doutda):0.6g}")
    print(f"    Done in {tim.dt:0.6g}s.")

    # print("Convert results to NumPy...")
    # with timer() as tim:
    #     doutda = doutda.numpy()
    # print(f"    Done in {tim.dt:0.6g}s.")
    # print(ddZda * (np.abs(ddZda) > 1e-4))

    import matplotlib.pyplot as plt
    # r = int(np.ceil(N))  # edge cut safety factor
    # dZ = dZ[:, r:-r, r:-r]  # not very accurate near the edges, so cut them away.
    idx_to_name = list(coeffs_full.keys())  # list({v: k for k, v in coeffs_full.items()}.values())
    X, Y = X.cpu().numpy(), Y.cpu().numpy()
    dZ = dZ.detach().cpu()
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    for j in range(6):
        row, col = divmod(j, 3)
        ax = axs[row, col]
        theplot = ax.pcolormesh(X, Y, dZ[j].numpy())
        # theplot = ax.imshow(dZ[j].numpy(), origin="lower")
        fig.colorbar(theplot, ax=ax)
        ax.set_aspect("equal")
        ax.set_title(idx_to_name[j])
    # theplot = axs[2, 0].imshow(ddx[1].numpy(), origin="lower")
    # fig.colorbar(theplot, ax=axs[2, 0])
    # axs[2, 0].set_title("dx2 (refit)")
    # theplot = axs[2, 1].imshow(0.5 * (ddx[2] + ddy[1]).numpy(), origin="lower")
    # fig.colorbar(theplot, ax=axs[2, 1])
    # axs[2, 1].set_title("dxdy (refit)")
    # theplot = axs[2, 2].imshow(ddy[2].numpy(), origin="lower")
    # fig.colorbar(theplot, ax=axs[2, 2])
    # axs[2, 2].set_title("dy2 (refit)")

    # # Alternative plotting
    # def determine_value_range(Zs):
    #     """Produce a matching, symmetric value range for a colorbar, given several fields Z."""
    #     vs = []
    #     for Z in Zs:
    #         L, U = np.min(Z), np.max(Z)
    #         v = max(abs(L), abs(U))
    #         vs.append(v)
    #     return max(vs)
    # def plot_one(ax, X, Y, Z, *, title, refZs=None):
    #     if refZs is None:
    #         refZs = [Z]
    #     v = determine_value_range(refZs)
    #     theplot = ax.pcolormesh(X, Y, Z, vmin=-v, vmax=v, cmap="RdBu_r")
    #     fig.colorbar(theplot, ax=ax)
    #     ax.set_aspect("equal")
    #     ax.set_title(title)
    # for j in range(6):
    #     row, col = divmod(j, 3)
    #     ax = axs[row, col]
    #     plot_one(ax, X, Y, dZ[j].numpy(), title=idx_to_name[j])

    # Zero in the interior, as explained above, so all of the average of 8 comes from the pixels within reach of the
    # edges, where the clipped stencils break the translation invariance, and where the values are large. Hence the
    # signed log scale.
    #
    # TODO: The gradient is dominated by the pixels near the edges, and those cannot simply be masked away: an
    # operator for an initial-boundary value problem must also learn to honor the boundary conditions, which matter
    # as much as the interior. In finite differences, the boundary values must be constructed to match the BCs,
    # which for some problems (e.g. with traction BCs) is much harder than in FEM. How to build the BCs into a
    # WLSQM-based loss is open.
    plt.figure(2)
    # plt.imshow(doutda[r:-r, r:-r], origin="lower")
    plt.imshow(np.copysign(np.log10(1.0 + np.abs(doutda)), doutda), origin="lower", cmap="RdBu_r")
    plt.colorbar()
    # The interior mean should be zero. `fit_surrogate` composes two solves, so its laplacian reaches 2⌈N⌉ pixels;
    # a margin of 2⌈N⌉ + 2 measured zero to 2e-9 in float64, where 2⌈N⌉ did not.
    r = 2 * int(np.ceil(N)) + 2
    print(f"    Interior mean, beyond {r} pixels from the edges (should be zero): {np.mean(doutda[r:-r, r:-r]):0.6g}")

    plt.show()


if __name__ == '__main__':
    main()
