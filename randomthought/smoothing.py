"""Smoothing of 1D and 2D tensors by convolution with the Friedrichs mollifier.

Not very useful in practice, because the convolution loses the edges.
Extrapolating the data in a sensible way turned out to be rather difficult;
usually iterating this and some extrapolation runs into numerical instability,
and the result is not very good.

We nevertheless provide this to document the project history, and in the hope
that this may turn out to be useful elsewhere.
"""

__all__ = ["smooth_2d",
           "smooth_1d"]

import typing

import numpy as np

import torch

from .padding import pad_quadratic_2d, pad_quadratic_1d


def friedrichs_mollifier(x: np.ndarray, *, eps: float = 0.001) -> np.ndarray:
    """The Friedrichs mollifier function.

    This is a non-analytic, symmetric bump centered on the origin, that smoothly
    decreases from `exp(-1)` at `x = 0` to zero at `|x| = 1`. It is zero for any
    `|x| ≥ 1`.

    The function is C∞ continuous also at the seam at `|x| = 1`, justifying the
    name "mollifier".

    However, note that we do not normalize the value! (A mollifier, properly,
    also has the property that its total mass is 1; or in other words, it can
    be thought of as a probability distribution.)

    `x`: arraylike, rank-1.
    `eps`: For numerical stability: wherever `|x| ≥ 1 - ε`, we return zero.
    """
    with np.errstate(divide="ignore"):  # `np.where` evaluates both branches; the masked-out one may divide by zero
        return np.where(np.abs(x) < 1 - eps, np.exp(-1 / (1 - x**2)), 0.)


def _span(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """`hi - lo`, or 1 where that is zero, for rescaling data into [0, 1] and back.

    Data with no span is constant, and maps to zeros, which smooth to zeros; scaling back by 1 then returns the
    constant, where dividing by the zero span would have returned NaN.
    """
    span = hi - lo
    return torch.where(span > 0, span, torch.ones_like(span))


def smooth_2d(N: int,
              f: typing.Union[np.ndarray, torch.Tensor],
              *,
              padding: str,
              preserve_range: bool = False) -> torch.Tensor:
    """Attempt to denoise function values data on a 2D meshgrid.

    The method is a discrete convolution with the Friedrichs mollifier.
    A continuous version is sometimes used as a differentiation technique:

       Ian Knowles and Robert J. Renka. Methods of numerical differentiation of noisy data.
       Electronic journal of differential equations, Conference 21 (2014), pp. 235-246.

    but we use a simple discrete implementation, and only as a denoising preprocessor.

    `N`: neighborhood size parameter (how many grid spacings on each axis)
    `f`: function values in meshgrid format, with equal x and y spacing

    `padding`: similar to convolution operations, one of:
        "VALID": Operate in the interior only. This chops off `N` points at the edges on each axis.
        "SAME": Preserve data tensor dimensions. Automatically use local extrapolation to estimate
                `f` outside the edges.

    `preserve_range`: Denoising brings the function value closer to its neighborhood average, smoothing
                      out peaks. Thus also global extremal values will be attenuated, causing the data
                      range to contract slightly.

                      This effect becomes large if the same data is denoised in a loop, applying the
                      denoiser several times (at each step, feeding in the previous denoised output).

                      If `preserve_range=True`, we rescale the output to preserve the original global min/max
                      values of `f`. Note that if the noise happens to exaggerate those extrema, this will take
                      the scaling from the exaggerated values, not the real ones (which are in general unknown).
    """
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    f = torch.as_tensor(f)

    offset_X, offset_Y = np.meshgrid(np.arange(-N, N + 1), np.arange(-N, N + 1))  # neighbor offsets (in grid units)
    offset_R = np.sqrt(offset_X**2 + offset_Y**2)  # euclidean
    rmax = np.ceil(np.max(offset_R))  # the grid distance at which we want the mollifier to become zero

    kernel = friedrichs_mollifier(offset_R / rmax)
    kernel = kernel / np.sum(kernel)  # normalize our discrete kernel so it sums to 1 (thus actually making it a discrete mollifier)

    # For best numerical results, remap data into [0, 1] before applying the smoother.
    origmax = torch.max(f)
    origmin = torch.min(f)
    f = (f - origmin) / _span(origmin, origmax)  # [min, max] -> [0, 1]

    if padding.upper() == "SAME":
        # We really need a quality padding, at least linear. Simpler paddings are useless here.
        f = pad_quadratic_2d(N, f)

    kernel = torch.as_tensor(kernel, dtype=f.dtype, device=f.device)
    f = torch.nn.functional.conv2d(f[None, None], kernel[None, None])[0, 0]  # [batch, channels, ny, nx]; "VALID"

    if preserve_range:
        outmax = torch.max(f)
        outmin = torch.min(f)
        f = (f - outmin) / _span(outmin, outmax)  # [ε1, 1 - ε2] -> [0, 1]

    # Undo the temporary scaling:
    f = origmin + _span(origmin, origmax) * f  # [0, 1] -> [min, max]

    return f


def smooth_1d(N: int,
              f: typing.Union[np.ndarray, torch.Tensor],
              *,
              padding: str,
              preserve_range: bool = False) -> torch.Tensor:
    """Like `smooth_2d`, but for 1D `f`."""
    if padding.upper() not in ("VALID", "SAME"):
        raise ValueError(f"Invalid padding '{padding}'; valid choices: 'VALID', 'SAME'")
    f = torch.as_tensor(f)

    offset_X = np.arange(-N, N + 1)  # neighbor offsets (in grid units)
    kernel = friedrichs_mollifier(offset_X / N)
    kernel = kernel / np.sum(kernel)  # normalize our discrete kernel so it sums to 1 (thus actually making it a discrete mollifier)

    # For best numerical results, remap data into [0, 1] before applying the smoother.
    origmax = torch.max(f)
    origmin = torch.min(f)
    f = (f - origmin) / _span(origmin, origmax)  # [min, max] -> [0, 1]

    if padding.upper() == "SAME":
        f = pad_quadratic_1d(N, f)

    kernel = torch.as_tensor(kernel, dtype=f.dtype, device=f.device)
    f = torch.nn.functional.conv1d(f[None, None], kernel[None, None])[0, 0]  # [batch, channels, n]; "VALID"

    if preserve_range:
        outmax = torch.max(f)
        outmin = torch.min(f)
        f = (f - outmin) / _span(outmin, outmax)  # [ε1, 1 - ε2] -> [0, 1]

    # Undo the temporary scaling:
    f = origmin + _span(origmin, origmax) * f  # [0, 1] -> [min, max]

    return f
