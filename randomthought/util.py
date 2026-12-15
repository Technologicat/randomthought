"""Various small utilities."""

__all__ = ["eval_mode",
           "preprocess_images",
           "compute_squared_l2_error",
           "sorted_by_l2_error",
           "batched",
           "delete_directory_recursively",
           "create_directory",
           "clear_and_create_directory"]

from contextlib import contextmanager
from functools import wraps
import os
import pathlib
import typing

import numpy as np

import torch

# --------------------------------------------------------------------------------

@contextmanager
def eval_mode(module: torch.nn.Module):
    """Context manager: put `module` in inference mode, and restore its previous mode on exit.

    Usage::

        with eval_mode(model):
            ...  # dropout is off here
    """
    was_training = module.training
    module.eval()
    try:
        yield module
    finally:
        module.train(was_training)

# --------------------------------------------------------------------------------

def preprocess_images(images, digit_size=28, channels=1, discrete=False):
    """Preprocess square images, 8 bits per channel, for use with the CVAE.

    Reshape to `(?, channels, digit_size, digit_size)`, PyTorch's NCHW layout.

    Scale each channel to [0, 1], by dividing by 255.

    If `discrete=True`, binarize to {0, 1} to make compatible with a discrete Bernoulli
    observation model. Otherwise keep as continuous, compatible with a continuous
    Bernoulli observation model.

    Return as a `float32` array.
    """
    images = np.asarray(images).reshape((images.shape[0], channels, digit_size, digit_size)) / 255.
    if discrete:
        images = np.where(images > .5, 1.0, 0.0)
    return images.astype("float32")

# --------------------------------------------------------------------------------

def compute_squared_l2_error(x: torch.Tensor, xhat: torch.Tensor) -> torch.Tensor:
    """Compute (‖xhat - x‖_l2)**2. Convenience function.

    `x`, `xhat`: tensor of shape `[N, c, ny, nx]`

    Returns a tensor of shape `[N]`, the squared l2 error for each sample in `x`.
    """
    return torch.sum((x - xhat)**2, dim=[1, 2, 3])

def sorted_by_l2_error(x: torch.Tensor, xhat: torch.Tensor, *,
                       reverse: bool = False):
    """Given inputs `x` and corresponding predictions `xhat`, sort by l2 error.

    `x`, `xhat`: tensor of shape [N, c, ny, nx]
    `reverse`: If `True`, sort in descending order.
               If `False` (default), sort in ascending order.

    Returns `(e2s, ks)`, where:
      `e2s`: rank-1 `np.array`, length `N`; (‖xhat - x‖_l2)**2 for each sample in `x`.
      `ks`: rank-1 `np.array`, length `N`; indices that sort `e2s`, as in `np.argsort`.
    """
    e2s = compute_squared_l2_error(x, xhat).detach().cpu().numpy()
    objective = -e2s if reverse else e2s
    return e2s, np.argsort(objective, kind="stable")

# --------------------------------------------------------------------------------

def batched(batch_size: int) -> typing.Callable:
    """Parametric decorator: transparently batch some tensor math.

    Like a `DataLoader` with a `batch_size`, but for arbitrary math on tensor(s)
    where the first axis indexes the dataset.

    This is useful when the operation on a full dataset won't fit in VRAM,
    and needs to be computed in batches.

    The operation may take any number of tensors as positional arguments,
    and any keyword arguments. Only the positional arguments are batched.

    (And yes, *all* positional arguments are batched, so if you want to
     avoid batching something, send it in by name when you call your
     batched operation.)

    The operation may return either a single tensor, or a tuple of tensors.
    In the output, the batches are reassembled.

    Usage::

        @batched(1024)
        def op(x, y, *, furble):
            # ... do tensor math here ...
            return T  # or return T0, T1, ...
        T = op(x, y, furble=True)  # transparently computes in batches of 1024
    """
    def batcher(f: typing.Callable) -> typing.Callable:  # batcher, batcher, mushroom
        @wraps(f)
        def evaluate_batched(*args, **kwargs):
            batches_in = zip(*(torch.split(torch.as_tensor(tensor), batch_size) for tensor in args))  # -> [(b0_T0, b0_T1, ...), (b1_T0, b1_T1, ...), ...]
            batches_out = [f(*xs, **kwargs) for xs in batches_in]
            has_multiple_outputs = batches_out and isinstance(batches_out[0], tuple)
            if not has_multiple_outputs:  # single tensor
                return torch.cat(batches_out, dim=0)  # [b0_T, b1_T, ...] -> T
            components_out = list(zip(*batches_out))  # [[b0_T0, b0_T1, ...], [b1_T0, b1_T1, ...], ...] -> [[b0_T0, b1_T0, ...], [b0_T1, b1_T1, ...], ...]
            return tuple(torch.cat(x, dim=0) for x in components_out)  # -> (T0, T1, ...)
        return evaluate_batched
    return batcher

# --------------------------------------------------------------------------------

def delete_directory_recursively(path: typing.Union[str, pathlib.Path]) -> None:
    """Delete a directory recursively, like 'rm -rf' in the shell.

    Ignores `FileNotFoundError`, but other errors raise. If an error occurs,
    some files and directories may already have been deleted.
    """
    path = pathlib.Path(path).expanduser().resolve()

    for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
        for x in files:
            try:
                os.unlink(os.path.join(root, x))
            except FileNotFoundError:
                pass

        for x in dirs:
            try:
                os.rmdir(os.path.join(root, x))
            except FileNotFoundError:
                pass

    try:
        os.rmdir(path)
    except FileNotFoundError:
        pass

def create_directory(path: typing.Union[str, pathlib.Path]) -> None:
    """Create a directory, with any missing parents, like 'mkdir -p' in the shell."""
    p = pathlib.Path(path).expanduser().resolve()
    pathlib.Path.mkdir(p, parents=True, exist_ok=True)

def clear_and_create_directory(path: typing.Union[str, pathlib.Path]) -> None:
    """Delete a directory and its contents, if it exists, and create it anew, empty."""
    delete_directory_recursively(path)
    create_directory(path)
