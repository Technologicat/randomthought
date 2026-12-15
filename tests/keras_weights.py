"""Load a Keras-trained CVAE's weights, converted by `scripts/keras_weights_to_npz.py`, into the PyTorch port.

Keras names a model's layers by class, with a counter per class in creation order (`conv2d`, `conv2d_1`, ...),
and a custom layer's sublayers by attribute name. The ported modules are created in the same order, and the
ResNet blocks keep the same attribute names, so the names follow from walking the ported model.

What changes on the way:
  - Kernels: a Keras convolution kernel is `(kh, kw, in, out)` against PyTorch's `(out, in, kh, kw)`; a
    transposed one `(kh, kw, out, in)` against `(in, out, kh, kw)`. One transposition serves both.
    A dense kernel is the transpose of a PyTorch weight.
  - Element order: Keras lays out an image as HWC, PyTorch as CHW. That reorders a PReLU's slopes, the input
    of the encoder's heads (they follow a flatten), and the output of every dense layer that is reshaped into
    an image: the decoder's input stage, with the flat PReLU after it, and the skip-VAE links (`CodeSkip`).
"""

import numpy as np
import torch

from randomthought import layers, resnet
from randomthought.cvae import CVAE, CodeSkip

# Keras's name for each class, by its own naming rule (CamelCase → snake_case).
keras_names = {layers.Conv2D: "conv2d",
               layers.Conv2DTranspose: "conv2d_transpose",
               layers.Dense: "dense",
               layers.PReLU: "p_re_lu",
               CodeSkip: "dense",  # a `Dense` in Keras
               resnet.IdentityBlock2D: "identity_block2d",
               resnet.IdentityBlockTranspose2D: "identity_block_transpose2d",
               resnet.ProjectionBlock2D: "projection_block2d",
               resnet.ProjectionBlockTranspose2D: "projection_block_transpose2d",
               resnet.ConvolutionBlock2D: "convolution_block2d",
               resnet.ConvolutionBlockTranspose2D: "convolution_block_transpose2d",
               resnet.GNDropoutRegularization: "gn_dropout_regularization"}

block_types = (resnet.IdentityBlock2D, resnet.IdentityBlockTranspose2D,
               resnet.ProjectionBlock2D, resnet.ProjectionBlockTranspose2D,
               resnet.ConvolutionBlock2D, resnet.ConvolutionBlockTranspose2D,
               resnet.ResidualBlock2D, resnet.ResidualBlockTranspose2D,
               resnet.GNDropoutRegularization)

def hwc_to_chw(shape):
    """Index map reordering a flat HWC vector of an image of `(C, H, W)` into CHW order."""
    c, h, w = shape
    return np.arange(c * h * w).reshape(h, w, c).transpose(2, 0, 1).ravel()

def load_keras_weights(model: CVAE, weights) -> None:
    """Copy `weights` (a mapping as saved by `keras_weights_to_npz.py`) into `model`, in place.

    Raises `KeyError` if a weight of `model` is missing from `weights`, and `ValueError` on a shape mismatch
    or if any weight in `weights` is left unused.
    """
    used = set()

    def get(path):
        used.add(path)
        return np.asarray(weights[path])

    def assign(param, value):
        value = torch.as_tensor(np.ascontiguousarray(value), dtype=param.dtype)
        if value.shape != param.shape:
            raise ValueError(f"shape mismatch: {tuple(value.shape)} from Keras, {tuple(param.shape)} in the port")
        with torch.no_grad():
            param.copy_(value)

    def load_leaf(module, path, *, flat_input_shape=None, flat_output_shape=None):
        """A layer with weights. `flat_*_shape`: the `(C, H, W)` of an image laid out flat on that side."""
        if isinstance(module, (layers.Conv2D, layers.Conv2DTranspose)):
            assign(module.weight, get(f"{path}/vars/0").transpose(3, 2, 0, 1))
            assign(module.bias, get(f"{path}/vars/1"))
        elif isinstance(module, (layers.Dense, CodeSkip)):
            kernel, bias = get(f"{path}/vars/0"), get(f"{path}/vars/1")  # kernel: (in, out)
            if flat_input_shape is not None:
                kernel = kernel[hwc_to_chw(flat_input_shape), :]
            if flat_output_shape is not None:
                kernel = kernel[:, hwc_to_chw(flat_output_shape)]
                bias = bias[hwc_to_chw(flat_output_shape)]
            assign(module.weight, kernel.T)
            assign(module.bias, bias)
        elif isinstance(module, layers.PReLU):
            alpha = get(f"{path}/vars/0")
            if alpha.ndim == 3:  # an image's slopes, HWC
                alpha = alpha.transpose(2, 0, 1)
            elif flat_output_shape is not None:
                alpha = alpha[hwc_to_chw(flat_output_shape)]
            assign(module.alpha, alpha)
        elif isinstance(module, layers.GroupNormalization):
            assign(module.weight, get(f"{path}/vars/0"))  # gamma
            assign(module.bias, get(f"{path}/vars/1"))  # beta
        else:
            raise TypeError(f"don't know how to load a {type(module).__name__}")

    def load_block(block, path):
        """A ResNet block or a `GNDropoutRegularization`: sublayers under their attribute names."""
        for name, sub in block.named_children():
            if any(True for _ in sub.parameters()):
                load_leaf(sub, f"{path}/{name}")

    def load_model(prefix, top_level, flat_shapes):
        """`flat_shapes`: `{id(module): kwargs for load_leaf}`, for the layers that see a flat image."""
        counters = {}
        for module in top_level:
            if not any(True for _ in module.parameters()):
                continue
            base = keras_names[type(module)]
            n = counters.get(base, 0)
            counters[base] = n + 1
            path = f"{prefix}/_layer_checkpoint_dependencies/{base}" + (f"_{n}" if n else "")
            if isinstance(module, block_types):
                load_block(module, path)
            else:
                load_leaf(module, path, **flat_shapes.get(id(module), {}))

    encoder, decoder = model.encoder, model.decoder
    cnn_shape = decoder.cnn_shape
    load_model("encoder", [*encoder.cnn, encoder.z_mean, encoder.z_log_var],
               {id(encoder.z_mean): {"flat_input_shape": cnn_shape},
                id(encoder.z_log_var): {"flat_input_shape": cnn_shape}})
    skips = {id(layer): {"flat_output_shape": layer.target_shape}
             for layer in decoder.layers if isinstance(layer, CodeSkip)}
    load_model("decoder", [decoder.dense, decoder.act, *decoder.layers],
               {id(decoder.dense): {"flat_output_shape": cnn_shape},
                id(decoder.act): {"flat_output_shape": cnn_shape},
                **skips})

    unused = {k for k in weights.keys() if not k.startswith("__")} - used
    if unused:
        raise ValueError(f"{len(unused)} weights from Keras were not used, e.g. {sorted(unused)[:3]}")
