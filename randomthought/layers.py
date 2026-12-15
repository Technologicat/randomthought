"""Neural network layers with Keras semantics, in PyTorch.

The CVAE was first written in Keras, and its model variants are defined in terms of Keras layers. These are the
PyTorch counterparts of the layers it uses, with the Keras behaviour the trained models depend on:

  - **Lazy input shapes.** Like a Keras layer, each of these learns its input's shape on the first call, so a
    layer is constructed from its output size alone (`Conv2D(filters=32, kernel_size=3)`). Run one batch through a
    model before handing its parameters to an optimizer.
  - **`padding="same"` as TensorFlow defines it.** With a stride of 2, TensorFlow pads asymmetrically, the extra
    row and column going at the end; PyTorch's own `padding="same"` refuses strides other than 1.
  - **Keras's initializers**: Glorot uniform by default, He normal on request, zero biases.
  - **A PReLU with one slope per element of its input**, as Keras's `PReLU` learns without `shared_axes`.
    PyTorch's `nn.PReLU` has one slope in all, or one per channel.
  - **Group normalization with Keras's default epsilon**, 1e-3 against PyTorch's 1e-5.

The tensor layout is PyTorch's, NCHW.
"""

__all__ = ["he_normal_", "glorot_uniform_",
           "make_activation",
           "LazyLayer",
           "Conv2D", "Conv2DTranspose", "Dense",
           "PReLU", "GroupNormalization",
           "SpatialDropout2D", "AveragePooling2D", "UpSampling2D"]

import math
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedParameter

# --------------------------------------------------------------------------------
# Initializers

def _fans(tensor: torch.Tensor) -> typing.Tuple[int, int]:
    """`(fan_in, fan_out)` of a weight tensor in PyTorch's layout.

    These agree with Keras's for all three layer types here. A transposed convolution's weight is
    `(in, out, kh, kw)` in PyTorch and `(kh, kw, out, in)` in Keras, and both libraries take dimension 1
    (PyTorch) or 2 (Keras) as the fan-in, so for both it is `out * kh * kw`.
    """
    receptive_field = math.prod(tensor.shape[2:])
    return tensor.shape[1] * receptive_field, tensor.shape[0] * receptive_field

def he_normal_(tensor: torch.Tensor) -> torch.Tensor:
    """Fill `tensor` in place as Keras's `he_normal` does: a normal distribution truncated at two standard deviations.

    The standard deviation is `sqrt(2 / fan_in)`, divided by the standard deviation of a unit normal truncated at
    ±2, so that the truncated distribution has the variance He et al. (2015) call for.
    """
    fan_in, _ = _fans(tensor)
    std = math.sqrt(2.0 / fan_in) / .87962566103423978  # Keras's constant: std of N(0, 1) truncated to [-2, 2]
    return nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2 * std, b=2 * std)

def glorot_uniform_(tensor: torch.Tensor) -> torch.Tensor:
    """Fill `tensor` in place as Keras's `glorot_uniform`, its default, does (Glorot & Bengio, 2010)."""
    fan_in, fan_out = _fans(tensor)
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return nn.init.uniform_(tensor, -limit, limit)

_initializers = {"he_normal": he_normal_,
                 "glorot_uniform": glorot_uniform_}

def _get_initializer(name: str) -> typing.Callable:
    try:
        return _initializers[name]
    except KeyError:
        raise ValueError(f"Unknown initializer '{name}'; known: {list(_initializers)}") from None

# --------------------------------------------------------------------------------
# Activations

_activations = {"relu": nn.ReLU,
                "sigmoid": nn.Sigmoid,
                "tanh": nn.Tanh,
                "linear": nn.Identity}

def make_activation(activation) -> nn.Module:
    """Make an activation layer from a Keras-style specification.

    `activation`: one of:
      - `None` or `"linear"`: no activation.
      - A string naming an activation: `"relu"`, `"sigmoid"`, `"tanh"`.
      - A module class, such as `PReLU`, instantiated with no arguments. For one that needs arguments, pass a
        `functools.partial` of it, or any zero-argument callable returning a module.
    """
    if activation is None:
        return nn.Identity()
    if isinstance(activation, str):
        try:
            return _activations[activation]()
        except KeyError:
            raise ValueError(f"Unknown activation '{activation}'; known: {list(_activations)}") from None
    return activation()

# --------------------------------------------------------------------------------
# "same" padding, as TensorFlow does it

def _same_padding_1d(size: int, kernel_size: int, stride: int, dilation: int) -> typing.Tuple[int, int]:
    """`(before, after)` padding of one spatial axis for a TensorFlow `"same"` convolution.

    The output is `ceil(size / stride)` long. The padding that takes is split with the odd one out at the end:
    a 3×3 kernel at stride 2 on 28 pixels pads 0 before and 1 after.
    """
    effective_kernel = (kernel_size - 1) * dilation + 1
    out = -(-size // stride)
    total = max((out - 1) * stride + effective_kernel - size, 0)
    return total // 2, total - total // 2

def _same_crop_1d(size: int, kernel_size: int, stride: int, dilation: int) -> typing.Tuple[int, int]:
    """`(start, stop)` of the output of a transposed convolution, unpadded, that TensorFlow's `"same"` keeps.

    A transposed `"same"` convolution is the adjoint of a `"same"` convolution from `size * stride` pixels down to
    `size`. Run unpadded, it produces `(size - 1) * stride + effective_kernel` pixels; that convolution padded
    `before` pixels at the start, so the output starts there. For a 3×3 kernel at stride 2 from 7 pixels, the
    unpadded output has 15, and `"same"` keeps `[0, 14)`.
    """
    out = size * stride
    before, _ = _same_padding_1d(out, kernel_size, stride, dilation)
    return before, before + out

# --------------------------------------------------------------------------------
# Layers with weights

class LazyLayer(LazyModuleMixin, nn.Module):
    """Base for a layer whose parameters are shaped on its first call, from its input.

    A subclass declares its parameters as `torch.nn.parameter.UninitializedParameter`, and defines `_build`,
    which receives the arguments of the first call, materializes the parameters, and initializes them.
    """
    def initialize_parameters(self, *args, **kwargs) -> None:
        if self.has_uninitialized_params():
            with torch.no_grad():
                self._build(*args, **kwargs)
    def _build(self, x: torch.Tensor) -> None:
        raise NotImplementedError

class Conv2D(LazyLayer):
    """A 2D convolution, like `tf.keras.layers.Conv2D`.

    `filters`: number of output channels.
    `kernel_size`: side of the square kernel.
    `strides`, `dilation_rate`: as in Keras. Where `dilation_rate != 1`, `strides` must be 1.
    `padding`: `"valid"` or `"same"`, as in TensorFlow.
    `activation`: as for `make_activation`.
    `kernel_initializer`: `"glorot_uniform"` (default) or `"he_normal"`.

    The weight is `(filters, in_channels, kernel_size, kernel_size)`, PyTorch's layout.
    """
    def __init__(self, filters: int, kernel_size: int, *, strides: int = 1, dilation_rate: int = 1,
                 padding: str = "valid", activation=None, kernel_initializer: str = "glorot_uniform"):
        super().__init__()
        if padding not in ("valid", "same"):
            raise ValueError(f"Expected `padding` to be 'valid' or 'same', got '{padding}'")
        if strides != 1 and dilation_rate != 1:
            raise ValueError(f"Expected `strides == 1` when `dilation_rate != 1`, got strides={strides}, dilation_rate={dilation_rate}")
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation_rate = dilation_rate
        self.padding = padding
        self.kernel_initializer = _get_initializer(kernel_initializer)
        self.activation = make_activation(activation)
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter()

    def _build(self, x: torch.Tensor) -> None:
        self.weight.materialize((self.filters, x.shape[1], self.kernel_size, self.kernel_size))
        self.bias.materialize((self.filters,))
        self.kernel_initializer(self.weight)
        self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding == "same":
            top, bottom = _same_padding_1d(x.shape[2], self.kernel_size, self.strides, self.dilation_rate)
            left, right = _same_padding_1d(x.shape[3], self.kernel_size, self.strides, self.dilation_rate)
            x = F.pad(x, (left, right, top, bottom))
        x = F.conv2d(x, self.weight, self.bias, stride=self.strides, dilation=self.dilation_rate)
        return self.activation(x)

class Conv2DTranspose(LazyLayer):
    """A 2D transposed convolution, like `tf.keras.layers.Conv2DTranspose`.

    Arguments as for `Conv2D`. With `padding="same"`, the output is `strides` times the input's size,
    as in TensorFlow.

    The weight is `(in_channels, filters, kernel_size, kernel_size)`, PyTorch's layout.
    """
    def __init__(self, filters: int, kernel_size: int, *, strides: int = 1, dilation_rate: int = 1,
                 padding: str = "valid", activation=None, kernel_initializer: str = "glorot_uniform"):
        super().__init__()
        if padding not in ("valid", "same"):
            raise ValueError(f"Expected `padding` to be 'valid' or 'same', got '{padding}'")
        if strides != 1 and dilation_rate != 1:
            raise ValueError(f"Expected `strides == 1` when `dilation_rate != 1`, got strides={strides}, dilation_rate={dilation_rate}")
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation_rate = dilation_rate
        self.padding = padding
        self.kernel_initializer = _get_initializer(kernel_initializer)
        self.activation = make_activation(activation)
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter()

    def _build(self, x: torch.Tensor) -> None:
        self.weight.materialize((x.shape[1], self.filters, self.kernel_size, self.kernel_size))
        self.bias.materialize((self.filters,))
        self.kernel_initializer(self.weight)
        self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ny, nx = x.shape[2:]
        x = F.conv_transpose2d(x, self.weight, stride=self.strides, dilation=self.dilation_rate)
        if self.padding == "same":
            y0, y1 = _same_crop_1d(ny, self.kernel_size, self.strides, self.dilation_rate)
            x0, x1 = _same_crop_1d(nx, self.kernel_size, self.strides, self.dilation_rate)
            # Where the kernel is smaller than the stride, the unpadded output falls short of `"same"`'s size,
            # and the pixels past its end receive nothing but the bias.
            x = F.pad(x, (0, max(x1 - x.shape[3], 0), 0, max(y1 - x.shape[2], 0)))
            x = x[:, :, y0:y1, x0:x1]
        x = x + self.bias.to(x.dtype)[None, :, None, None]
        return self.activation(x)

class Dense(LazyLayer):
    """A fully connected layer, like `tf.keras.layers.Dense`.

    `units`: output size.
    `activation`, `kernel_initializer`: as for `Conv2D`.

    The weight is `(units, in_features)`, PyTorch's layout; the transpose of a Keras kernel.
    """
    def __init__(self, units: int, *, activation=None, kernel_initializer: str = "glorot_uniform"):
        super().__init__()
        self.units = units
        self.kernel_initializer = _get_initializer(kernel_initializer)
        self.activation = make_activation(activation)
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter()

    def _build(self, x: torch.Tensor) -> None:
        self.weight.materialize((self.units, x.shape[-1]))
        self.bias.materialize((self.units,))
        self.kernel_initializer(self.weight)
        self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(F.linear(x, self.weight, self.bias))

class PReLU(LazyLayer):
    """Parametric ReLU with one learned slope per element of its input, like `tf.keras.layers.PReLU`.

    The slopes start at zero, so the layer starts as a ReLU. For an image batch `(N, C, H, W)`, there are
    `C * H * W` slopes. See He et al. (2015), https://arxiv.org/abs/1502.01852
    """
    def __init__(self):
        super().__init__()
        self.alpha = UninitializedParameter()

    def _build(self, x: torch.Tensor) -> None:
        self.alpha.materialize(x.shape[1:])
        self.alpha.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x) - self.alpha.to(x.dtype) * F.relu(-x)

class GroupNormalization(LazyLayer):
    """Group normalization (Wu & He, 2018), like `tf.keras.layers.GroupNormalization`.

    `groups`: number of groups. Equal to the number of channels, this is instance normalization.
    `epsilon`: added to the variance. The default is Keras's, 1e-3.

    Learns a scale (starting at one) and an offset (starting at zero) per channel.
    """
    def __init__(self, groups: int, *, epsilon: float = 1e-3):
        super().__init__()
        self.groups = groups
        self.epsilon = epsilon
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter()

    def _build(self, x: torch.Tensor) -> None:
        if x.shape[1] % self.groups != 0:
            raise ValueError(f"Expected the number of channels, {x.shape[1]}, to be divisible by `groups`, {self.groups}")
        self.weight.materialize((x.shape[1],))
        self.bias.materialize((x.shape[1],))
        self.weight.fill_(1.0)
        self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.group_norm(x, self.groups, self.weight, self.bias, eps=self.epsilon)

# --------------------------------------------------------------------------------
# Layers without weights

class SpatialDropout2D(nn.Dropout2d):
    """Spatial dropout, which drops whole channels (Tompson et al., 2015), like `tf.keras.layers.SpatialDropout2D`.

    Active in training mode only.
    """
    def __init__(self, rate: float):
        super().__init__(p=rate)

class AveragePooling2D(nn.Module):
    """Average pooling, like `tf.keras.layers.AveragePooling2D` with `strides` equal to `pool_size`.

    `padding="same"` covers the whole input; a window that runs past the edge averages the pixels it covers,
    which is what TensorFlow does.
    """
    def __init__(self, pool_size: int, *, padding: str = "valid"):
        super().__init__()
        if padding not in ("valid", "same"):
            raise ValueError(f"Expected `padding` to be 'valid' or 'same', got '{padding}'")
        self.pool_size = pool_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # With `"same"`, padding goes at the end only (see `_same_padding_1d`, at kernel = stride), and the last
        # window is clipped to the input, which is what `ceil_mode` does with no padding.
        return F.avg_pool2d(x, self.pool_size, ceil_mode=(self.padding == "same"))

class UpSampling2D(nn.Module):
    """Upsampling by an integer factor, like `tf.keras.layers.UpSampling2D`.

    `interpolation`: `"nearest"` or `"bilinear"`. Bilinear samples at pixel centers, as Keras does.
    """
    def __init__(self, size: int, *, interpolation: str = "nearest"):
        super().__init__()
        if interpolation not in ("nearest", "bilinear"):
            raise ValueError(f"Expected `interpolation` to be 'nearest' or 'bilinear', got '{interpolation}'")
        self.size = size
        self.interpolation = interpolation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x.shape[2] * self.size, x.shape[3] * self.size)
        if self.interpolation == "bilinear":
            return F.interpolate(x, size=out, mode="bilinear", align_corners=False)
        return F.interpolate(x, size=out, mode="nearest")
