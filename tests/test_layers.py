"""The Keras-semantics layers: TensorFlow's `"same"` padding, Keras's initializers and defaults."""

import math

import pytest
import torch
import torch.nn.functional as F

from randomthought.layers import (Conv2D, Conv2DTranspose, Dense, PReLU, GroupNormalization,
                                  AveragePooling2D, UpSampling2D, SpatialDropout2D,
                                  he_normal_, glorot_uniform_, make_activation)

# --------------------------------------------------------------------------------
# "same" padding

def test_conv_same_stride2_pads_at_the_end():
    """TensorFlow pads 28 → 14 with 0 pixels before and 1 after; a symmetric padding would differ."""
    x = torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4)
    conv = Conv2D(filters=1, kernel_size=3, strides=2, padding="same").double()
    conv(x)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    y = conv(x)[0, 0]
    assert y.shape == (2, 2)
    assert y[0, 0] == x[0, 0, 0:3, 0:3].sum()  # the window starts at the image's first pixel
    assert y[1, 1] == x[0, 0, 2:4, 2:4].sum()  # and the last one runs one pixel past the end
    symmetric = F.conv2d(x, conv.weight, stride=2, padding=1)[0, 0]
    assert symmetric[0, 0] != y[0, 0], "PyTorch's symmetric padding agrees, so this fixture cannot tell the two apart"

@pytest.mark.parametrize("size, kernel_size, strides", [(28, 3, 2), (14, 3, 2), (7, 3, 1), (7, 1, 1), (8, 1, 2), (10, 5, 2)])
def test_conv_transpose_same_is_the_adjoint_of_conv_same(size, kernel_size, strides):
    """A transposed `"same"` convolution is the adjoint of a `"same"` convolution: `<A x, y> = <x, Aᵀ y>`.

    The `"same"` convolution here pads as TensorFlow does, so the identity pins the transpose's crop to
    TensorFlow's without needing TensorFlow.
    """
    torch.manual_seed(1234)
    conv = Conv2D(filters=5, kernel_size=kernel_size, strides=strides, padding="same").double()
    x = torch.randn(2, 3, size, size, dtype=torch.float64)
    Ax = conv(x)
    convT = Conv2DTranspose(filters=3, kernel_size=kernel_size, strides=strides, padding="same").double()
    y = torch.randn_like(Ax)
    convT(y)
    with torch.no_grad():
        conv.bias.zero_()
        convT.weight.copy_(conv.weight)  # (out, in, k, k) of the convolution is (in, out, k, k) of its transpose
    Ax = conv(x)
    ATy = convT(y)
    assert ATy.shape == x.shape
    assert torch.allclose(torch.sum(Ax * y), torch.sum(x * ATy), rtol=1e-12)

def test_conv_transpose_same_differs_from_pytorch_padding():
    """Negative control for the adjoint test: PyTorch's `padding=1, output_padding=1` gives 14 pixels from 7 too,
    but shifted by one, so it is not the adjoint of TensorFlow's `"same"` convolution."""
    torch.manual_seed(1234)
    conv = Conv2D(filters=4, kernel_size=3, strides=2, padding="same").double()
    x = torch.randn(1, 2, 14, 14, dtype=torch.float64)
    conv(x)
    with torch.no_grad():
        conv.bias.zero_()
    Ax = conv(x)
    y = torch.randn_like(Ax)
    ATy = F.conv_transpose2d(y, conv.weight, stride=2, padding=1, output_padding=1)
    assert ATy.shape == x.shape
    assert not torch.allclose(torch.sum(Ax * y), torch.sum(x * ATy), rtol=1e-6)

def test_conv_transpose_kernel_smaller_than_stride():
    """With a 1×1 kernel at stride 2, every other output pixel receives only the bias, as in TensorFlow."""
    convT = Conv2DTranspose(filters=1, kernel_size=1, strides=2, padding="same")
    x = torch.ones(1, 1, 3, 3)
    convT(x)
    with torch.no_grad():
        convT.weight.fill_(2.0)
        convT.bias.fill_(0.5)
    y = convT(x)[0, 0]
    assert y.shape == (6, 6)
    assert torch.all(y[0::2, 0::2] == 2.5)
    assert torch.all(y[1::2, :] == 0.5) and torch.all(y[:, 1::2] == 0.5)

def test_conv_valid_padding_and_dilation():
    conv = Conv2D(filters=2, kernel_size=3, dilation_rate=2, padding="same")
    assert conv(torch.randn(1, 1, 9, 9)).shape == (1, 2, 9, 9)
    assert Conv2D(filters=2, kernel_size=3)(torch.randn(1, 1, 9, 9)).shape == (1, 2, 7, 7)
    with pytest.raises(ValueError):
        Conv2D(filters=2, kernel_size=3, strides=2, dilation_rate=2)
    with pytest.raises(ValueError):
        Conv2D(filters=2, kernel_size=3, padding="full")

# --------------------------------------------------------------------------------
# Layers without weights

def test_average_pooling_same_averages_the_pixels_it_covers():
    x = torch.ones(1, 1, 7, 7)
    y = AveragePooling2D(pool_size=2, padding="same")(x)
    assert y.shape == (1, 1, 4, 4)
    assert torch.all(y == 1.0), "the clipped windows at the edge must not count the padding"
    assert AveragePooling2D(pool_size=2)(x).shape == (1, 1, 3, 3)

def test_upsampling_bilinear_samples_at_pixel_centers():
    x = torch.tensor([[[[0.0, 1.0]]]])
    y = UpSampling2D(size=2, interpolation="bilinear")(x)
    assert torch.allclose(y[0, 0, 0], torch.tensor([0.0, 0.25, 0.75, 1.0]))
    assert torch.equal(UpSampling2D(size=2)(x)[0, 0, 0], torch.tensor([0.0, 0.0, 1.0, 1.0]))

def test_spatial_dropout_drops_whole_channels():
    torch.manual_seed(0)
    layer = SpatialDropout2D(rate=0.5)
    y = layer(torch.ones(8, 16, 5, 5))
    per_channel = y.reshape(8, 16, -1)
    assert torch.all(per_channel.amin(dim=2) == per_channel.amax(dim=2))  # each channel all kept or all dropped
    assert set(per_channel.unique().tolist()) == {0.0, 2.0}
    layer.eval()
    assert torch.all(layer(torch.ones(2, 3, 4, 4)) == 1.0)

# --------------------------------------------------------------------------------
# Layers with weights

def test_prelu_has_one_slope_per_element_and_starts_as_relu():
    layer = PReLU()
    x = torch.randn(4, 3, 5, 6)
    assert torch.equal(layer(x), F.relu(x))
    assert layer.alpha.shape == (3, 5, 6)
    with torch.no_grad():
        layer.alpha.fill_(0.25)
    assert torch.allclose(layer(x), torch.where(x >= 0, x, 0.25 * x))

def test_group_normalization_defaults_to_keras_epsilon():
    layer = GroupNormalization(groups=3)
    assert layer.epsilon == 1e-3
    x = torch.randn(2, 3, 4, 4) * 0.01  # variance 1e-4, so the epsilon dominates
    y = layer(x)
    expected = F.group_norm(x, 3, eps=1e-3)
    assert torch.allclose(y, expected, atol=1e-6)
    assert not torch.allclose(y, F.group_norm(x, 3, eps=1e-5), atol=1e-2), "this fixture cannot tell the epsilons apart"
    with pytest.raises(ValueError):
        GroupNormalization(groups=2)(torch.randn(1, 3, 2, 2))

def test_dense_activation():
    layer = Dense(units=4, activation="relu")
    y = layer(torch.randn(10, 3))
    assert y.shape == (10, 4) and torch.all(y >= 0)
    assert layer.weight.shape == (4, 3)
    assert torch.all(layer.bias == 0)

def test_make_activation():
    assert isinstance(make_activation(None), torch.nn.Identity)
    assert isinstance(make_activation("relu"), torch.nn.ReLU)
    assert isinstance(make_activation(PReLU), PReLU)
    with pytest.raises(ValueError):
        make_activation("swish")

# --------------------------------------------------------------------------------
# Initializers

def test_he_normal_matches_keras():
    """Truncated at two standard deviations, and scaled so that the truncated distribution has variance 2 / fan_in."""
    torch.manual_seed(0)
    w = torch.empty(256, 64, 3, 3)
    he_normal_(w)
    fan_in = 64 * 3 * 3
    target = math.sqrt(2.0 / fan_in)
    assert abs(w.std().item() / target - 1) < 0.01
    assert w.abs().max().item() <= 2 * target / .87962566103423978

def test_glorot_uniform_matches_keras():
    torch.manual_seed(0)
    w = torch.empty(128, 64)
    glorot_uniform_(w)
    limit = math.sqrt(6.0 / (64 + 128))
    assert w.abs().max().item() <= limit
    assert w.abs().max().item() > 0.99 * limit

def test_transposed_conv_fan_in_is_its_output_channels():
    """Keras's `he_normal` takes a transposed convolution's fan-in from its *output* channels; so do we."""
    torch.manual_seed(0)
    convT = Conv2DTranspose(filters=8, kernel_size=3, kernel_initializer="he_normal")
    convT(torch.randn(1, 128, 4, 4))
    target = math.sqrt(2.0 / (8 * 3 * 3))
    assert abs(convT.weight.std().item() / target - 1) < 0.05
