"""Residual network (ResNet) blocks, as PyTorch modules.

These can be used e.g. for building slightly more advanced NN architectures for autoencoders.

The blocks are built from the Keras-semantics layers in `randomthought.layers`, so like those, they learn their
input's shape on the first call. The tensor layout is NCHW.

There is no batch normalization, deliberately; see the comment below.

The implementation is based on combining information from:

    https://www.tensorflow.org/tutorials/customization/custom_layers
    https://www.analyticsvidhya.com/blog/2021/08/how-to-code-your-resnet-from-scratch-in-tensorflow/
    https://medium.com/swlh/how-to-create-a-residual-network-in-tensorflow-and-keras-cd97f6c62557
    https://towardsdatascience.com/creating-deeper-bottleneck-resnet-from-scratch-using-tensorflow-93e11ff7eb02

but mostly this is just a minimalistic jazz solo on the general idea of ResNets.
"""

__all__ = ["ResidualBlock2D", "ResidualBlockTranspose2D",
           "IdentityBlock2D", "IdentityBlockTranspose2D",
           "ProjectionBlock2D", "ProjectionBlockTranspose2D",
           "ConvolutionBlock2D", "ConvolutionBlockTranspose2D",
           "GNDropoutRegularization"]

import torch.nn as nn

from .layers import (Conv2D, Conv2DTranspose, PReLU, GroupNormalization,
                     SpatialDropout2D, AveragePooling2D, UpSampling2D,
                     make_activation)

# TODO: Downsampling type? Max pooling seems more popular than average pooling. Explore why.
# TODO: Upsampling type? We use bilerp; nearest-neighbor would be a better match if we switch to max-pooling.

# TODO: Add batch normalization (BN) to the resnet blocks to allow building deeper nets.
# But beware, BN can misfire in non-obvious ways:
#   https://mindee.com/blog/batch-normalization/
#   https://www.alexirpan.com/2017/04/26/perils-batch-norm.html

# --------------------------------------------------------------------------------

class ResidualBlock2D(nn.Module):
    """Classic basic ResNet residual block, with a simple passthrough skip-connection.

    Tensor sizes::

        [batch, filters, n, n] -> [batch, filters, n, n]

    The input must have `filters` channels so that the skip-connection works.

    `activation`: One of: a function that creates an activation layer when called
                  with no arguments (such as a module class; e.g. `randomthought.layers.PReLU`),
                  a string (`"relu"`, `"sigmoid"`, `"tanh"`, `"linear"`), or `None` for no activation.

                  If you need to pass parameters to an activation layer,
                  use partial application::

                      from functools import partial

                      my_activation = partial(torch.nn.LeakyReLU,
                                              negative_slope=0.1)

                  and then pass `my_activation` as the `activation` parameter here.

    The `activation` parameter of the other blocks in this module works the same way.
    """

    def __init__(self, filters, kernel_size, *, activation=None):
        super().__init__()

        # In the blocks defined in this module:
        #
        # The activation of the last sublayer is handled after adding the residual
        # from the skip-connection.
        #
        # We use PReLU (trainable leaky ReLU) activation instead of the basic ReLU,
        # as it tends to perform slightly better, at almost no extra computational cost.
        # See He et al. (2015):
        #   https://arxiv.org/abs/1502.01852
        #
        # We use "he_normal" (a.k.a. Kaiming) initialization of kernel weights instead of the default
        # "glorot_uniform" (a.k.a. Xavier) initialization, because He performs better for initialization
        # of convolution kernels in deep networks.
        #
        # See e.g.:
        #   https://keras.io/api/layers/convolution_layers/convolution2d/
        #   https://keras.io/api/layers/initializers/#henormal-class
        #   https://datascience.stackexchange.com/questions/13061/when-to-use-he-or-glorot-normal-initialization-over-uniform-init-and-what-are
        #   https://andyljones.tumblr.com/post/110998971763/an-explanation-of-xavier-initialization

        # main path
        self.conv1 = Conv2D(filters=filters, kernel_size=kernel_size,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2D(filters=filters, kernel_size=kernel_size,
                            kernel_initializer="he_normal",
                            padding="same")

        # output
        self.act2 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = x + inputs
        x = self.act2(x)
        return x

class ResidualBlockTranspose2D(nn.Module):
    """The architectural inverse of `ResidualBlock2D`, for autoencoder decoders."""

    def __init__(self, filters, kernel_size, *, activation=None):
        super().__init__()

        # main path
        self.conv1 = Conv2DTranspose(filters=filters, kernel_size=kernel_size,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2DTranspose(filters=filters, kernel_size=kernel_size,
                                     kernel_initializer="he_normal",
                                     padding="same")

        # output
        self.act2 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = x + inputs
        x = self.act2(x)
        return x

# --------------------------------------------------------------------------------

class IdentityBlock2D(nn.Module):
    """A ResNet bottleneck identity block, with a simple passthrough skip-connection.

    Tensor sizes::

        [batch, filters, n, n] -> [batch, filters, n, n]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.

    The input must have `filters` channels so that the skip-connection works.
    When this holds, this block is cheaper to use than `ProjectionBlock2D`.
    """

    def __init__(self, filters, kernel_size, *, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        #
        # The purpose of the size-1 convolution is to cheaply change the dimensionality (number of channels)
        # in the filter space, without introducing spatial dependencies:
        #   https://stats.stackexchange.com/questions/194142/what-does-1x1-convolution-mean-in-a-neural-network
        #
        # The first size-1 convolution here:
        #   - Acts as a "feature selector" (since the weights are trainable).
        #   - Lowers the computational cost of the block, because it is cheaper to select channels first,
        #     and then perform the size-n convolution on the result, than it is to perform the size-n
        #     convolution directly on the input.
        #
        # The final size-1 convolution then postprocesses the result to output the desired number of features.
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2D(filters=bottleneck, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2D(filters=bottleneck, kernel_size=kernel_size,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2D(filters=filters, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x = x + inputs
        x = self.act3(x)
        return x

class IdentityBlockTranspose2D(nn.Module):
    """The architectural inverse of `IdentityBlock2D`, for autoencoder decoders.

    Tensor sizes::

        [batch, filters, n, n] -> [batch, filters, n, n]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.

    The input must have `filters` channels so that the skip-connection works.
    When this holds, this block is cheaper to use than `ProjectionBlockTranspose2D`.
    """

    def __init__(self, filters, kernel_size, *, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2DTranspose(filters=bottleneck, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2DTranspose(filters=bottleneck, kernel_size=kernel_size,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2DTranspose(filters=filters, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x = x + inputs
        x = self.act3(x)
        return x

# --------------------------------------------------------------------------------

class ProjectionBlock2D(nn.Module):
    """A ResNet bottleneck identity block, with a projection on the skip-connection.

    The projection allows the block to work with any number of input channels.

    Tensor sizes::

        [batch, channels, n, n] -> [batch, filters, n, n]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.
    """

    def __init__(self, filters, kernel_size, *, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2D(filters=bottleneck, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2D(filters=bottleneck, kernel_size=kernel_size,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2D(filters=filters, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")

        # skip-connection
        self.projection = Conv2D(filters=filters, kernel_size=1,
                                 kernel_initializer="he_normal",
                                 padding="same")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x_skip = self.projection(inputs)
        x = x + x_skip
        x = self.act3(x)
        return x

class ProjectionBlockTranspose2D(nn.Module):
    """The architectural inverse of `ProjectionBlock2D`, for autoencoder decoders.

    Tensor sizes::

        [batch, channels, n, n] -> [batch, filters, n, n]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.
    """

    def __init__(self, filters, kernel_size, *, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2DTranspose(filters=bottleneck, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2DTranspose(filters=bottleneck, kernel_size=kernel_size,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2DTranspose(filters=filters, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")

        # skip-connection
        self.projection = Conv2DTranspose(filters=filters, kernel_size=1,
                                          kernel_initializer="he_normal",
                                          padding="same")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x_skip = self.projection(inputs)
        x = x + x_skip
        x = self.act3(x)
        return x

# --------------------------------------------------------------------------------

class ConvolutionBlock2D(nn.Module):
    """A ResNet bottleneck convolution block.

    `strides` is passed to the convolution, and on the skip-connection, the input
    is downsampled using the same `strides` (currently by local average pooling,
    followed by a projection to the desired number of filters).

    `dilation_rate` is also passed to the convolution, so as an alternative mode,
    this supports a dilated (a.k.a. atrous) convolution. This expands the field
    of view (a.k.a. receptive field) of the convolution without increasing the
    amount of computation, at the cost of introducing blind spots (holes, /trous/)
    in the kernel. For example, `dilation_rate=2` computes in a 5×5 region, while
    only sampling 3×3 pixels.

    When `dilation_rate != 1`, `strides` must be `1`.

    Tensor sizes::

        [batch, channels, n, n] -> [batch, filters, n // strides, n // strides]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.

    On the atrous convolution, see Chen et al. (2017), section 3.1:
        https://arxiv.org/pdf/1606.00915v2.pdf
    """

    # TODO: Change the default strides to 1, to match `Conv2D`.
    def __init__(self, filters, kernel_size, *, strides=2, dilation_rate=1, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2D(filters=bottleneck, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2D(filters=bottleneck, kernel_size=kernel_size,
                            kernel_initializer="he_normal",
                            strides=strides, dilation_rate=dilation_rate,
                            padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2D(filters=filters, kernel_size=1,
                            kernel_initializer="he_normal",
                            padding="same")

        # skip-connection
        #
        # Classically, downsampling is done here by a size-1 convolution ignoring 3/4 of the pixels:
        # self.downsample = Conv2D(filters=filters, kernel_size=1, strides=2)
        # But perhaps we could try something like this:
        # self.downsample = nn.Sequential(AveragePooling2D(pool_size=strides, padding="same"),
        #                                 Conv2D(filters=filters, kernel_size=1,
        #                                        kernel_initializer="he_normal",
        #                                        padding="same"))
        # We define the two as individual layers instead:
        self.downsample = AveragePooling2D(pool_size=strides, padding="same")
        self.compat = Conv2D(filters=filters, kernel_size=1,
                             kernel_initializer="he_normal",
                             padding="same")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x_skip = self.downsample(inputs)
        x_skip = self.compat(x_skip)
        x = x + x_skip
        x = self.act3(x)
        return x

class ConvolutionBlockTranspose2D(nn.Module):
    """The architectural inverse of `ConvolutionBlock2D`, for autoencoder decoders.

    `strides` is passed to the convolution transpose, and on the skip-connection,
    the input is upsampled using the same `strides` (currently by projection to
    the desired number of filters, then followed by a bilinear interpolation).

    `dilation_rate` is also passed to the convolution transpose, so as an alternative
    mode, this supports a dilated (a.k.a. atrous) convolution. This expands the field
    of view (a.k.a. receptive field) of the convolution without increasing the
    amount of computation, at the cost of introducing blind spots (holes, /trous/)
    in the kernel. For example, `dilation_rate=2` computes in a 5×5 region, while
    only sampling 3×3 pixels.

    When `dilation_rate != 1`, `strides` must be `1`.

    Tensor sizes::

        [batch, channels, n, n] -> [batch, filters, strides*n, strides*n]

    The input passes through a bottleneck of `max(1, filters // bottleneck_factor)`
    channels; the final output has `filters` channels.

    On the atrous convolution, see Chen et al. (2017), section 3.1:
        https://arxiv.org/pdf/1606.00915v2.pdf
    """

    def __init__(self, filters, kernel_size, *, strides=2, dilation_rate=1, activation=None, bottleneck_factor=4):
        super().__init__()

        # main path
        bottleneck = max(1, filters // bottleneck_factor)
        self.conv1 = Conv2DTranspose(filters=bottleneck, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")
        self.act1 = PReLU()
        self.conv2 = Conv2DTranspose(filters=bottleneck, kernel_size=kernel_size,
                                     kernel_initializer="he_normal",
                                     strides=strides, dilation_rate=dilation_rate,
                                     padding="same")
        self.act2 = PReLU()
        self.conv3 = Conv2DTranspose(filters=filters, kernel_size=1,
                                     kernel_initializer="he_normal",
                                     padding="same")

        # skip-connection
        self.compat = Conv2DTranspose(filters=filters, kernel_size=1,
                                      kernel_initializer="he_normal",
                                      padding="same")
        self.upsample = UpSampling2D(size=strides, interpolation="bilinear")

        # output
        self.act3 = make_activation(activation)

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x_skip = self.compat(inputs)
        x_skip = self.upsample(x_skip)
        x = x + x_skip
        x = self.act3(x)
        return x

# --------------------------------------------------------------------------------

class GNDropoutRegularization(nn.Module):
    """Normalization and regularization block.

    Tensor sizes::

        [batch, channels, n, n] -> [batch, channels, n, n]

    Based on group normalization (GN) and spatial dropout (a.k.a. channel dropout),
    which drops entire feature maps (channels).

    This is a convenience class that just encapsulates these two operations into
    a single logical layer in the layout diagram.

    `groups`: Number of groups for GN. If you want instance normalization (IN),
              set this to the number of input `channels`.
    `rate`:   The probability at which each channel is dropped in spatial dropout.
              The default `0.1` is a rule-of-thumb recommendation from Cai et al. (2020).

    See:

        Cai et al. (2020), figure 3: operation ordering: better results if GN first,
        then dropout, just before feeding into the next convolution. The dropout rate
        recommendation (channel retain ratio 0.9) is near the end of section 3.2.3.
            https://arxiv.org/pdf/1904.03392.pdf

        Wu and He (2018), figure 2: instance normalization: normalize over whole image,
        independently in each channel. Use the GN layer, with `groups` equal to the number of channels.
            https://arxiv.org/pdf/1803.08494.pdf
            https://keras.io/api/layers/normalization_layers/group_normalization/

        Tompson et al. (2015), section 3.2: spatial dropout (a.k.a. drop-channel) drops
        whole feature maps, which is useful when nearby pixels are correlated.
            https://arxiv.org/abs/1411.4280
    """

    def __init__(self, groups, rate=0.1):
        super().__init__()
        self.groupnorm = GroupNormalization(groups=groups)
        self.dropout = SpatialDropout2D(rate=rate)

    def forward(self, inputs):
        x = self.groupnorm(inputs)
        x = self.dropout(x)
        return x
