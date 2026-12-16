"""The CVAE model (convolutional variational autoencoder). To compress is to understand."""

__all__ = ["make_codec", "Encoder", "Decoder", "CodeSkip",
           "CVAE",
           "log_normal_pdf",
           "cont_bern_log_norm",
           "log_px_z",
           "elbo_loss"]

import math
import pathlib
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (Conv2D, Conv2DTranspose, Dense, PReLU, SpatialDropout2D,
                     LazyLayer, glorot_uniform_)
from .resnet import (IdentityBlock2D, IdentityBlockTranspose2D,
                     ProjectionBlock2D, ProjectionBlockTranspose2D,
                     ConvolutionBlock2D, ConvolutionBlockTranspose2D,
                     GNDropoutRegularization)
from .util import eval_mode

# --------------------------------------------------------------------------------
# NN architecture

# extra_layer_size = 16  # The extra layer is omitted in recent revisions (better performance, i.e. higher ELBO)
dropout_fraction = 0.1

# Encoder/decoder architecture modified from https://keras.io/examples/generative/vae/
#
# Encoder differences:
#   - No `z` value in output. We instead output `(μ, log σ)`, and introduce a separate
#     `reparameterize` function, which maps `(μ, log σ) → z` (by sampling). The custom
#     `Sampling` layer in the original example is a neat technique, but this is conceptually
#     cleaner, because now the encoder output is explicitly a distribution (represented as
#     parameters), not a sample from it.
#
# Decoder differences:
#   - We handle the final (sigmoid) activation of the decoder manually later.
#     Similarly, this is conceptually cleaner; the decoder output is now parameters
#     for a distribution, not a sample from it. The decoder output is just a tensor
#     of pixel-wise real numbers `P`. Choosing to use that data as `λ = sigmoid(P)`,
#     in a continuous Bernoulli distribution, and also choosing to output the `λ`
#     tensor directly as the output picture, are separate design decisions.
#   - We have added an extra Dense layer of `extra_layer_size` units at the input
#     side of the decoder to more closely mirror the structure of the output side
#     of the encoder.
#   - The architecture is now an exact mirror image of the encoder, with one exception:
#     the input to the decoder is a code point `z`, not the distribution parameters
#     `(μ, log σ)`. (We would need to reduce it into a sample anyway when computing
#     the Monte Carlo approximation to the ELBO loss.)
#
# Note the encoder/decoder don't need to be mirror images. Actually, in a VAE they are
# completely separate entities, and can be *anything* that is applicable to the desired job.
# The only point of connection between them is the latent representation. All we need are
# two highly nonlinear functions:
#   - Encoder: takes an input picture and extracts its features into a code.
#   - Decoder: takes such a code, and draws the corresponding picture.
# The reason for packaging these functions into a VAE for joint training is that this
# forces the learned code to become Lipschitz-continuous (with a reasonably small Lipschitz parameter),
# i.e. makes it so that *any* small change in the input picture maps to small change in the code point.
#
# The decoder can be thought of as a conditional generative model, conditioned on the code point `z`.
# This is somewhat like Stable Diffusion, but much smaller and more limited, the code point playing
# the role of the prompt. Also the encoder can be thought of as a relative of img2img, to get the latent
# representation for a given image. (Though since we don't add noise during inference, the learned mapping
# becomes deterministic - which is what makes this useful as a computational accelerator.)
#
# The decoder can be *anything*. So, how to compute `log pθ(x|z)` given just a black-box output? Fortunately,
# we can pretend - just like for the original "mirror-image" NN decoder, after its sigmoid activation - that
# the decoder output is not actually a picture, but the pixelwise λ parameter for the continuous Bernoulli distribution,
# and estimate `log pθ(x|z)` accordingly. This is no different from how the original version works; and it works
# as long as each pixel in the input data is approximately continuous-Bernoulli distributed; which should be true
# for any picture (at least in the classical low dynamic range regime). Non-pictorial data (such as PDE solution fields)
# may require tweaking the observation model.

# See e.g. the study by Dieng et al. (2019), which uses a ResNet as the encoder, and a Gated PixelCNN
# as the decoder:
#   https://arxiv.org/pdf/1807.04863.pdf
#
# And, why do we need a CVAE at all - why not directly use t-SNE, or some other classical dimension reduction method,
# to produce the latent? This is because the ranges of applicability are different. Methods such as t-SNE take a
# couple dozen features, and map them down to just a few. A CVAE takes *whole pictures*, which in real applications
# can be up to megapixels in size, and describes them in those couple dozen features.

# TODO: Parameterize the input data shape. The encoder is currently hardcoded for 28×28×1, a measly 768 pixels,
# TODO: and it spatially downsamples twice. Note also the decoder architecture, which upsamples twice.
#
# TODO: Improve the NN architecture?
#
# Implement a PINN (physically informed neural network) mechanism for penalizing the deviation of a decoded image
# from a valid numerical solution of a given PDE.
#
# We may need finite differences (to compute on GPU), or perhaps the Tikhonov-regularized derivative, if data is noisy; see e.g.:
#   https://ejde.math.txstate.edu/conf-proc/21/k3/knowles.pdf
#   https://www.researchgate.net/publication/255907171_Numerical_Differentiation_of_Noisy_Nonsmooth_Data
#   https://www.researchgate.net/profile/Rick-Chartrand/publication/321682456_Numerical_differentiation_of_noisy_nonsmooth_multidimensional_data
#
# Try various different kernel sizes?
#
# A spatial pyramid pooling (SPP) layer before the final fully connected layer(s) is also an
# option. This is especially useful for producing a fixed-length representation for varying input
# image sizes. But is there an inverse of SPP, for the decoder? (No, but strictly we don't need one;
# see above.)
#   https://arxiv.org/abs/1406.4729
#   https://github.com/yhenon/keras-spp
#
# Explore skip-connections more fully.
#   - At least two styles exist for re-using inputs of earlier layers: ResNet, and concatenation.
#   - Skip-connections from an encoder layer to the decoder layer of the same size?
#     - This kind of architecture is commonly seen in autoencoder designs used for approximating PDE solutions
#       (PINNs, physically informed neural networks); it should speed up training of the encoder/decoder combination
#       by allowing the decoded output to directly influence the weights on the encoder side.
#         - Using the functional API, we should be able to set up three `Model`s that share layer instances:
#           the encoder, the decoder, and (for training) the full autoencoder that combines both and adds the
#           skip-connections from the encoder side to the decoder side.
#         - But how to run such a network in decoder-only mode (i.e. generative mode), where the encoder layers are not available?
#           For real data, we could save the encoder layer states as part of the coded representation. But for generating new data, that's a no-go.
#     - OTOH, maybe we shouldn't do that; in unsupervised learning (such as in a VAE), where the goal is to explain and reconstruct the input
#       by applying a bottleneck simplification, the encoder and decoder should be thought of as separate entities. The goal of a VAE is representation
#       learning, not perfect reconstruction (which would be trivial if the skip-connections did all the work; this would make the learned representation
#       completely useless). This is different from supervised learning, such as in a U-Net, where the output is a segmentation map; crucially, in that case
#       the goal is NOT a reconstruction of the input! In such cases, connecting the similarly sized layers between the halves of the "U" does indeed help.
#           https://www.reddit.com/r/deeplearning/comments/ds1245/comment/f6mqy4q/
#       See the original U-Net paper by Ronneberger et al. (2015). The authors explain in the abstract that the "contracting path [...]
#       captures context", while the "symmetric expanding path" (connected with such cross-skip-connections) "enables precise localization"
#       of that context in the network output (i.e. in the segmentation map).
#           https://arxiv.org/pdf/1505.04597.pdf
#     - What we could do instead:
#       - In the encoder, connect also lower-level feature maps from previous CNN layers to the `Dense` layer that computes the latent representation.
#         Not sure if this will help, though, because we want the latent representation to encode high-level features, which live in the output of the
#         final CNN layer.
#       - In the decoder, add skips from the code point `z` to each layer; see the skip-VAE by Dieng et al. (2019):
#           https://arxiv.org/pdf/1807.04863.pdf
#         This adds a shorter path that promotes the use of different information (vs. going through the decoder ResNet blocks).
#         Model variant 11 does exactly this.

def _at_least_float32(x: torch.Tensor) -> torch.Tensor:
    """Upcast a half-precision tensor to float32; leave float32 and float64 alone."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x

class Encoder(nn.Module):
    """The encoder of a CVAE: images → `(μ, log σ²)` of the variational posterior qϕ(z|x).

    `cnn`: the convolutional part, ending in a feature map.
    `latent_dim`: the dimension of the latent space.

    The feature map is flattened, and two `Dense` heads compute `μ` and `log σ²` from it. Under mixed precision,
    they come out in float32.
    """
    def __init__(self, cnn: nn.Module, *, latent_dim: int):
        super().__init__()
        self.cnn = cnn
        # No activation function in the output layers - we want arbitrary real numbers as output.
        # The outputs will be interpreted as `(μ, log σ)` for the variational posterior qϕ(z|x).
        # A uniform distribution for these quantities (from the random initialization of the NN)
        # is a good prior for unknown location and scale parameters, see e.g.:
        #   https://en.wikipedia.org/wiki/Principle_of_transformation_groups
        #   https://en.wikipedia.org/wiki/Principle_of_maximum_entropy
        self.z_mean = Dense(units=latent_dim)
        self.z_log_var = Dense(units=latent_dim)

    def forward(self, x: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """`x`: tensor `(N, 1, 28, 28)` → `(mean, logvar)`, each `(N, latent_dim)`, at least float32."""
        h = torch.flatten(self.cnn(x), start_dim=1)
        return _at_least_float32(self.z_mean(h)), _at_least_float32(self.z_log_var(h))

class CodeSkip(LazyLayer):
    """A skip-connection from the code point `z` into a decoder layer, as in the skip-VAE (Dieng et al., 2019).

    Called as `skip(x, z)`: projects `z` by a dense layer, reshapes it to the shape of `x`, and adds it to `x`.
    """
    def __init__(self):
        super().__init__()
        self.weight = nn.parameter.UninitializedParameter()
        self.bias = nn.parameter.UninitializedParameter()

    def _build(self, x: torch.Tensor, z: torch.Tensor) -> None:
        self.target_shape = tuple(x.shape[1:])  # `(C, H, W)` of `x`
        self.weight.materialize((math.prod(x.shape[1:]), z.shape[1]))
        self.bias.materialize((math.prod(x.shape[1:]),))
        glorot_uniform_(self.weight)
        self.bias.zero_()

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return x + F.linear(z, self.weight, self.bias).reshape(x.shape)

class Decoder(nn.Module):
    """The decoder of a CVAE: code points `z` → parameters `P` of the observation model pθ(x|z), one per pixel.

    `cnn_shape`: `(C, H, W)` of the encoder's CNN output. The input stage maps `z` to that shape:
                 a `Dense` layer, a `PReLU`, and a reshape.
    `layers`: the rest, in order. A `CodeSkip` is called as `skip(x, z)`; the others as `layer(x)`.

    Under mixed precision, the output comes out in float32.
    """
    def __init__(self, cnn_shape: typing.Sequence[int], layers: typing.Sequence[nn.Module]):
        super().__init__()
        self.cnn_shape = tuple(cnn_shape)
        self.dense = Dense(units=math.prod(self.cnn_shape))
        self.act = PReLU()
        self.layers = nn.ModuleList(layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """`z`: tensor `(N, latent_dim)` → `P`, tensor `(N, 1, 28, 28)`, at least float32."""
        x = self.act(self.dense(z)).reshape(-1, *self.cnn_shape)
        for layer in self.layers:
            x = layer(x, z) if isinstance(layer, CodeSkip) else layer(x)
        # At least float32, also under mixed precision: the observation model is evaluated in float32.
        return _at_least_float32(x)

def make_codec(variant: int, latent_dim: int) -> typing.Tuple[Encoder, Decoder]:
    """Set up compatible encoder and decoder neural networks for a CVAE for 2D bitmap image data.

    Mainly meant for use by `CVAE.__init__`.

    `variant`: We provide several variants of the CVAE, with different neural network geometries.
               See the source code for details.

    `latent_dim`: The dimension of the latent space of the CVAE.

                  More dimensions means more capacity to capture more explaining factors from the training data.

                  How high the dimension needs to be depends on the dimension of the data manifold,
                  which is in general unknown.

                  If the dimension is too low for the given training data, the CVAE will, essentially,
                  forcibly embed the manifold into `latent_dim` dimensions nevertheless, crumpling it
                  in the process. Then the meaning of each explaining factor (latent coordinate) may
                  vary locally more than it needs to (i.e. the same CVAE architecture could do better
                  if a higher `latent_dim` was used).

                  Note that we have special visualization tools (see the `plotter` module) for
                  a 2D latent space, for working with small toy datasets and for debugging.

                  (But note that even MNIST digits cannot be compressed into just two independent factors.
                   Spectral embeddings indicate that the dimension of the MNIST digits manifold is
                   somewhere near 11.)

    Return value is::

        (encoder, decoder)
    """
    # --------------------------------------------------------------------------------
    # Encoder

    def make_encoder():
        layers = []  # the CNN part, input 28×28×1, in order

        # Data augmentation on GPU (in Keras, it was used automatically in training mode) was very slow,
        # so it was not done. In Keras, these layers did it:
        #   RandomRotation(factor=(-0.05, 0.05), fill_mode="constant", fill_value=0.0)  # 5% = 18°
        #   RandomTranslation(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1), fill_mode="constant", fill_value=0.0)

        if variant == 0:  # classical VAE
            layers.append(Conv2D(filters=32, kernel_size=3, activation="relu",
                                 strides=2, padding="same"))  # 28×28×1 → 14×14×32
            layers.append(Conv2D(filters=64, kernel_size=3, activation="relu",
                                 strides=2, padding="same"))  # 14×14×32 → 7×7×64

        elif variant == 1:  # ResNet attempt 1 (performs about as well as attempt 2)
            layers.append(Conv2D(filters=32, kernel_size=3, activation="relu",
                                 strides=2, padding="same"))                                # 28×28×1 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, bottleneck_factor=1))  # 14×14×32→ 14×14×32
            layers.append(Conv2D(filters=64, kernel_size=3, activation="relu",
                                 strides=2, padding="same"))                                # 14×14×32 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, bottleneck_factor=1))  # 7×7×64 → 7×7×64

        elif variant == 2:  # ResNet attempt 2 - large shallow model, good results
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation="relu",
                                             bottleneck_factor=1))  # 28×28×1 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu",
                                          bottleneck_factor=1))     # 14×14×32→ 14×14×32
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation="relu",
                                             bottleneck_factor=1))  # 14×14×32 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu",
                                          bottleneck_factor=1))     # 7×7×64 → 7×7×64

        elif variant == 3:  # ResNet attempt 3 - default bottleneck factor of 4, smaller model, but more blurred output
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation="relu"))  # 28×28×1 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32→ 14×14×32
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation="relu"))  # 14×14×32 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64

        elif variant == 4:  # ResNet attempt 4
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation="relu"))  # 28×28×1 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32→ 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32→ 14×14×32
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation="relu"))  # 14×14×32 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64

        elif variant == 5:  # ResNet attempt 5
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation="relu",
                                             bottleneck_factor=2))  # 28×28×1 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu",
                                          bottleneck_factor=2))     # 14×14×32 → 14×14×32
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu",
                                          bottleneck_factor=2))     # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation="relu",
                                             bottleneck_factor=2))  # 14×14×32 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu",
                                          bottleneck_factor=2))     # 7×7×64 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu",
                                          bottleneck_factor=2))     # 7×7×64 → 7×7×64

        elif variant == 6:  # ResNet attempt 6 - deeper network (more layers) - very good results
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation="relu",
                                             bottleneck_factor=2))   # 28×28×1 → 14×14×32
            for _ in range(3):
                layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation="relu",
                                              bottleneck_factor=2))  # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation="relu",
                                             bottleneck_factor=2))   # 14×14×32 → 7×7×64
            for _ in range(2):
                layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu",
                                              bottleneck_factor=2))  # 7×7×64 → 7×7×64
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation="relu",
                                          bottleneck_factor=2))  # like previous two, but only the final CNN block should have this name.

        elif variant == 7:  # ResNet attempt 7 - wider network (more channels), 959 348 parameters, 4.4GB total VRAM usage (during training, for complete CVAE)
            # According to He et al. (2015), adding depth to a convolution network beyond a certain
            # (problem-dependent) point, accuracy starts to degrade. Instead, adding width (number of
            # channels, i.e. `filters`) can still increase the capacity of the model usefully.
            #   https://arxiv.org/abs/1502.01852
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(ProjectionBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(ConvolutionBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(ProjectionBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))

        elif variant == 8:  # Dropout experiment - dropout after each spatial level (14×14, 7×7)
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(ProjectionBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))

            layers.append(ConvolutionBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(ProjectionBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(IdentityBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))

        elif variant == 9:  # Dropout experiment 2 - dropout after each ResNet block; test ELBO 1357.8 at 2D, about as variant 7's (runs/2026-12-16-variant-sweep)
            layers.append(ConvolutionBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(ProjectionBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))

            layers.append(ConvolutionBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(ProjectionBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))

        elif variant in (10, 11):  # add another level of feature maps; test ELBO at 2D 1359.3 (10), 1360.1 (11)
            # Level 1 - full spatial resolution, low-level feature map (28×28). (New.)
            #
            # A full bottleneck block is inefficient here at the input side, because we have only one
            # input channel, so the only thing the initial projection can do is to create copies of the
            # same data (introducing 28×28×8 = 6272 mixing coefficients that have no effect on the output).
            #
            # So to slightly optimize performance, let's use two-thirds of a bottleneck block,
            # skipping the initial channel mixer.
            layers.append(Conv2D(filters=16, kernel_size=3, strides=1,
                                 kernel_initializer="he_normal",
                                 padding="same"))
            layers.append(PReLU())
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            layers.append(Conv2D(filters=32, kernel_size=1,
                                 kernel_initializer="he_normal",
                                 padding="same"))
            layers.append(PReLU())
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            # layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))  # for some reason, normalizing here breaks the whole NN (will not train usefully)

            # Then proceed as usual in a ResNet - remix the detected features, at the same number of channels.
            # (AFAIK, the point of remixing at the same spatial resolution is to increase the amount of available nonlinearity.)
            layers.append(IdentityBlock2D(filters=32, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))  # output of level 1

            # Level 2 - spatial downscale and remix, generate mid-level feature map (14×14)
            layers.append(ConvolutionBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=64, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))  # output of level 2

            # Level 3 - spatial downscale and remix, generate high-level feature map (7×7)
            layers.append(ConvolutionBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                             bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=128, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))  # output of level 3

            # Level 4
            # Can't spatially downscale 7×7 any more (reversibly), so we just remix into a higher-dimensional
            # space (more channels) at the same spatial resolution. We already have a lot of channels to use
            # as input, so we hope also this part of the network will learn something useful. :)
            layers.append(ProjectionBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                            bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlock2D(filters=256, kernel_size=3, activation=PReLU,
                                          bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))  # final CNN output

        else:
            raise ValueError(f"Unknown model variant {variant}, see source code for available models")

        # The `Encoder` flattens the CNN output, and computes `(μ, log σ)` from it.
        #
        # TODO: How well does this work without the extra Dense layer? Better; let's drop it!
        #
        # # VRAM saving trick from the Keras example: the encoder has *two* outputs: mean and logvar. Hence,
        # # if we add a small dense layer after the convolutions, and connect that to the outputs, we will have
        # # much fewer trainable parameters (in total) than if we connect the last convolution layer to the outputs
        # # directly. As pointed out by:
        # # https://linux-blog.anracom.com/2022/10/23/variational-autoencoder-with-tensorflow-2-8-xii-save-some-vram-by-an-extra-dense-layer-in-the-encoder/
        # #
        # # Note that this trick only helps if `2 * latent_dim > extra_layer_size`; otherwise the architecture
        # # with the extra layer uses *more* VRAM. However, in that scenario it increases the model capacity slightly
        # # (but in practice we get better results if we add more layers in the convolution part instead of making
        # # this one larger).
        # layers.append(Dense(units=extra_layer_size))
        # layers.append(PReLU())

        return Encoder(nn.Sequential(*layers), latent_dim=latent_dim)

    # --------------------------------------------------------------------------------
    # Decoder

    def make_decoder(cnn_shape):
        layers = []  # after the `Decoder`'s input stage, in order; a `CodeSkip` also receives the code point `z`

        # How well does this work without the extra Dense layer? Better; let's drop it!
        #
        # # Here we add the dense extra layer just for architectural symmetry with the encoder.
        # Dense(units=extra_layer_size), then PReLU(), before the `Decoder`'s input stage

        # The `Decoder`'s input stage maps `z` to the shape of the encoder's CNN output, `cnn_shape`,
        # which depends on the model variant.
        #
        # Now we are at the point of the architecture where we have the Conv2D output,
        # so let's mirror the encoder architecture to return to the input space.
        #
        # Note no activation function in the output layer - we want arbitrary real numbers as output.
        # The output will be interpreted as parameters `P` for the observation model pθ(x|z).
        # Here we want just something convenient that we can remap as necessary.

        if variant == 0:  # Classical VAE
            layers.append(Conv2DTranspose(filters=32, kernel_size=3, activation="relu",
                                          strides=2, padding="same"))  # 7×7×64 → 14×14×32
            layers.append(Conv2DTranspose(filters=1, kernel_size=3, strides=2,
                                          padding="same"))             # 14×14×32 → 28×28×1

        elif variant == 1:  # ResNet attempt 1 (performs about as well as attempt 2)
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, bottleneck_factor=1))  # 7×7×64 → 7×7×64
            layers.append(Conv2DTranspose(filters=32, kernel_size=3, activation="relu",
                                          strides=2, padding="same"))                                # 7×7×64 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, bottleneck_factor=1))  # 14×14×32 → 14×14×32
            layers.append(Conv2DTranspose(filters=1, kernel_size=3,
                                          strides=2, padding="same"))                                # 14×14×32 → 28×28×1

        elif variant == 2:  # ResNet attempt 2 - large shallow model, good results
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu",
                                                   bottleneck_factor=1))     # 7×7×64 → 7×7×64
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                      bottleneck_factor=1))  # 7×7×64 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                   bottleneck_factor=1))     # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3,
                                                      bottleneck_factor=1))  # 14×14×32 → 28×28×1

        elif variant == 3:  # ResNet attempt 3 - default bottleneck factor of 4, smaller model, but more blurred output
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3, activation="relu"))  # 7×7×64 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3))                      # 14×14×32 → 28×28×1

        elif variant == 4:  # ResNet attempt 4
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu"))     # 7×7×64 → 7×7×64
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3, activation="relu"))  # 7×7×64 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu"))     # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3))                      # 14×14×32 → 28×28×1

        elif variant == 5:  # ResNet attempt 5
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu",
                                                   bottleneck_factor=2))          # 7×7×64 → 7×7×64
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu",
                                                   bottleneck_factor=2))          # 7×7×64 → 7×7×64
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                      bottleneck_factor=2))       # 7×7×64 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                   bottleneck_factor=2))          # 14×14×32 → 14×14×32
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                   bottleneck_factor=2))          # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3))  # 14×14×32 → 28×28×1

        elif variant == 6:  # ResNet attempt 6 - deeper network (more layers) - very good results
            for _ in range(3):
                layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation="relu",
                                                       bottleneck_factor=2))      # 7×7×64 → 7×7×64
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                      bottleneck_factor=2))       # 7×7×64 → 14×14×32
            for _ in range(3):
                layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation="relu",
                                                       bottleneck_factor=2))      # 14×14×32 → 14×14×32
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3))  # 14×14×32 → 28×28×1

        elif variant == 7:  # ResNet attempt 7 - wider network (more channels), 755 810 parameters, 4.4GB total VRAM usage (during training, for complete CVAE)
            layers.append(IdentityBlockTranspose2D(filters=256, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ProjectionBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(IdentityBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ConvolutionBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                      bottleneck_factor=2))
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ProjectionBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3,
                                                      bottleneck_factor=2))

        elif variant == 8:  # Dropout experiment - dropout after each spatial level (14×14, 7×7)
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=256, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ProjectionBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(IdentityBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ConvolutionBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                      bottleneck_factor=2))

            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ProjectionBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3,
                                                      bottleneck_factor=2))

        elif variant == 9:  # Dropout experiment 2 - dropout after each ResNet block; test ELBO 1357.8 at 2D, about as variant 7's (runs/2026-12-16-variant-sweep)
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=256, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(ProjectionBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                      bottleneck_factor=2))

            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(ProjectionBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=1, kernel_size=3,
                                                      bottleneck_factor=2))

        elif variant == 10:
            # Level 4
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=256, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(ProjectionBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))

            # Level 3
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=64, kernel_size=3,
                                                      bottleneck_factor=2))

            # Level 2
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3,
                                                      bottleneck_factor=2))

            # Level 1
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))

            # The inverse of the final two-thirds of a bottleneck block:
            # layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            layers.append(Conv2DTranspose(filters=16, kernel_size=1,
                                          kernel_initializer="he_normal",
                                          padding="same"))
            layers.append(PReLU())
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            layers.append(Conv2DTranspose(filters=1, kernel_size=3, strides=1,
                                          kernel_initializer="he_normal",
                                          padding="same"))
            layers.append(PReLU())

        elif variant == 11:  # Otherwise like 10, but with extra skip-connections. Test ELBO 1360.1 at 2D, 1524.8 at 20D.
            # Inspired by skip-VAE of Dieng et al. (2019); connect the code point `z` to the input of each decoder layer.
            #     https://arxiv.org/pdf/1807.04863.pdf
            # As to how to connect it when we don't use a conditional decoder that can accept concatenated inputs
            # (like the Gated PixelCNN of van den Oord et al., used in the original study), see the code by Dieng et al.:
            #     https://github.com/yoonkim/skip-vae/blob/master/models_img_skip.py
            # Especially, see the `MLPVAE`, which just projects by a `torch.nn.Linear` layer (a `Dense` with default
            # settings), and then adds the result to `x`, much like a residual connection.
            #
            # So we're essentially just setting up classical residual connections. However, by connecting them
            # directly to the decoder inputs (code point `z`), this path is shorter, and thus promotes the use
            # of different information than the residual path through the ResNet blocks.
            #
            # As for the PixelCNN (not used here), see van den Oord et al. (2016):
            #  https://arxiv.org/abs/1606.05328
            #
            # `CodeSkip` is that: a `Dense` from `z`, reshaped to the shape of `x`, and added to `x`.

            # Level 4
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=256, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=256, rate=dropout_fraction))
            layers.append(ProjectionBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                     bottleneck_factor=2))

            # Level 3
            layers.append(CodeSkip())
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=128, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=128, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=64, kernel_size=3,
                                                      bottleneck_factor=2))

            # Level 2
            layers.append(CodeSkip())
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=64, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))
            layers.append(GNDropoutRegularization(groups=64, rate=dropout_fraction))
            layers.append(ConvolutionBlockTranspose2D(filters=32, kernel_size=3,
                                                      bottleneck_factor=2))

            # Level 1
            layers.append(CodeSkip())
            layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(IdentityBlockTranspose2D(filters=32, kernel_size=3, activation=PReLU,
                                                   bottleneck_factor=2))

            # The inverse of the final two-thirds of a bottleneck block:
            # layers.append(GNDropoutRegularization(groups=32, rate=dropout_fraction))
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            layers.append(Conv2DTranspose(filters=16, kernel_size=1,
                                          kernel_initializer="he_normal",
                                          padding="same"))
            layers.append(PReLU())
            layers.append(SpatialDropout2D(rate=dropout_fraction))
            layers.append(Conv2DTranspose(filters=1, kernel_size=3, strides=1,
                                          kernel_initializer="he_normal",
                                          padding="same"))
            layers.append(PReLU())

        else:
            raise ValueError(f"Unknown model variant {variant}, see source code for available models")

        return Decoder(cnn_shape, layers)

    encoder = make_encoder()
    with torch.no_grad():  # shape the encoder's layers, and find the shape of its CNN output
        cnn_shape = tuple(encoder.cnn(torch.zeros(1, 1, 28, 28)).shape[1:])
    decoder = make_decoder(cnn_shape)
    with torch.no_grad():
        decoder(torch.zeros(1, latent_dim))
        encoder(torch.zeros(1, 1, 28, 28))  # and the encoder's heads
    return encoder, decoder


class CVAE(nn.Module):
    """Convolutional variational autoencoder.

    `latent_dim`: the dimension of the latent space; see `make_codec`.
    `variant`: which neural network geometry to use; see `make_codec`.
    `observation_model`: the observation model pθ(x|z), one of:
        `"continuous_bernoulli"`: continuous Bernoulli (Loaiza-Ganem & Cunningham, 2019), for grayscale data in [0, 1].
        `"discrete_bernoulli"`: discrete Bernoulli, the classical VAE's, for data binarized to {0, 1}.
                                See `util.preprocess_images` for the binarization.

    The model is built, and its weights initialized, on construction.

    Encoding takes pixel data `x` → parameters of variational posterior qϕ(z|x), namely `(μ, log σ)`
    for a multivariate, diagonal Gaussian. Reparameterization takes those parameters and yields a
    code point `z`. The code point is chosen stochastically, by drawing one sample from qϕ(z|x).

    Decoding takes a code point `z` → parameters of observation model pθ(x|z), one value per pixel.
    Applying a sigmoid to this yields the λ parameter of the continuous Bernoulli distribution
    (or the probability parameter of the discrete one), which can be used as the pixel brightness as-is.

    The tensor layout is NCHW; an image batch is `(N, 1, 28, 28)`.

    To encode x → z::

        model.eval()  # inference mode: dropout off
        mean, logvar = model.encoder(x)  # compute code distribution parameters for given `x`
        eps, z = model.reparameterize(mean, logvar)  # draw a single sample from the code distribution

    To decode z → xhat::

        xhat = model.sample(z)

    To train, see `train_step` and `test_step`. Save with `save`, load with `CVAE.load`.
    """

    observation_models = ("continuous_bernoulli", "discrete_bernoulli")

    def __init__(self, *, latent_dim: int = 2, variant: int = 7, observation_model: str = "continuous_bernoulli"):
        super().__init__()
        if observation_model not in self.observation_models:
            raise ValueError(f"Expected `observation_model` to be one of {self.observation_models}, got '{observation_model}'")
        self.latent_dim = latent_dim
        self.variant = variant
        self.observation_model = observation_model
        self.encoder, self.decoder = make_codec(variant, latent_dim)

    def get_config(self) -> typing.Dict[str, typing.Any]:
        """The constructor arguments of this instance, as a `dict`."""
        # The `variant` parameter specifies which actual NN structure is instantiated by our constructor.
        # Once a given `variant` value has been used in a version pushed to GitHub, it should be treated as part of the public API.
        # That is, for backward compatibility, it should forever refer to that NN structure, so that future versions can load old checkpoints.
        return {"latent_dim": self.latent_dim,
                "variant": self.variant,
                "observation_model": self.observation_model}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Send data batch `x` on a full round-trip through the autoencoder."""
        # See `elbo_loss` for a detailed explanation of the internals.
        # encode to latent representation
        mean, logvar = self.encoder(x)  # compute code distribution parameters for given `x`
        eps, z = self.reparameterize(mean, logvar)  # draw a single sample from the code distribution
        # decode from latent representation
        xhat = self.sample(z)
        return xhat

    # --------------------------------------------------------------------------------
    # Training and testing

    def train_step(self, x: torch.Tensor, optimizer: torch.optim.Optimizer, *,
                   amp_dtype: typing.Optional[torch.dtype] = None,
                   scaler: typing.Optional[torch.amp.GradScaler] = None) -> torch.Tensor:
        """Execute one training step, computing and applying gradients via backpropagation.

        Puts the model in training mode.

        `x`: tensor of shape `(N, 1, 28, 28)`; data batch of grayscale pictures
        `optimizer`: the optimizer to step.
        `amp_dtype`: `None` (default) for float32, or `torch.float16` or `torch.bfloat16` for mixed precision.
                     The ELBO is computed in float32 either way.
        `scaler`: gradient scaler for float16. Required with `torch.float16`; leave as `None` otherwise.

        Returns the loss (the negative ELBO), detached.
        """
        if (amp_dtype == torch.float16) != (scaler is not None):
            raise ValueError("Expected a `scaler` when `amp_dtype` is `torch.float16`, and none otherwise")
        self.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            loss = elbo_loss(self, x)
        if scaler is not None:  # float16 needs loss scaling to keep small gradients from underflowing
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def test_step(self, x: torch.Tensor, *, amp_dtype: typing.Optional[torch.dtype] = None) -> torch.Tensor:
        """Compute the loss (the negative ELBO) of a batch, in inference mode.

        Puts the model in inference mode, so dropout is off.

        `x`, `amp_dtype`: as in `train_step`.
        """
        self.eval()
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            return elbo_loss(self, x)

    # --------------------------------------------------------------------------------
    # Batched inference

    @property
    def device(self) -> torch.device:
        """The device the model's parameters are on."""
        return next(self.parameters()).device

    @torch.no_grad()
    def _batched_inference(self, f: typing.Callable, x, batch_size: int):
        with eval_mode(self):
            outs = [f(batch.to(self.device)) for batch in torch.split(torch.as_tensor(x), batch_size)]
        if isinstance(outs[0], tuple):
            return tuple(torch.cat(parts) for parts in zip(*outs))
        return torch.cat(outs)

    def encode(self, x, *, batch_size: int = 1024) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Encode a dataset into `(mean, logvar)`, in batches, in inference mode.

        `x`: array or tensor of shape `(N, 1, 28, 28)`, on any device; for example, a whole dataset.
        `batch_size`: how many images to send to the model's device at a time.

        Returns tensors of shape `(N, latent_dim)`, on the model's device. Leaves the model's mode as it was.
        """
        return self._batched_inference(self.encoder, x, batch_size)

    def predict(self, x, *, batch_size: int = 1024) -> torch.Tensor:
        """Send a dataset on a full round-trip through the autoencoder, in batches, in inference mode.

        Arguments as in `encode`. Returns a tensor of shape `(N, 1, 28, 28)`, on the model's device.
        Leaves the model's mode as it was.
        """
        return self._batched_inference(self, x, batch_size)

    # --------------------------------------------------------------------------------
    # Other custom methods, specific to a CVAE.

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Map code distribution parameters to a code point stochastically.

        (μ, log σ) → z

        Draw a single noise sample `ε`; return `(ε, z)`.

        This is the reparameterization trick, isolating the stochasticity of `z`
        into a non-parametric noise variable `ε`. Writing `z = g(μ(ϕ, x), [log σ](ϕ, x), ε)`
        allows keeping the transformation `g` deterministic, thus allowing backpropagation
        through graph nodes involving `z`.
        """
        # The noise sample is drawn from a unit spherical Gaussian N(μ=0, σ=1), distinct from the latent prior.
        eps = torch.randn_like(mean)
        z = eps * torch.exp(logvar * .5) + mean
        return eps, z

    def sample(self, z: typing.Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample from the observation model pθ(x|z), returning the pixel-wise means.

        `z`: tensor of size `(batch_size, latent_dim)`.
             If not specified, a batch of 100 random samples is returned.
        """
        if z is None:
            # Sample the code points from the latent prior.
            z = torch.randn(100, self.latent_dim, device=self.device)
        P = self.decoder(z)
        lam = torch.sigmoid(P)  # probability for discrete Bernoulli; λ parameter of continuous Bernoulli
        # For the discrete Bernoulli distribution, the mean is the same as the Bernoulli parameter,
        # which is the same as the probability of the output taking on the value 1 (instead of 0).
        # For the continuous Bernoulli distribution, we just return λ as-is (works fine as output in practice).
        return lam

    # --------------------------------------------------------------------------------
    # Save/load

    def save(self, path: typing.Union[str, pathlib.Path]) -> None:
        """Save the model's configuration and weights to `path`, for `CVAE.load`."""
        torch.save({"config": self.get_config(),
                    "state_dict": self.state_dict()},
                   pathlib.Path(path).expanduser())

    @classmethod
    def load(cls, path: typing.Union[str, pathlib.Path], *, map_location=None) -> "CVAE":
        """Load a model saved by `save`.

        `map_location`: as in `torch.load`; e.g. `"cpu"` to load a model saved on a GPU into main memory.
        """
        data = torch.load(pathlib.Path(path).expanduser(), map_location=map_location, weights_only=True)
        model = cls(**data["config"])
        model.load_state_dict(data["state_dict"])
        return model.to(next(iter(data["state_dict"].values())).device)

# --------------------------------------------------------------------------------
# Loss function (and its helpers)

# Where the `log_normal_pdf` formula comes from: recall the PDF of the normal distribution:
#   N(x; μ, σ) := (1 / (σ √(2π))) exp( -(1/2) * ((x - μ) / σ)² )
# where
#   mean := μ,
#   var := σ²,  logvar := log σ²
#
# We have
#   N(x; μ, σ)  = (1 / (exp(log σ) exp(log √(2π)))) exp( -(1/2) * ((x - μ) / σ)² )    [a = exp(log(a))]
#               = exp(-log σ) exp(-log √(2π)) exp( -(1/2) * ((x - μ) / σ)² )          [1 / exp(a) = exp(a)^(-1) = exp(-a)]
#               = exp( -log σ - log(√(2π)) - (1/2) * ((x - μ) / σ)² )                 [exp(a) exp(b) = exp(a + b)]
#               = exp( -log σ - (1/2) log(2π) - (1/2) * ((x - μ) / σ)² )              [log(a**b) = b log(a)]
#               = exp( -log σ - (1/2) log(2π) - (1/2) * (x - μ)² / σ² )
#               = exp( -log σ - (1/2) log(2π) - (1/2) * (x - μ)² / exp(log σ²) )
#               = exp( -log σ - (1/2) log(2π) - (1/2) * (x - μ)² * exp(-log σ²) )
#               = exp( -log σ - (1/2) log(2π) - (1/2) * (x - μ)² * exp(-logvar) )
#               = exp( -log(√(σ²)) - (1/2) log(2π) - (1/2) * (x - μ)² * exp(-logvar) )
#               = exp( -(1/2) log(σ²) - (1/2) log(2π) - (1/2) * (x - μ)² * exp(-logvar) )
#               = exp( -(1/2) logvar - (1/2) log(2π) - (1/2) * (x - μ)² * exp(-logvar) )
#               = exp( -(1/2) [logvar + log(2π) + (x - μ)² * exp(-logvar)] )
#
# Therefore,
#   log N(x; μ, σ) = -(1/2) [logvar + log(2π) + (x - μ)² * exp(-logvar)]
# as claimed.
#
# Note that since we have defined the reparameterization as
#   z = mean + eps * exp(logvar / 2)
# inverting yields
#   eps = (z - mean) * exp(-logvar / 2)
# and
#   eps² = (z - mean)² * exp(-logvar)
# so calling log_normal_pdf(z, mean, logvar) actually yields
#   sum_i(-0.5 * (eps_i**2 + logvar + log2pi))
# which matches Kingma and Welling (2019, algorithm 2).
#
# Note this is a multivariate gaussian with diagonal covariance, and we sum the logs,
# hence we take the product of the marginal probability densities of each component,
# thus yielding the probability at point `x` (just one real number... for each input in the batch).
def log_normal_pdf(x, mean, logvar, raxis=1):
    """Compute the logarithm of the normal distribution probability density.

    This is a multivariate product of `d` gaussians, with diagonal covariance.

    `x`: tensor of shape [N, d]; point(s) to evaluate the log-PDF at
    `mean`: tensor of shape [d]; `μ` for each dimension
    `logvar`: tensor of shape [d]; `log σ` for each dimension
    `raxis`: axis to reduce over (dimensions)
    """
    log2pi = math.log(2 * math.pi)
    return torch.sum(-0.5 * ((x - mean)**2 * torch.exp(-torch.as_tensor(logvar)) + logvar + log2pi),
                     dim=raxis)

def cont_bern_log_norm(lam, l_lim=0.49, u_lim=0.51):
    """Compute the log normalizing constant of a continuous Bernoulli distribution.

    Returns the log normalizing constant for lam in (0, l_lim) U (u_lim, 1) and
    a Taylor approximation in [l_lim, u_lim] (there is a singularity in the
    general formula at lam=0.5).

    Numerically stable formulation.

    Taken from the GitHub repo for the paper by Loaiza-Ganem and Cunningham (2019):
        https://github.com/cunningham-lab/cb_and_cc
    """
    # cut_lam below might appear useless, but it is important to not evaluate log_norm near 0.5
    # as torch.where evaluates both options, regardless of the value of the condition.
    # (In the gradient, too: a NaN in the unused branch would poison it.)
    outside = (lam < l_lim) | (lam > u_lim)
    cut_lam = torch.where(outside, lam, l_lim * torch.ones_like(lam))
    log_norm = torch.log(torch.abs(2.0 * torch.atanh(1 - 2.0 * cut_lam))) - torch.log(torch.abs(1 - 2.0 * cut_lam))
    taylor = math.log(2.0) + 4.0 / 3.0 * (lam - 0.5)**2 + 104.0 / 45.0 * (lam - 0.5)**4
    return torch.where(outside, log_norm, taylor)

def log_px_z(model, x, z):
    """Compute observation log-likelihood `log pθ(x|z)`.

    Note this is a probability density, which can be larger than unity,
    so the logarithm may be positive (and large).

    `model`: the `CVAE`. Its `observation_model` chooses the distribution.
    `x`: tensor of shape (N, 1, 28, 28); data batch of grayscale pictures
         (the observation whose log-likelihood to compute)
    `z`: tensor of shape (N, latent_dim); data batch of code points
         corresopnding to `x` (drawn from variational posterior;
         get them by encoding `x` and reparameterizing)
    """
    # Many tutorial implementations are unnecessarily confusing here; logits and the binary cross-entropy
    # are a sideshow, specific to the discrete Bernoulli observation model of the classic VAE, which
    # doesn't even make sense for continuous (grayscale) data. Hence many tutorials unnecessarily
    # binarize the input data to make it fit the discrete observation model, which hurts quality.
    # (Not to mention that then, if as is customary, the decoder returns the pixelwise means as the
    # decoded output, the resulting picture is not even a valid sample from the chosen observation model.)
    #
    # It is correct that even in the general case, we do want to minimize cross-entropy, but the ELBO is
    # easier to understand without introducing this extra concept.
    #
    # See e.g. Wikipedia on cross-entropy:
    #    https://en.wikipedia.org/wiki/Cross_entropy
    #
    # How to compute pθ(x|z) in general, for any VAE: take the observation parameters P computed by
    # P = NN_dec(θ, z) at the sampled z (thus accounting for the dependence on z), and evaluate the
    # known function pθ(x|z) (parameterized by P and x) with those parameters P at the input x.
    #
    # Note that unlike in a classical AE, in a VAE the decoded output is not directly x-hat (i.e. an
    # approximation of the input data point), but parameters for a distribution that can be used to
    # compute x-hat. Strictly, in a VAE, x-hat is a (pixelwise) distribution. Many VAE implementations
    # return the pixelwise means of that distribution as the decoded picture.
    #
    # For more details, see the VAE tutorial paper by Kingma and Welling (2019, algorithm 2).
    P = model.decoder(z)  # float32, also under autocast
    with torch.autocast(device_type=P.device.type, enabled=False):  # the density in float32, whatever the caller's precision
        return _log_px_z(model.observation_model, _at_least_float32(x), P)

def _log_px_z(observation_model, x, P):

    # Evaluate a single-sample Monte Carlo (MC) estimate of the ELBO.
    #
    # We basically need the logarithms of the three probabilities pθ(x|z) (observation model),
    # pθ(z) (latent prior), and qϕ(z|x) (variational posterior), evaluated for the current model (θ, ϕ),
    # at the input x and the corresponding encoded z. The encoded z is sampled from qϕ(z|x), which is
    # available for the current iterate of the variational parameters ϕ.
    #
    # IMPORTANT for consistency: We use the *input* x and the *sampled* z in all terms of the MC estimate.
    # This is because we are evaluating the ELBO at the input x.
    #
    # For example, evaluating the latent prior at the sampled z gives the probability that the prior pθ(z)
    # assigns to the z drawn from the approximate posterior qϕ(z|x).
    #
    # In the observation term pθ(x|z), our z sample (which the observation is conditioned on) is drawn from
    # qϕ(z|x), which in turn is conditioned on the input x.
    #
    if observation_model == "discrete_bernoulli":
        # Discrete Bernoulli, the classical VAE's, as the original tutorial implementations did it: the decoder
        # output is the logits, and log pθ(x|z) is the negative binary cross-entropy. For binarized data.
        #
        # Computing pθ(x|z) ourselves explicitly would read:
        #   p = torch.sigmoid(P)  # interpret decoder output as logits; map into probabilities
        #   p = torch.clamp(p, 1e-4, 1 - 1e-4)  # avoid log(0)
        #   logpx_z = x * torch.log(p) + (1 - x) * torch.log(1 - p)
        # but from the logits, PyTorch computes it without the clamp, and without the loss of precision near 0 and 1.
        logpx_z = -F.binary_cross_entropy_with_logits(P, x, reduction="none")  # log pθ(x|z) (observation model)
        return torch.sum(logpx_z, dim=[1, 2, 3])

    # Continuous Bernoulli - add a log-normalizing constant to make the probability distribution sum to 1,
    # when x is continuous in the interval [0, 1] (instead of discrete in the set {0, 1}).
    #
    # Note the output is now the parameter λ of the continuous Bernoulli distribution, not directly a
    # probability; and the mean of the continuous Bernoulli distribution is also different from λ.
    # Still, in practice λ works well as-is as a deterministic output value for the decoder.
    #
    # As for how to apply the normalization constant, see the original implementation by Loaiza-Ganem
    # and Cunningham: https://github.com/cunningham-lab/cb_and_cc/blob/master/cb/cb_vae_mnist.ipynb
    lam = torch.sigmoid(P)  # interpret decoder output as logits; map into λ parameter of continuous Bernoulli

    # log PDF of continuous Bernoulli
    lam = torch.clamp(lam, 1e-4, 1 - 1e-4)  # avoid log(0)
    logpx_z = x * torch.log(lam) + (1 - x) * torch.log(1 - lam) + cont_bern_log_norm(lam)  # log pθ(x|z) (observation model)

    # multivariate (pixels of `x`)
    # sum of logs = log of product of pixelwise probability densities
    #             = joint log-probability for independently distributed pixels
    return torch.sum(logpx_z, dim=[1, 2, 3])  # log pθ(x|z) (observation model)


def elbo_loss(model, x):
    """VAE loss function: negative of the ELBO (evidence lower bound), for a data batch `x`.

    Evaluated by drawing a single-sample Monte Carlo estimate. Kingma and Welling (2019) note
    that this yields an unbiased estimator for the expectation that appears in the ELBO formula.

    Note that we can't use any expensive methods here, because this runs in the inner loop of the
    NN optimization.

    The encoder and decoder run in whatever precision the caller's `torch.autocast` sets; the
    probability densities are evaluated in float32.
    """
    # Without explanation this calculation is overly magic, so let's comment step by step.

    # Encode the input data (pixels) into parameters for the variational posterior qϕ(z|x):
    #   x → NN_enc(ϕ, x) = (μ(ϕ, x), log σ(ϕ, x))
    # Here ϕ are the encoder NN coefficients.
    #
    # Note the output dimensionality; the encoder converts from the raw data space to the latent space.
    # Both `mean` and `logvar` have `latent_dim` components, so we output `2 * latent_dim` components.
    #
    # We must emphasize that unlike in the classical AE, in a VAE the encoder output is not a single encoded
    # data point z, but rather, parameters for a distribution qϕ(z|x), which for the given x, represents
    # the distribution of such points z.
    mean, logvar = model.encoder(x)  # float32, also under autocast

    # We could use multiple-sample Monte Carlo; see `negative_log_likelihood` for how to average the samples
    # correctly (we're dealing with log-probabilities, and expectation doesn't commute with log).
    #
    # Using more than one sample multiplies the computational cost, but usually increases quality only slightly.
    # At least qualitatively, it seems it is more cost-efficient (for test-set ELBO gain per unit of wall time
    # spent in training) to just use a larger dataset instead of improving the sampling here.
    #
    # Note that the expectation of a normally distributed variable, such as the latent point z, is just its
    # mean. So why do we need `logvar` at all - why don't we just use `mean` as an exact estimate of the
    # expectation of z ~ qϕ(z|x), since in the ELBO, all we actually want is an expectation?
    #
    # An important reason is that we are not just evaluating `z`; we must evaluate all terms of the ELBO consistently.
    # A Monte Carlo point estimate is a computationally efficient way to achieve this consistency.

    # Sample the variational posterior qϕ(z|x) to obtain *a* latent point z corresponding to the input x.
    # That is, draw a single sample z ~ qϕ(z|x), using a single noise sample ε ~ p(ε) and the deterministic
    # reparameterization transformation z = g(ε, ϕ, x).
    #
    # In the implementation, actually z = g(μ, log σ); the dependencies on ϕ and x have been absorbed into
    # μ(ϕ, x) and log σ(ϕ, x). The `reparameterize` function internally draws the noise sample ε, so we
    # don't need to supply it here.
    #
    # We choose our class of variational posteriors (which we optimize over) as factorized Gaussian,
    # mainly for convenience. Thus we interpret the (initially arbitrary) numbers coming from the encoder
    # as (μ, log σ) for a factorized Gaussian, and plug them in in those roles.
    #
    # Note that initially, the encoder output is essentially just `2 * latent_dim` arbitrary real numbers.
    # The encoder itself does not know the meaning of its outputs. That meaning is established *here*,
    # by the training process. *Because* we use the encoder outputs as (μ, log σ), the training process
    # adjusts the encoder coefficients so that those numbers actually become to represent (i.e. converge
    # to reasonable values for) (μ, log σ).
    #
    # (Let that sink in for a moment: the training process guides some arbitrary outputs to "magically"
    # become what we wanted them to represent. As always, the magic is an illusion; essentially, this
    # setup is no different from a classical optimization problem, say, over polynomials. We fix the
    # structure of a computational algorithm (which is now much more complex than a single polynomial)
    # and then optimize to find good values for its coefficients. The structure of the algorithm
    # fixes the meaning of the coefficients. Only humans see the meaning; the optimizer sees just
    # a vector of coefficients, which it tunes in order to improve the value of the objective function.)
    #
    # Finally, we re-emphasize that z is encoded stochastically. Even feeding in the same x produces
    # a different z each time (for each MC sample), since z is sampled from the variational posterior.
    eps, z = model.reparameterize(mean, logvar)

    # Decode the sampled `z`, obtain parameters (at each pixel) for observation model pθ(x|z):
    #   z → NN_dec(θ, z) = P(θ, z)
    # Here θ are the decoder NN coefficients. In our implementation, the observation model
    # takes just one parameter (per pixel), P.
    #
    # Note the output dimensionality: the decoder maps a latent point z (a point, not a distribution!)
    # back to the raw data space (pixel space). Since we work with grayscale pictures, the output has
    # one P value per pixel.
    #
    # We implement the classic VAE: we choose our class of observation models as factorized Bernoulli
    # (pixel-wise). Thus we interpret the (again, initially arbitrary) numbers coming from the decoder
    # as logits for a factorized Bernoulli distribution, and plug them in in that role.
    #
    logpx_z = log_px_z(model, x, z)

    # We choose the latent prior pθ(z) to be a spherical unit Gaussian, N(μ=0, σ=1).
    # Note this spherical unit Gaussian is distinct from the one we used for the noise variable ε.
    # Note also the function `log_normal_pdf` takes `log σ`, not bare `σ`.
    with torch.autocast(device_type=z.device.type, enabled=False):
        logpz = log_normal_pdf(z, 0., 0.)                    # log pθ(z)   (latent prior, at *sampled* z)

        logqz_x = log_normal_pdf(z, mean, logvar)            # log qϕ(z|x) (variational posterior)

    # Finally, evaluate the ELBO. We have
    #
    #   ELBO[θ,ϕ](x) := E[qϕ(z|x)] [log pθ(x,z) - log qϕ(z|x)]
    #                 = E[qϕ(z|x)] [log (pθ(x|z) pθ(z)) - log qϕ(z|x)]       (rewrite joint probability)
    #                 = E[qϕ(z|x)] [log pθ(x|z) + log pθ(z) - log qϕ(z|x)]   (log arithmetic)
    #                 = E[p(ε)] [log pθ(x|z) + log pθ(z) - log qϕ(z|x)]      (reparameterization trick)
    #                 ≃ log pθ(x|z) + log pθ(z) - log qϕ(z|x)
    #
    # where E[var][expr] is the expectation, and the simeq symbol ≃ denotes that one side
    # (here the right-hand side) is an unbiased estimator of the other side. The definition
    # on the first line is sometimes called the *joint-contrastive* form of the ELBO.
    #
    # The last line above is the one that is easily computable. For understanding how the ELBO works,
    # consider an alternative form:
    #
    #   ELBO[θ,ϕ](x) ≡ E[qϕ(z|x)] [log pθ(x,z) - log qϕ(z|x)]
    #                = E[qϕ(z|x)] [log (pθ(x|z) pθ(z)) - log qϕ(z|x)]
    #                = E[qϕ(z|x)] [log pθ(x|z) - [log qϕ(z|x) - log pθ(z)]]
    #                ≡ E[qϕ(z|x)] [log pθ(x|z)] - DKL(qϕ(z|x) ‖ pθ(z))
    #
    # where DKL is the Kullback--Leibler divergence. So the above expression is the sum of
    # a reconstruction quality term (expectation, with z drawn from qϕ(z|x), of the log-likelihood
    # of the input x, given the code z) and a regularization term (KL divergence of qϕ(z|x) from the
    # latent *prior*). This is the *prior-contrastive* form of the ELBO.
    #
    # On the other hand, by rewriting the joint probability the other way, we have also
    #
    #   ELBO[θ,ϕ](x) ≡ E[qϕ(z|x)] [log pθ(x,z) - log qϕ(z|x)]
    #                = E[qϕ(z|x)] [log (pθ(x) pθ(z|x)) - log qϕ(z|x)]
    #                = E[qϕ(z|x)] [log pθ(x) - [log qϕ(z|x) - log pθ(z|x)]]
    #                = E[qϕ(z|x)] [log pθ(x)] - E[qϕ(z|x)] [log qϕ(z|x) - log pθ(z|x)]]
    #                ≡ E[qϕ(z|x)] [log pθ(x)] - DKL(qϕ(z|x) ‖ pθ(z|x))
    #                ≡ log pθ(x) - DKL(qϕ(z|x) ‖ pθ(z|x))
    #
    # which, since  DKL ≥ 0,  highlights two important facts. First,
    #
    #   ELBO[θ,ϕ](x) ≤ log pθ(x)
    #
    # for all θ,ϕ; and secondly, the tightness of this inequality depends on how close the
    # approximate variational posterior qϕ(z|x) is to the unknown true *posterior* pθ(z|x).
    # So maximizing the ELBO over distributions qϕ(z|x), we should find the optimal qϕ(z|x),
    # which approximates pθ(z|x) best, within our chosen class of distributions qϕ(z|x).
    #
    # Finally, keep in mind that for a continuous distribution p(x), the ELBO may actually take on
    # positive values, because p(x) is then a probability *density*, which may in general exceed 1.
    elbo = torch.mean(logpx_z + logpz - logqz_x)

    return -elbo  # with sign flipped → ELBO loss
