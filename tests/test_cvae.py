"""The CVAE: the network geometries, the ELBO and its densities, training, and saving."""

import math
import pathlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from randomthought.cvae import (CVAE, CodeSkip, make_codec,
                                cont_bern_log_norm, log_normal_pdf, log_px_z, elbo_loss)

from conftest import DATA, REFERENCE_RECORD

def count(module):
    return sum(p.numel() for p in module.parameters())

# --------------------------------------------------------------------------------
# Network geometry

@pytest.mark.parametrize("variant", range(12))
def test_every_variant_builds(variant):
    torch.manual_seed(0)
    encoder, decoder = make_codec(variant, latent_dim=3)
    encoder.eval()
    decoder.eval()
    mean, logvar = encoder(torch.rand(5, 1, 28, 28))
    assert mean.shape == logvar.shape == (5, 3)
    P = decoder(mean)
    assert P.shape == (5, 1, 28, 28)
    assert mean.dtype == logvar.dtype == P.dtype == torch.float32

def test_unknown_variant():
    with pytest.raises(ValueError):
        make_codec(12, latent_dim=2)

def test_variant7_has_the_parameter_count_keras_reported():
    """The CNN bodies of variant 7 against the parameter counts Keras reported for it, recorded in a comment in
    `cvae.py`: 959 348 in the encoder and 755 810 in the decoder.

    Those were counted at latent_dim 2, with a 16-unit dense layer and its PReLU on each side of the code, which
    have since been removed. Taking away the layers outside the CNN bodies:

        encoder: 959 348 − (12544·16 + 16) − 16 − 2·(16·2 + 2)            = 758 544
                           (dense to 16, its PReLU, the two heads)
        decoder: 755 810 − (16·2 + 16) − 16 − (16·12544 + 12544) − 12544 = 529 954
                           (dense to 16, its PReLU, dense to the CNN's shape, its PReLU)

    where 12544 = 7·7·256 is the size of the CNN output. Every one of these is counted the Keras way, with one
    PReLU slope per element, so this pins the layer shapes, the PReLUs included.
    """
    encoder, decoder = make_codec(7, latent_dim=2)
    assert count(encoder.cnn) == 758_544
    assert count(decoder.layers) == 529_954
    assert count(decoder.act) == 12_544
    assert decoder.cnn_shape == (256, 7, 7)

def test_variant11_connects_the_code_point_to_three_decoder_levels():
    model = CVAE(latent_dim=20, variant=11)
    skips = [layer for layer in model.decoder.layers if isinstance(layer, CodeSkip)]
    assert [tuple(skip.weight.shape) for skip in skips] == [(128 * 7 * 7, 20), (64 * 14 * 14, 20), (32 * 28 * 28, 20)]

# --------------------------------------------------------------------------------
# The densities

def test_log_normal_pdf_against_torch_distributions():
    torch.manual_seed(0)
    x, mean, logvar = torch.randn(3, 10, 4, dtype=torch.float64)
    expected = torch.distributions.Normal(mean, torch.exp(0.5 * logvar)).log_prob(x).sum(dim=1)
    assert torch.allclose(log_normal_pdf(x, mean, logvar), expected)
    assert torch.allclose(log_normal_pdf(x, 0., 0.), torch.distributions.Normal(0., 1.).log_prob(x).sum(dim=1))

def test_cont_bern_log_norm_normalizes():
    """`log C(λ)` against the quadrature of `∫₀¹ λˣ (1 − λ)¹⁻ˣ dx = 1 / C(λ)`, near 0.5 (the Taylor branch) and away."""
    lam = torch.tensor([0.01, 0.2, 0.45, 0.49, 0.495, 0.5, 0.505, 0.51, 0.7, 0.99], dtype=torch.float64)
    x = torch.linspace(0, 1, 200001, dtype=torch.float64)[:, None]
    integrand = lam**x * (1 - lam)**(1 - x)
    integral = torch.trapezoid(integrand, x, dim=0)
    assert torch.allclose(cont_bern_log_norm(lam), -torch.log(integral), atol=1e-7)

def test_cont_bern_log_norm_has_finite_gradient_at_one_half():
    lam = torch.tensor([0.49, 0.5, 0.51], requires_grad=True)
    cont_bern_log_norm(lam).sum().backward()
    assert torch.all(torch.isfinite(lam.grad))

def test_bernoulli_observation_model_is_negative_binary_cross_entropy():
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=0, observation_model="discrete_bernoulli")
    model.eval()
    x = (torch.rand(4, 1, 28, 28) > 0.5).float()
    z = torch.randn(4, 2)
    p = torch.sigmoid(model.decoder(z))
    expected = torch.sum(x * torch.log(p) + (1 - x) * torch.log(1 - p), dim=[1, 2, 3])
    assert torch.allclose(log_px_z(model, x, z), expected, rtol=1e-4)
    model.observation_model = "continuous_bernoulli"
    assert not torch.allclose(log_px_z(model, x, z), expected, rtol=1e-2), "the observation model made no difference"

def test_unknown_observation_model():
    with pytest.raises(ValueError):
        CVAE(variant=0, observation_model="gaussian")

def test_float64_model_stays_float64():
    """The upcast that keeps mixed precision's outputs in float32 must not downcast a float64 model."""
    model = CVAE(latent_dim=2, variant=11).double().eval()
    x = torch.rand(2, 1, 28, 28, dtype=torch.float64)
    mean, logvar = model.encoder(x)
    assert mean.dtype == logvar.dtype == model.decoder(mean).dtype == torch.float64
    assert elbo_loss(model, x).dtype == torch.float64

# --------------------------------------------------------------------------------
# Training, inference, saving

def test_inference_mode_turns_dropout_off():
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=11)
    x = torch.rand(4, 1, 28, 28)
    model.eval()
    assert torch.equal(model.encoder(x)[0], model.encoder(x)[0])
    model.train()
    assert not torch.equal(model.encoder(x)[0], model.encoder(x)[0]), "dropout was off in training mode too"

def test_test_step_is_inference_mode():
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=11)
    model.train()
    model.test_step(torch.rand(2, 1, 28, 28))
    assert not model.training

@pytest.mark.parametrize("observation_model", CVAE.observation_models)
def test_training_reduces_the_loss(observation_model):
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=0, observation_model=observation_model)
    x = torch.rand(16, 1, 28, 28)
    if observation_model == "discrete_bernoulli":
        x = (x > 0.5).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.test_step(x).item()
    for _ in range(20):
        model.train_step(x, optimizer)
    assert model.training
    assert model.test_step(x).item() < before

def test_train_step_checks_the_scaler():
    model = CVAE(latent_dim=2, variant=0)
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.rand(2, 1, 28, 28)
    with pytest.raises(ValueError):
        model.train_step(x, optimizer, amp_dtype=torch.float16)
    with pytest.raises(ValueError):
        model.train_step(x, optimizer, scaler=torch.amp.GradScaler("cpu"))

@pytest.mark.gpu
@pytest.mark.parametrize("amp_dtype", [None, torch.float16, torch.bfloat16])
def test_mixed_precision_training_on_gpu(amp_dtype):
    """Training runs, and the ELBO comes out in float32, under each precision option."""
    # On the GPU only, where the training runs in reduced precision. On a GitHub Windows runner, CPU autocast in
    # bfloat16 died on an illegal instruction inside PyTorch's matmul (2026-12-15), and few CPUs have bfloat16.
    torch.manual_seed(0)
    model = CVAE(latent_dim=2, variant=11).cuda()
    x = torch.rand(32, 1, 28, 28, device="cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    losses = [model.train_step(x, optimizer, amp_dtype=amp_dtype, scaler=scaler).item() for _ in range(10)]
    assert all(math.isfinite(loss) for loss in losses)
    assert model.test_step(x, amp_dtype=amp_dtype).dtype == torch.float32

def test_save_and_load(tmp_path):
    torch.manual_seed(0)
    model = CVAE(latent_dim=3, variant=11, observation_model="discrete_bernoulli")
    path = tmp_path / "model.pt"
    model.save(str(path))  # a `str` path; `load` gets a `pathlib.Path`
    loaded = CVAE.load(path)
    assert loaded.get_config() == model.get_config()
    model.eval()
    loaded.eval()
    z = torch.randn(4, 3)
    assert torch.equal(model.sample(z), loaded.sample(z))

def test_batched_encode_and_predict():
    """Like Keras's `predict`: batched, in inference mode, and leaving the model's mode as it was."""
    torch.manual_seed(0)
    model = CVAE(latent_dim=3, variant=11)
    x = np.random.default_rng(0).random((10, 1, 28, 28), dtype=np.float32)  # an array, as a dataset often is
    model.train()
    mean, logvar = model.encode(x, batch_size=3)
    assert model.training
    model.eval()
    expected_mean, expected_logvar = model.encoder(torch.as_tensor(x))
    # float32 round-off differs between batch sizes, so not to the last bit
    assert torch.allclose(mean, expected_mean, atol=1e-4) and torch.allclose(logvar, expected_logvar, atol=1e-4)
    assert model.predict(x, batch_size=4).shape == (10, 1, 28, 28)

def test_sample_from_the_prior():
    model = CVAE(latent_dim=2, variant=0)
    xhat = model.sample()
    assert xhat.shape == (100, 1, 28, 28)
    assert torch.all((0 < xhat) & (xhat < 1))

def test_round_trip():
    model = CVAE(latent_dim=2, variant=0)
    assert model(torch.rand(3, 1, 28, 28)).shape == (3, 1, 28, 28)

def test_bernoulli_loss_uses_logits_stably():
    """Saturated logits give a finite loss: the logits form needs no clamping."""
    P = torch.tensor([[-200.0, 200.0]])
    x = torch.tensor([[0.0, 1.0]])
    assert torch.all(torch.isfinite(F.binary_cross_entropy_with_logits(P, x, reduction="none")))

# --------------------------------------------------------------------------------
# The reference run's trained weights

GOLDEN = pathlib.Path(__file__).resolve().parent / "data" / "golden_variant11_20d.npz"

def test_reference_model_matches_its_golden_outputs(monkeypatch):
    """The reference run's model, transplanted, against its outputs saved by `scripts/make_golden_outputs.py`:
    the encoder's `mean` and `logvar`, and the decoder's output at `z = mean`, on 16 fixed noise images.

    The golden outputs are the port's own, computed in float64 and saved after the transplant reproduced the test
    ELBO the run recorded (see the next test). This test catches a later change to the model or the loader,
    without the dataset. It runs on the CPU, where float32 agrees with the golden float64 to about 1e-6 of
    each output's scale (2026-12-15), whatever the device the suite otherwise uses.
    """
    import keras_weights

    golden = np.load(GOLDEN)
    weights = np.load(REFERENCE_RECORD / "final.weights.npz")

    def outputs():
        model = CVAE(latent_dim=20, variant=11)
        keras_weights.load_keras_weights(model, weights)
        model.eval()
        with torch.no_grad():
            mean, logvar = model.encoder(torch.as_tensor(golden["x"]))
            P = model.decoder(mean)
        return {"mean": mean, "logvar": logvar, "P": P}

    def worst_error(out):  # relative to each output's scale
        return max(float(np.max(np.abs(out[k].numpy() - golden[k])) / np.max(np.abs(golden[k]))) for k in out)

    assert worst_error(outputs()) < 1e-4

    # Negative control: Keras lays an image out HWC, and loading without reordering into CHW must miss.
    monkeypatch.setattr(keras_weights, "hwc_to_chw", lambda shape: np.arange(math.prod(shape)))
    assert worst_error(outputs()) > 1e-2, "a wrong element order passes too, so this test cannot see a layout error"

@pytest.mark.dataset
def test_transplanted_weights_reproduce_the_reference_elbo(monkeypatch):
    """The reference run's trained 20D model, with its Keras weights loaded into the port, against the best test
    ELBO the run recorded, 1525.10 (epoch 188).

    The ELBO is a single-sample Monte Carlo estimate, so it varies between evaluations. Ten evaluations of the
    port over the 10 000 test images gave 1525.00 with a standard deviation of 0.08 (2026-12-15). The tolerance
    is wider than that, as the run evaluated it in float16 mixed precision, and averaged over batches rather
    than over images.

    Downloads MNIST into `data/` if it is not there.
    """
    torchvision = pytest.importorskip("torchvision")
    import keras_weights
    from randomthought.util import preprocess_images

    weights = np.load(REFERENCE_RECORD / "final.weights.npz")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mnist = torchvision.datasets.MNIST(root=DATA, train=False, download=True)
    x = torch.as_tensor(preprocess_images(mnist.data.numpy())).to(device)

    def test_elbo():
        torch.manual_seed(0)
        model = CVAE(latent_dim=20, variant=11)
        keras_weights.load_keras_weights(model, weights)
        model = model.to(device)
        losses = [model.test_step(batch) * len(batch) for batch in torch.split(x, 512)]
        return -(sum(losses) / len(x)).item()

    assert abs(test_elbo() - 1525.10) < 1.0

    # Negative control: Keras lays an image out HWC, and loading without reordering into CHW must miss.
    monkeypatch.setattr(keras_weights, "hwc_to_chw", lambda shape: np.arange(math.prod(shape)))
    assert abs(test_elbo() - 1525.10) > 10.0, "a wrong element order passes too, so this test cannot see a layout error"
