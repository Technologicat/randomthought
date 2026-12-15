"""Performance statistics of the CVAE, against bounds that hold for any model."""

import math

import torch

from randomthought import CVAE
from randomthought.perfstats import active_units, negative_log_likelihood, mutual_information, logsumexp
from randomthought.util import eval_mode

def model_and_data(seed=0, n=200, latent_dim=4):
    torch.manual_seed(seed)
    model = CVAE(latent_dim=latent_dim, variant=0)
    x = torch.rand(n, 1, 28, 28)
    return model, x

def test_active_units_counts_the_dimensions_whose_posterior_mean_varies():
    """Burda et al. (2016): `A_u = Cov_x(E[u ~ q(u|x)] u)`, the variance over the data of the posterior mean."""
    model, x = model_and_data(latent_dim=8)
    model.eval()
    with torch.no_grad():
        A = torch.var(model.encoder(x)[0], dim=0)
    thresholds = torch.sort(A).values
    eps = float((thresholds[2] + thresholds[3]) / 2)  # five of the eight dimensions lie above this
    assert active_units(model, x, batch_size=64, eps=eps) == 5
    eps = float((thresholds[5] + thresholds[6]) / 2)
    assert active_units(model, x, batch_size=64, eps=eps) == 2

def test_active_units_is_zero_for_an_encoder_that_ignores_its_input():
    model, x = model_and_data()
    assert active_units(model, x, batch_size=64, eps=1e-6) > 0, "the untrained encoder already ignores its input, so this fixture cannot tell"
    with torch.no_grad():
        model.encoder.z_mean.weight.zero_()  # μ is then the bias, the same for every x
    assert active_units(model, x, batch_size=64, eps=1e-6) == 0

def test_nll_with_more_samples_is_lower():
    """The importance-weighted bound tightens with the number of samples (Burda et al., 2016):
    on average, `-log pθ(x)` estimated with S samples decreases in S, and with one sample it is the ELBO loss."""
    model, x = model_and_data()
    model.eval()
    torch.manual_seed(1)
    one = negative_log_likelihood(model, x, batch_size=64, n_mc_samples=1)
    many = negative_log_likelihood(model, x, batch_size=64, n_mc_samples=50)
    elbo_loss = model.test_step(x).item()
    assert many < one
    assert abs(one - elbo_loss) < 1.0  # nats per image; the untrained model's ELBO is near zero, so not relative

def test_mutual_information_is_bounded_by_the_kl():
    """MI = KL(qϕ(z|x) ‖ pθ(z)) − KL(qϕ(z) ‖ pθ(z)), and the second term is nonnegative; and MI ≤ log N."""
    model, x = model_and_data()
    torch.manual_seed(1)
    kl, mi = mutual_information(model, x, batch_size=64, nz=20, nx="all")
    assert kl > 0
    assert mi <= kl
    assert mi <= math.log(x.shape[0]) + 0.1

def test_statistics_leave_the_mode_alone():
    model, x = model_and_data(n=50)
    for mode in (True, False):
        model.train(mode)
        negative_log_likelihood(model, x, n_mc_samples=2)
        mutual_information(model, x, nz=2, nx=10)
        active_units(model, x)
        assert model.training == mode

def test_eval_mode_restores_on_error():
    model, _ = model_and_data(n=1)
    model.train()
    try:
        with eval_mode(model):
            assert not model.training
            raise RuntimeError
    except RuntimeError:
        pass
    assert model.training

def test_logsumexp():
    x = torch.tensor([-1000.0, 3.0, 2.5, 1500.0, 1499.0], dtype=torch.float64)
    assert torch.allclose(logsumexp(x), torch.logsumexp(x, dim=0))
