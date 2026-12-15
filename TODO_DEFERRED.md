# Deferred TODOs

Research directions noticed in the README and the code, kept here so that they are found again. The project is in
maintenance mode, so these are open questions rather than planned work.

<!-- New items go below this line. -->

## Sample the CVAE from a smoothed aggregate posterior

*Cluster: cvae · Cost: M · Gate: none · Filed: 2026-12-16 · See also: README, "CVAE example: MNIST digits"*

To generate new examples that look distinct from the training data, sample code points from the aggregated latent
posterior instead of the prior. Lin et al. (2019, https://arxiv.org/abs/1909.03765) observe that the aggregated
posterior obtained by ancestral sampling over the training examples (Takahashi et al., 2019) is too concentrated on
the training examples' code points for that, and suggest smoothing it first: fit a small Gaussian mixture to it by
expectation maximization, or use Bayesian inference, and sample from that. The ancestral sampling is already
written, inside `perfstats.mutual_information`.

From the README's own text, written in 2023 (2026-12-16).

## A globally smooth WLSQM fit, by moving least squares with a smooth weight

*Cluster: wlsqm · Cost: M · Gate: none · Filed: 2026-12-16 · See also: README, "Continuity and accuracy"*

The continuity of the global surrogate assembled from the local fits depends on the continuity of the weighting
function (Levin 1998 and 2003, as cited in the README), and WLSQM's is discontinuous, so its global surrogate is
too. Imposing global continuity might promote noise reduction. Upgrading to the moving least squares
(MLS) method, with a suitable weighting function, would give a globally continuously differentiable representation;
one candidate weight is the infinitely smooth non-analytic transition function from PDE theory, which `clr.py`
already implements for the learning-rate profile.

From the README's own text, written in 2023 (2026-12-16).
