# Deferred TODOs

Research directions noticed in the README and the code, kept here so that they are found again. The project is in
maintenance mode, so these are open questions rather than planned work.

<!-- New items go below this line. -->

## Why the Radeon is only 4–5× slower on the CVAE, against 19× in the voice lab

*Cluster: ? · Cost: S · Gate: the desktop RTX 4090 (eGPU) back on the personal machine · Filed: 2026-12-16 · See also: README, "GPU acceleration"*

On the local AI server's Radeon 8060S, a CVAE training step (variant 11, latent dimension 20, batch 512) took 3.9–5.1×
as long as on the work machine's RTX 4090 Laptop GPU, while the voice lab's training ran about 19× slower there than
on the desktop RTX 4090. Three explanations, not yet told apart: the baselines differ (the desktop card is the faster
one); the small CVAE (28×28 images, up to 3 M parameters) may leave the 4090 partly idle each step, which narrows the
ratio (enabling TF32 sped it up by only 5%); and the CVAE's components may suit `gfx1151` better than the voice
lab's. Running the same precision benchmark on the desktop 4090 settles the first; a profile of a training step on
each card, the other two.

The benchmark is `python -m demo.precision`. Its numbers for the two cards measured so far are in the README's GPU
section and in `demo/main.py`; the 4090 Laptop's were taken with its clock uncapped. Under the work machine's usual
1 GHz cap, its steps take about 35% longer (float16: 90.7 ms against 66.7, 2026-12-16), so note the cap with any
new measurement.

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
