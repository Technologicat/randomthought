# The ablation ladder, trained 2026-12-15

From the classical VAE to model variant 11, one improvement at a time, so that each difference in test ELBO is one
improvement's share. Every rung trains at latent dimension 2 and 20.

| rung | network | observation model | learning rate |
|---|---|---|---|
| A | variant 0 | discrete Bernoulli | constant 1e-4 |
| B | variant 0 | continuous Bernoulli | constant 1e-4 |
| C | variant 0 | continuous Bernoulli | cyclical, 1e-4 to 2e-3 |
| full | variant 11 | continuous Bernoulli | cyclical, 2e-4 to 1e-2 (2D) or 2e-2 (20D) |

The cyclical bounds are the ones tuned for each variant, so *full − C* measures the architecture work together with
the schedule tuned for it. The 20D run of the full rung is
[the retrain of the reference run](../2026-12-15-variant11-20d/), and is not repeated here.

## Results

Best test ELBO over 200 epochs:

| | A | B | C | full |
|---|---|---|---|---|
| **2D** | −152.5 | 1271.4 | 1284.6 | 1360.1 |
| **20D** | −81.6 | 1499.4 | 1505.4 | 1524.8 |

| share | 2D | 20D |
|---|---|---|
| B − A: the observation model | +1423.9 | +1581.0 |
| C − B: the cyclical learning rate | +13.2 | +6.0 |
| full − C: the architecture, with its schedule | +75.5 | +19.5 |

Read them with two caveats:

- **B − A is not a gain on a common scale.** Rung A trains and is tested on images binarized to {0, 1}, under a
  discrete likelihood; rung B on the grayscale images, under a continuous density. The figure is what the continuous
  Bernoulli buys on this data, as against the classical setup, not an improvement of one model on the same task.
- **Each rung is a single run**, so a difference of a few nats is within run-to-run variation. For scale, the
  retrain of the reference run ended 0.3 nats below it, and its test ELBO curve stayed within 2.5 of the
  reference's from epoch 50 on.

The runs had converged: over their last 20 epochs, no test ELBO rose by more than 1.6.

## The runs

- **Code:** this repository at commit `1929cd3`, run as `python -m demo.ladder`, which runs `python -m demo.main`
  once for each rung and latent dimension, with the figures written to disk only.
- **Training:** 200 epochs over the 60 000 training images, batch size 512, bfloat16 autocast, Adam with
  `eps=1e-7`. The cyclical schedule is an `ExponentialCyclicalLearningRate`, gamma 0.9, half-cycle 236 steps (two
  epochs), smooth profile. Rung A's images are binarized at 0.5.
- **Hardware:** an RTX 4090 Laptop GPU. Wall time 7 minutes for each variant-0 run at 2D, 17–18 minutes at 20D,
  most of it plotting, and 48 minutes for the full rung at 2D.

Each run's directory holds the trained model (`final.pt`, load with `CVAE.load`), its per-epoch ELBO history
(`elbo.npz`) and plot (`elbo.png`), the test reconstructions, the worst ones, and the latent space at the best
epoch, and the console log (`train.log`).
