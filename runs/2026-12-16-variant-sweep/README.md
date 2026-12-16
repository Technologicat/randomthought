# The variant sweep, trained 2026-12-16

The [ablation ladder](../2026-12-15-ladder/) jumps from model variant 0 to variant 11. Each variant between them was
a step of the original development, in 2023, and this sweep trains each at latent dimension 2, with everything but
the variant held fixed, to see what each step contributed.

## The variants

All are convolutional encoders with mirror-image decoders, downsampling 28×28 to 14×14 to 7×7; from variant 1 on,
built of ResNet blocks. As defined in [`randomthought/cvae.py`](../../randomthought/cvae.py):

| variant | encoder | activation |
|---|---|---|
| 0 | two strided convolutions, 32 and 64 channels (rung C of the ladder) | ReLU |
| 1 | each convolution followed by an identity block, bottleneck factor 1 | ReLU |
| 2 | convolution blocks (residual, downsampling) in place of the convolutions; bottleneck 1 | ReLU |
| 3 | as 2, bottleneck 4 | ReLU |
| 4 | as 3, two identity blocks per level | ReLU |
| 5 | as 4, bottleneck 2 | ReLU |
| 6 | as 5, three identity blocks per level | ReLU |
| 7 | wider: four stacks, 32, 64, 128 and 256 channels, with projection blocks; bottleneck 2 | PReLU |
| 8 | as 7, with instance normalization and channel dropout after each spatial level | PReLU |
| 9 | as 7, with them after each block | PReLU |
| 10 | as 9, with another level of feature maps at full resolution | PReLU |
| 11 | as 10, with skip-VAE links from the code into the decoder (the full rung of the ladder) | PReLU |

## Results

Test ELBO, best over 200 epochs, and the train − test gap at the last epoch:

| variant | best test ELBO | against the previous | train − test |
|---|---|---|---|
| 0 | 1284.6 | | +4.5 |
| 1 | 1328.4 | +43.7 | +21.9 |
| 2 | 1331.2 | +2.9 | +35.0 |
| 3 | 1313.6 | −17.6 | +13.3 |
| 4 | 1320.1 | +6.5 | +17.0 |
| 5 | 1335.2 | +15.1 | +15.5 |
| 6 | 1342.9 | +7.7 | +20.5 |
| 7 | 1361.3 | +18.4 | +9.2 |
| 8 | 1353.1 | −8.2 | −0.1 |
| 9 | 1357.8 | +4.7 | −2.2 |
| 10 | 1359.3 | +1.5 | −3.4 |
| 11 | 1360.1 | +0.8 | −2.0 |

Variants 0 and 11 are the ladder's runs C-2 and full-2. Each variant is a single run, so a difference of a few nats
is within run-to-run variation.

- **The first ResNet blocks, variant 1, are the largest single step**: +43.7 of the +75.5 from variant 0 to 11.
- **Variants 1 to 6 vary the blocks without a consistent gain**, within about 30 nats of each other.
- **Variant 7, wider with PReLU, reaches the full rung's test ELBO.**
- **Variants 8 to 11 do not raise the test ELBO at 2D, but close the gap to the training ELBO**: from +9 to +35
  nats before instance normalization and channel dropout, to between −3 and 0 with them.

The runs had converged: over their last 20 epochs, no test ELBO rose by more than 2.1.

## The runs

- **Code:** this repository from commit `3513a27`, run as `python -m demo.ladder`; the driver gained its retries
  during the sweep (`b7ff22d`, `cf57a4d`), and the training code did not change.
- **Training:** as the ladder's rung C and full rung: 200 epochs, batch size 512, bfloat16 autocast, Adam with
  `eps=1e-7`, continuous Bernoulli, the cyclical schedule with each variant's bounds from `demo/main.py`: 2e-4 to
  1e-2 for variants 10 and 11, 1e-4 to 2e-2 for variant 9, and 1e-4 to 2e-3 for the rest.
- **Retries:** variant 5 trained on its third attempt. Its first went NaN in epoch 2, and its second got stuck,
  with the test ELBO flat at 785.7 and every reconstruction blank, the two failures `demo/main.py` describes for an
  unlucky initialization. Both logs are kept in its directory. The other variants trained on their first attempt.
- **Hardware:** an RTX 4090 Laptop GPU, its clock capped at 1 GHz. Wall time 9–18 minutes for variants 1 to 6,
  and 31–47 minutes for 7 to 10.

Each run's directory holds the trained model (`final.pt`, load with `CVAE.load`), its per-epoch ELBO history
(`elbo.npz`) and plot (`elbo.png`), the test reconstructions, the worst ones, and the latent space at the best
epoch, and the console log (`train.log`).
