# CVAE variant 11, latent dimension 20, trained 2026-12-15

The retrain of [the 2023 reference run](../2023-10-27-variant11-20d/) on the PyTorch port, with the same model, data
and schedule, to check the port by training.

**Best test ELBO 1524.84, at epoch 160 of 200**, against the reference run's 1525.10 at epoch 188. The two
learning-rate histories are identical, and the test ELBO curves agree to within 5.8 nats from epoch 25 on and
2.5 from epoch 50, the port averaging 0.3 below the reference there. The saved model is the best epoch's.

## The run

- **Code:** this repository at commit `f827659`, run as `python -m demo.main` with `MPLBACKEND=Agg`.
- **Model:** `variant = 11`, `latent_dim = 20`, continuous Bernoulli observation model.
- **Training:** 200 epochs over the 60 000 training images, batch size 512 (118 optimizer steps an epoch),
  bfloat16 autocast. Adam with `eps=1e-7`, with an `ExponentialCyclicalLearningRate` from 2e-4 to 2e-2, gamma 0.9,
  half-cycle 236 steps (two epochs), smooth profile; as the reference run.
- **Hardware:** an RTX 4090 Laptop GPU, its clock capped at 1 GHz from the start. 59 minutes in all, of which
  10.8 s an epoch training and 6.1 s plotting, on average.

## Files

- `final.pt`: the trained model, as saved by `CVAE.save`; load with `CVAE.load`. No optimizer state.
- `elbo.npz`: per epoch, the train and test ELBO, the learning rate at the epoch's end, and the
  generalization-loss and training-progress statistics.
- `elbo.png`: the run's own plot of that history.
- `test_sample_final.png`: test images and their reconstructions at the best epoch, 40 of each digit.
- `test_sample_worstl2_final.png`: the same for the 40 test images of each digit reconstructed worst.
- `latent_space_final.png`: the codes of 4 000 test images at the best epoch, mapped to 2D by t-SNE.
- `train.log`: the console output.
