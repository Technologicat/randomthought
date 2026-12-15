# Authors

*By fleet policy, both human and AI authors are listed.*

Juha Jeronen (@Technologicat):

- Author and maintainer: the research, its concept and design — the ROM accelerator for digital twins, the CVAE
  as its latent representation, and WLSQM for evaluating PDE residuals from images.
- The original implementation (2023, on TensorFlow): the CVAE and its model variants, assembled from ideas in the
  literature, its training, statistics and plotting; the cyclical learning-rate schedules, with the smooth cycle
  profile; and the GPU-accelerated WLSQM differentiator, with its batched solvers, padding and smoothing. The
  training runs, among them the 2023 reference run recorded in `runs/`, and the documentation: the README's
  account of the method and results, the VAE notes, and the CSAI 2023 presentation.
- In the 2026 port: its direction and decisions, review of all AI-authored changesets, and judging the retrained
  models.

Claude Opus 5.5 (Anthropic), as AI pair programmer:

- The port from TensorFlow to PyTorch (2026): its plan (the brief in `briefs/`), the packaging and CI, the
  Keras-semantics layer that keeps the model variants as they were written, and the convolution fast path for
  the differentiator.
- Checking the port against the original: the test suite, and the transfer of the reference run's trained
  weights into the port.
- Fixes found along the way: the active-units statistic, now as Burda et al. define it, and plotters that slowed
  down a little more with each epoch.
- The 2026 training runs (the retrain of the reference run and the ablation ladder) and their records, and the
  README's revision.
