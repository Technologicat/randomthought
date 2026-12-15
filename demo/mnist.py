"""The MNIST digits, for the demos: downloaded by torchvision into `data/`, and preprocessed for the CVAE."""

__all__ = ["load_mnist"]

import numpy as np

from randomthought.util import preprocess_images

def load_mnist(*, discrete: bool = False, root: str = "data"):
    """Load MNIST, downloading it into `root` on first use.

    `discrete`: binarize the images to {0, 1}, for a discrete Bernoulli observation model.
                See `randomthought.util.preprocess_images`.

    Returns `((train_images, train_labels), (test_images, test_labels))`, NumPy arrays: images `(N, 1, 28, 28)`
    float32 in [0, 1], labels `(N,)` integers. 60 000 training and 10 000 test images.
    """
    import torchvision  # the `demo` extra

    def load(train):
        dataset = torchvision.datasets.MNIST(root=root, train=train, download=True)
        return preprocess_images(dataset.data.numpy(), discrete=discrete), np.asarray(dataset.targets.numpy())
    return load(True), load(False)
