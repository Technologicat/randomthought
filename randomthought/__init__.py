# -*- coding: utf-8; -*-
"""Research code toward an AI-based reduced-order model (ROM) accelerator for partial differential equations
(PDEs) in 2D: a test bench for CVAE ideas, and a GPU-accelerated WLSQM differentiator for images.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("randomthought")
except PackageNotFoundError:  # running from a source tree without an installed dist
    __version__ = "0.0.0+unknown"

# Each module's public API, re-exported. `differentiate_legacy` is deliberately not: see its docstring.

from .clr import *  # noqa: F401, F403
from .cvae import *  # noqa: F401, F403
from .differentiate import *  # noqa: F401, F403
from .layers import *  # noqa: F401, F403
from .padding import *  # noqa: F401, F403
from .perfstats import *  # noqa: F401, F403
from .plotter import *  # noqa: F401, F403
from .plotutils import *  # noqa: F401, F403
from .resnet import *  # noqa: F401, F403
from .smoothing import *  # noqa: F401, F403
from .util import *  # noqa: F401, F403
from .xgesv import *  # noqa: F401, F403
