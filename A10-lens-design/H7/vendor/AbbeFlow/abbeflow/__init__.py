"""AbbeFlow — a learned, differentiable prior over the optical glass manifold.

Quick start
-----------
    from abbeflow import GlassFlow

    gf = GlassFlow.pretrained()

    # Penalty / manifold prior
    logp = gf.log_prob(nd=1.517, vd=64.2)          # scalar log-prob
    loss = image_error - 0.1 * logp.mean()

    # Latent decode
    z = gf.encode(nd=1.517, vd=64.2)               # to latent space
    glass = gf.decode(z)                            # Glass with .nd, .vd, .index_at()

    # Snapping to real catalog glasses
    matches = gf.nearest_real(nd=1.517, vd=64.2, k=3)
"""

from .buchdahl import buchdahl_index
from .model import GlassFlow, Glass, GlassMatch

__version__ = "0.2.0"

__all__ = [
    "GlassFlow",
    "Glass",
    "GlassMatch",
    "buchdahl_index",
    "__version__",
]
