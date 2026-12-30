"""(nd, Vd) ↔ Buchdahl coefficient lift.

Maps the 2D Abbe-diagram (nd, Vd) to the full 4D Buchdahl coefficient space
[nd, c1, c2, c3] using a deterministic closed-form regression.

Coefficients are replicated verbatim from Optiland's BuchdahlDModel
(optiland/materials/abbe.py, BuchdahlDModel.V1_COEFFS etc.), so the
lift's output space is identical to the flow's native coefficient space.
Source: optiland/materials/abbe.py — BuchdahlDModel (Kramer Harrison, 2024).

All functions are batched, torch-native, and differentiable.
"""

import torch
from torch import Tensor

from .buchdahl import abbe_from_coeffs

# -----------------------------------------------------------------
# Replicated LASSO coefficients from Optiland's BuchdahlDModel.
# Feature ordering: [1, 1/V, 1/V^2, nd, nd^2, nd/V]  for c1
#                   [1, 1/V, 1/V^2,      nd^2, nd/V]  for c2, c3
# -----------------------------------------------------------------
_C1 = [0.004160, 4.462559, 2.326660, 0.002330, -0.003697, -4.697604]
_C2 = [0.066434, -7.636396, 12.597434, -0.037014, 5.551013]
_C3 = [-0.032218, 2.230357, -103.318994, -0.009654, 1.934983]


def nd_vd_to_coeffs(nd, vd) -> Tensor:
    """Map (nd, Vd) to Buchdahl coefficients [nd, c1, c2, c3].

    nd passes through; c1, c2, c3 are predicted by the fixed LASSO polynomial
    in (nd, 1/Vd).  Batched and differentiable.

    Args:
        nd: (...,) tensor or scalar — refractive index at d-line (dimensionless).
        vd: (...,) tensor or scalar — Abbe number (dimensionless).

    Returns:
        (..., 4) tensor [nd, c1, c2, c3].
    """
    nd = torch.as_tensor(nd, dtype=torch.float32)
    vd = torch.as_tensor(vd, dtype=torch.float32)
    # Promote scalars to at least 1-D for consistent stacking
    scalar = nd.dim() == 0
    nd = nd.unsqueeze(0) if scalar else nd
    vd = vd.unsqueeze(0) if scalar else vd

    inv_v = 1.0 / vd
    inv_v2 = inv_v**2
    nd2 = nd**2
    ndv = nd / vd

    c = _C1
    c1 = c[0] + c[1] * inv_v + c[2] * inv_v2 + c[3] * nd + c[4] * nd2 + c[5] * ndv

    c = _C2
    c2 = c[0] + c[1] * inv_v + c[2] * inv_v2 + c[3] * nd2 + c[4] * ndv

    c = _C3
    c3 = c[0] + c[1] * inv_v + c[2] * inv_v2 + c[3] * nd2 + c[4] * ndv

    coeffs = torch.stack([nd, c1, c2, c3], dim=-1)
    return coeffs.squeeze(0) if scalar else coeffs


def coeffs_to_nd_vd(coeffs: Tensor) -> tuple[Tensor, Tensor]:
    """Analytic (nd, Vd) from [nd, c1, c2, c3].  Delegates to buchdahl.abbe_from_coeffs."""
    return abbe_from_coeffs(coeffs)
