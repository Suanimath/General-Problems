"""Buchdahl d-line dispersion physics.

Single source of truth for the canonical dispersion convention:
  n(λ) = nd + c1·ω + c2·ω² + c3·ω³
  ω = Δλ / (1 + α·Δλ),  Δλ = λ − λ_ref
  λ_ref = 0.5875618 µm (He d-line),  α = 2.5

Coefficient vector ordering (canonical): [nd, c1, c2, c3]

All functions are batched, torch-native, and differentiable.
"""

from __future__ import annotations

import torch
from torch import Tensor

# -----------------------------------------------------------------
# Convention constants (lock-step with version.COEFF_CONVENTION)
# -----------------------------------------------------------------
LAMBDA_REF = 0.5875618  # µm — He d-line
ALPHA = 2.5
F_LINE = 0.4861327  # µm — Fraunhofer F
D_LINE = 0.5875618  # µm — Fraunhofer d (= LAMBDA_REF)
C_LINE = 0.6562725  # µm — Fraunhofer C


def _omega(wavelength_um, dtype=None, device=None) -> Tensor:
    """Buchdahl chromatic coordinate ω(λ)."""
    lam = torch.as_tensor(wavelength_um, dtype=dtype, device=device)
    dl = lam - LAMBDA_REF
    return dl / (1.0 + ALPHA * dl)


def buchdahl_index(coeffs: Tensor, wavelength_um) -> Tensor:
    """Refractive index n(λ) from Buchdahl coefficients.

    Args:
        coeffs: (..., 4) tensor [nd, c1, c2, c3].
        wavelength_um: scalar or (...,) tensor in µm.

    Returns:
        (...,) tensor of refractive indices.
    """
    coeffs = torch.as_tensor(coeffs)
    nd = coeffs[..., 0]
    c1 = coeffs[..., 1]
    c2 = coeffs[..., 2]
    c3 = coeffs[..., 3]
    w = _omega(wavelength_um, dtype=coeffs.dtype, device=coeffs.device)
    return nd + c1 * w + c2 * w**2 + c3 * w**3


def abbe_from_coeffs(coeffs: Tensor) -> tuple:
    """Analytic (nd, Vd) from [nd, c1, c2, c3].  Differentiable.

    Vd = (nd − 1) / (n_F − n_C), computed from the coefficients so that
    gradients flow through.

    Args:
        coeffs: (..., 4) tensor.

    Returns:
        (nd, vd) each of shape (...,).
    """
    nd = coeffs[..., 0]
    n_F = buchdahl_index(coeffs, F_LINE)
    n_C = buchdahl_index(coeffs, C_LINE)
    vd = (nd - 1.0) / (n_F - n_C)
    return nd, vd


def fit_buchdahl(
    wavelengths_um,
    n_values,
    lambda_ref_um: float = LAMBDA_REF,
    alpha: float = ALPHA,
) -> Tensor:
    """Least-squares fit of [nd, c1, c2, c3] to a sampled dispersion curve.

    Used at build time (data.py) to convert catalog glasses into coefficient
    vectors.  Returns a plain float32 CPU tensor of shape (4,).

    Args:
        wavelengths_um: (M,) array-like of wavelengths in µm.
        n_values: (M,) array-like of corresponding refractive indices.
        lambda_ref_um: Reference wavelength (defaults to He d-line).
        alpha: Buchdahl α parameter.

    Returns:
        (4,) tensor [nd, c1, c2, c3].
    """
    lam = torch.as_tensor(wavelengths_um, dtype=torch.float64)
    n = torch.as_tensor(n_values, dtype=torch.float64)

    dl = lam - lambda_ref_um
    w = dl / (1.0 + alpha * dl)

    # Design matrix: [1, ω, ω², ω³]
    A = torch.stack([torch.ones_like(w), w, w**2, w**3], dim=1)  # (M, 4)

    # Normal equations via lstsq for numerical stability
    coeffs, _, _, _ = torch.linalg.lstsq(A, n.unsqueeze(1))
    return coeffs.squeeze(1).float()
