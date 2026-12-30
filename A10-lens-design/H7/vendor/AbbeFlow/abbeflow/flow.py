"""Normalizing flows over the standardized 4D Buchdahl coefficient space.

Public (internal) classes
--------------------------
NeuralSplineFlow  — rational-quadratic spline coupling flow (primary).
_AffineCouplingFlow — tanh-bounded affine RealNVP (baseline for validation).

Both expose the same interface:
  log_prob(coeffs) -> (B,)
  sample(n, generator=None) -> (n, 4)
  encode(coeffs) -> (B, 4)   # data -> latent
  decode(z) -> (B, 4)        # latent -> data
  fit_scaler(coeffs) -> None

Users never interact with these directly; GlassFlow (model.py) is the
public wrapper.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ===================================================================
# Rational-quadratic spline helpers
# ===================================================================

_MIN_BIN_SIZE = 1e-3
_MIN_DERIVATIVE = 1e-3


def _rq_spline(
    x: Tensor,
    widths: Tensor,
    heights: Tensor,
    derivatives: Tensor,
    tail_bound: float,
    inverse: bool = False,
) -> tuple[Tensor, Tensor]:
    """Rational-quadratic (Durkan et al. 2019) spline, 1-D batched.

    Maps [-tail_bound, tail_bound] monotonically; identity outside (linear
    tails) so the domain remains all of ℝ.

    Args:
        x          : (N,) input.
        widths     : (N, K) normalized bin widths  (positive, sum ≈ 1).
        heights    : (N, K) normalized bin heights (positive, sum ≈ 1).
        derivatives: (N, K+1) positive derivatives at knots.
        tail_bound : Scalar B; spline covers [-B, B].
        inverse    : If True, compute inverse transform (y → x).

    Returns:
        y         : (N,) transformed values.
        logabsdet : (N,) log |dy/dx| (forward) or log |dx/dy| (inverse).
    """
    N, K = widths.shape
    device, dtype = x.device, x.dtype

    # ---- knot positions (cumulative) ----
    # cum_w[n, 0] = -B, cum_w[n, K] = +B
    cum_w = torch.cat(
        [
            torch.full((N, 1), -tail_bound, device=device, dtype=dtype),
            -tail_bound + 2.0 * tail_bound * torch.cumsum(widths, dim=1),
        ],
        dim=1,
    )  # (N, K+1)
    cum_h = torch.cat(
        [
            torch.full((N, 1), -tail_bound, device=device, dtype=dtype),
            -tail_bound + 2.0 * tail_bound * torch.cumsum(heights, dim=1),
        ],
        dim=1,
    )  # (N, K+1)

    # ---- inside / outside domain ----
    inside = (x >= -tail_bound) & (x <= tail_bound)
    x_safe = x.clamp(-tail_bound, tail_bound)

    # ---- bin lookup ----
    # For forward: find k so cum_w[:, k] <= x_safe < cum_w[:, k+1]
    # For inverse: use cum_h as the search axis
    knots = cum_w if not inverse else cum_h
    # (N, K+1) boolean: knot <= x_safe
    bin_idx = (knots[:, :-1] <= x_safe.unsqueeze(1)).sum(dim=1) - 1  # (N,)
    bin_idx = bin_idx.clamp(0, K - 1)

    # ---- gather per-sample bin params ----
    i = bin_idx.unsqueeze(1)  # (N, 1)
    x_k = cum_w.gather(1, i).squeeze(1)
    x_k1 = cum_w.gather(1, i + 1).squeeze(1)
    y_k = cum_h.gather(1, i).squeeze(1)
    y_k1 = cum_h.gather(1, i + 1).squeeze(1)
    d_k = derivatives.gather(1, i).squeeze(1)
    d_k1 = derivatives.gather(1, i + 1).squeeze(1)

    bin_w = x_k1 - x_k  # (N,)
    bin_h = y_k1 - y_k
    s_k = bin_h / bin_w  # slope
    alpha = d_k1 + d_k - 2.0 * s_k

    if not inverse:
        xi = ((x_safe - x_k) / bin_w).clamp(0.0, 1.0)

        denom = s_k + alpha * xi * (1.0 - xi)
        y_spl = y_k + bin_h * (s_k * xi**2 + d_k * xi * (1.0 - xi)) / denom

        dy_dxi = (
            s_k**2
            * (d_k1 * xi**2 + 2.0 * s_k * xi * (1.0 - xi) + d_k * (1.0 - xi) ** 2)
            / denom**2
        )
        ld_spl = torch.log(dy_dxi.abs().clamp(min=1e-38)) - torch.log(
            bin_w.abs().clamp(min=1e-38)
        )

        y = torch.where(inside, y_spl, x)
        ld = torch.where(inside, ld_spl, torch.zeros_like(ld_spl))

    else:
        # Inverse: y → x.  Solve a·ξ² + b·ξ + c = 0.
        theta = x_safe - y_k  # "y - y_k" (input is y here)
        a = bin_h * (s_k - d_k) + theta * alpha
        b = bin_h * d_k - theta * alpha
        c = -s_k * theta

        disc = (b**2 - 4.0 * a * c).clamp(min=0.0)
        xi = (2.0 * c / (-b - disc.sqrt())).clamp(0.0, 1.0)

        x_spl = x_k + xi * bin_w

        denom = s_k + alpha * xi * (1.0 - xi)
        dy_dxi = (
            s_k**2
            * (d_k1 * xi**2 + 2.0 * s_k * xi * (1.0 - xi) + d_k * (1.0 - xi) ** 2)
            / denom**2
        )
        ld_spl = -(
            torch.log(dy_dxi.abs().clamp(min=1e-38))
            - torch.log(bin_w.abs().clamp(min=1e-38))
        )

        y = torch.where(inside, x_spl, x)
        ld = torch.where(inside, ld_spl, torch.zeros_like(ld_spl))

    return y, ld


# ===================================================================
# MLP conditioner
# ===================================================================


class _MLP(nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )
        # Initialize last layer to near-zero so early training is well-behaved
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# ===================================================================
# RQ-Spline coupling layer
# ===================================================================


class _RQSplineCoupling(nn.Module):
    """Single rational-quadratic spline coupling layer."""

    def __init__(
        self,
        dim: int,
        mask: Tensor,
        hidden_dim: int = 64,
        n_bins: int = 8,
        tail_bound: float = 5.0,
    ):
        super().__init__()
        self.register_buffer("mask", mask.bool())
        n_pass = int(mask.sum().item())
        n_transform = dim - n_pass
        self.n_transform = n_transform
        self.n_bins = n_bins
        self.tail_bound = tail_bound

        # Each transformed dim needs (3K + 1) parameters: K widths, K heights, K+1 derivs
        n_out = n_transform * (3 * n_bins + 1)
        self.net = _MLP(n_pass, n_out, hidden_dim)

    def _spline_params(self, x_pass: Tensor):
        """x_pass: (B, n_pass) → widths (B,D,K), heights (B,D,K), derivs (B,D,K+1)."""
        B, K, D = x_pass.shape[0], self.n_bins, self.n_transform
        raw = self.net(x_pass).reshape(B, D, 3 * K + 1)  # (B, D, 3K+1)

        w = F.softmax(raw[..., :K], dim=-1)  # (B, D, K)
        h = F.softmax(raw[..., K : 2 * K], dim=-1)  # (B, D, K)
        d = F.softplus(raw[..., 2 * K :]) + _MIN_DERIVATIVE  # (B, D, K+1)
        return w, h, d

    def _apply_spline(
        self, x_t: Tensor, w: Tensor, h: Tensor, d: Tensor, inverse: bool
    ) -> tuple[Tensor, Tensor]:
        """Flatten (B, D) → (B*D,), apply per-element spline, reshape."""
        B, D = x_t.shape
        x_flat = x_t.reshape(-1)
        w_flat = w.reshape(B * D, self.n_bins)
        h_flat = h.reshape(B * D, self.n_bins)
        d_flat = d.reshape(B * D, self.n_bins + 1)

        y_flat, ld_flat = _rq_spline(
            x_flat, w_flat, h_flat, d_flat, self.tail_bound, inverse=inverse
        )
        return y_flat.reshape(B, D), ld_flat.reshape(B, D).sum(dim=1)

    def forward(self, x: Tensor, log_det: Tensor) -> tuple[Tensor, Tensor]:
        """Encode direction: x → z, accumulate log|det J|."""
        x_pass = x[:, self.mask]
        x_t = x[:, ~self.mask]
        w, h, d = self._spline_params(x_pass)
        z_t, ld = self._apply_spline(x_t, w, h, d, inverse=False)
        z = x.clone()
        z[:, ~self.mask] = z_t
        return z, log_det + ld

    def inverse(self, z: Tensor, log_det: Tensor) -> tuple[Tensor, Tensor]:
        """Decode direction: z → x, accumulate log|det J|."""
        z_pass = z[:, self.mask]
        z_t = z[:, ~self.mask]
        w, h, d = self._spline_params(z_pass)
        x_t, ld = self._apply_spline(z_t, w, h, d, inverse=True)
        x = z.clone()
        x[:, ~self.mask] = x_t
        return x, log_det + ld


# ===================================================================
# NeuralSplineFlow (primary)
# ===================================================================


class NeuralSplineFlow(nn.Module):
    """Rational-quadratic neural spline flow over standardized 4D coeff space.

    Standardization (data_mean / data_std) is baked in as buffers so the
    log-det is consistently accounted for.  Call fit_scaler() before training.
    """

    def __init__(
        self,
        dim: int = 4,
        n_layers: int = 8,
        hidden_dim: int = 64,
        n_bins: int = 8,
        tail_bound: float = 5.0,
    ):
        super().__init__()
        self.dim = dim
        self._hparams = dict(
            dim=dim,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            n_bins=n_bins,
            tail_bound=tail_bound,
        )

        # Alternating half masks
        layers = []
        for i in range(n_layers):
            mask = torch.zeros(dim, dtype=torch.bool)
            if i % 2 == 0:
                mask[: dim // 2] = True  # pass first half
            else:
                mask[dim // 2 :] = True  # pass second half
            layers.append(_RQSplineCoupling(dim, mask, hidden_dim, n_bins, tail_bound))
        self.layers = nn.ModuleList(layers)

        # Standardization buffers — set by fit_scaler; defaults = identity
        self.register_buffer("data_mean", torch.zeros(dim))
        self.register_buffer("data_std", torch.ones(dim))

    # ------------------------------------------------------------------
    # Scaler
    # ------------------------------------------------------------------

    def fit_scaler(self, coeffs) -> None:
        """Compute and store per-dim mean / std from training coefficients."""
        if not isinstance(coeffs, Tensor):
            coeffs = torch.as_tensor(np.asarray(coeffs), dtype=torch.float32)
        self.data_mean.copy_(coeffs.mean(0))
        self.data_std.copy_(coeffs.std(0).clamp(min=1e-6))

    def _to_std(self, coeffs: Tensor) -> Tensor:
        return (coeffs - self.data_mean) / self.data_std

    def _from_std(self, z: Tensor) -> Tensor:
        return z * self.data_std + self.data_mean

    # ------------------------------------------------------------------
    # Core differentiable interface
    # ------------------------------------------------------------------

    def log_prob(self, coeffs: Tensor) -> Tensor:
        """Per-sample log p(coeffs).  (B, 4) → (B,)."""
        B = coeffs.shape[0]
        x = self._to_std(coeffs)

        # Standardization contributes -Σ log σ_i per sample
        log_det = torch.full(
            (B,),
            -torch.log(self.data_std).sum().item(),
            device=coeffs.device,
            dtype=coeffs.dtype,
        )

        for layer in self.layers:
            x, log_det = layer(x, log_det)

        # Base distribution N(0, I)
        log_base = -0.5 * (x**2 + math.log(2.0 * math.pi)).sum(dim=1)
        return log_base + log_det

    def encode(self, coeffs: Tensor) -> Tensor:
        """Data → latent.  (B, 4) → (B, 4)."""
        x = self._to_std(coeffs)
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            x, log_det = layer(x, log_det)
        return x

    def decode(self, z: Tensor) -> Tensor:
        """Latent → data.  (B, 4) → (B, 4).  Pure bijection, no clamping."""
        x = z
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x, log_det)
        return self._from_std(x)

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """Sample n coefficient vectors from the learned distribution."""
        device = self.data_mean.device
        dtype = self.data_mean.dtype
        z = torch.randn(n, self.dim, device=device, dtype=dtype, generator=generator)
        with torch.no_grad():
            return self.decode(z)


# ===================================================================
# _AffineCouplingFlow (baseline for validation only)
# ===================================================================


class _AffineCoupling(nn.Module):
    """Single tanh-bounded affine coupling layer."""

    def __init__(self, dim: int, mask: Tensor, hidden_dim: int = 64):
        super().__init__()
        self.register_buffer("mask", mask.bool())
        n_pass = int(mask.sum().item())
        n_transform = dim - n_pass

        self.scale_net = nn.Sequential(
            nn.Linear(n_pass, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_transform),
            nn.Tanh(),
        )
        self.shift_net = nn.Sequential(
            nn.Linear(n_pass, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_transform),
        )

    def forward(self, x: Tensor, log_det: Tensor) -> tuple[Tensor, Tensor]:
        x_p = x[:, self.mask]
        x_t = x[:, ~self.mask]
        s = self.scale_net(x_p)  # (B, n_t), in (-1, 1)
        t = self.shift_net(x_p)
        z_t = x_t * torch.exp(s) + t
        z = x.clone()
        z[:, ~self.mask] = z_t
        return z, log_det + s.sum(dim=1)

    def inverse(self, z: Tensor, log_det: Tensor) -> tuple[Tensor, Tensor]:
        z_p = z[:, self.mask]
        z_t = z[:, ~self.mask]
        s = self.scale_net(z_p)
        t = self.shift_net(z_p)
        x_t = (z_t - t) * torch.exp(-s)
        x = z.clone()
        x[:, ~self.mask] = x_t
        return x, log_det - s.sum(dim=1)


class _AffineCouplingFlow(nn.Module):
    """Affine RealNVP baseline (not shipped as default).

    Kept so the validation notebook can compare spline vs. affine NLL.
    Exposes the same interface as NeuralSplineFlow.
    """

    def __init__(self, dim: int = 4, n_layers: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.dim = dim

        layers = []
        for i in range(n_layers):
            mask = torch.zeros(dim, dtype=torch.bool)
            if i % 2 == 0:
                mask[: dim // 2] = True
            else:
                mask[dim // 2 :] = True
            layers.append(_AffineCoupling(dim, mask, hidden_dim))
        self.layers = nn.ModuleList(layers)

        self.register_buffer("data_mean", torch.zeros(dim))
        self.register_buffer("data_std", torch.ones(dim))

    def fit_scaler(self, coeffs) -> None:
        if not isinstance(coeffs, Tensor):
            coeffs = torch.as_tensor(np.asarray(coeffs), dtype=torch.float32)
        self.data_mean.copy_(coeffs.mean(0))
        self.data_std.copy_(coeffs.std(0).clamp(min=1e-6))

    def _to_std(self, coeffs: Tensor) -> Tensor:
        return (coeffs - self.data_mean) / self.data_std

    def _from_std(self, z: Tensor) -> Tensor:
        return z * self.data_std + self.data_mean

    def log_prob(self, coeffs: Tensor) -> Tensor:
        B = coeffs.shape[0]
        x = self._to_std(coeffs)
        log_det = torch.full(
            (B,),
            -torch.log(self.data_std).sum().item(),
            device=coeffs.device,
            dtype=coeffs.dtype,
        )
        for layer in self.layers:
            x, log_det = layer(x, log_det)
        log_base = -0.5 * (x**2 + math.log(2.0 * math.pi)).sum(dim=1)
        return log_base + log_det

    def encode(self, coeffs: Tensor) -> Tensor:
        x = self._to_std(coeffs)
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            x, log_det = layer(x, log_det)
        return x

    def decode(self, z: Tensor) -> Tensor:
        x = z
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x, log_det)
        return self._from_std(x)

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        device = self.data_mean.device
        dtype = self.data_mean.dtype
        z = torch.randn(n, self.dim, device=device, dtype=dtype, generator=generator)
        with torch.no_grad():
            return self.decode(z)
