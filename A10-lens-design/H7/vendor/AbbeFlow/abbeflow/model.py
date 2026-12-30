"""Public API: GlassFlow, Glass, GlassMatch.

Users import and call:
    from abbeflow import GlassFlow
    gf = GlassFlow.pretrained()
    logp = gf.log_prob(nd, vd)
    glass = gf.decode(z)
    matches = gf.nearest_real(nd, vd, k=3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .buchdahl import buchdahl_index, abbe_from_coeffs
from .catalog import CatalogTable
from .flow import NeuralSplineFlow
from .lift import nd_vd_to_coeffs
from .version import COEFF_CONVENTION


# ===================================================================
# Dataclasses
# ===================================================================


@dataclass(frozen=True)
class Glass:
    """A glass defined by its Buchdahl coefficients; may carry autograd."""

    coeffs: Tensor  # [nd, c1, c2, c3]; shape (4,) or (B, 4)

    @property
    def nd(self) -> Tensor:
        return self.coeffs[..., 0]

    @property
    def vd(self) -> Tensor:
        _, vd = abbe_from_coeffs(self.coeffs)
        return vd

    def index_at(self, wavelength_um) -> Tensor:
        """Refractive index at the given wavelength(s) in µm.  Differentiable."""
        return buchdahl_index(self.coeffs, wavelength_um)


@dataclass(frozen=True)
class GlassMatch:
    """A single result from nearest_real."""

    name: str
    manufacturer: str
    nd: float
    vd: float
    coeffs: Tensor  # [nd, c1, c2, c3]
    distance: float  # standardized 4D coeff distance to query
    equivalents: tuple[str, ...]  # cross-catalog near-duplicates


# ===================================================================
# GlassFlow — public wrapper
# ===================================================================


class GlassFlow:
    """Learned prior over the optical glass manifold.

    Loading
    -------
        gf = GlassFlow.pretrained()   # shipped v1 bundle
        gf = GlassFlow.load(path)     # user-trained bundle

    Inference
    ---------
        gf.log_prob(nd, vd)           # (B,) differentiable density
        gf.decode(z)                  # latent → Glass
        gf.encode(nd, vd)             # (nd,Vd) → latent z
        gf.sample(n)                  # (n, 2) → (nd, Vd)
        gf.nearest_real(nd, vd, k=3)  # list[GlassMatch]
    """

    def __init__(
        self,
        flow: NeuralSplineFlow,
        catalog: CatalogTable,
        coeff_convention: dict,
    ):
        self._flow = flow
        self._catalog = catalog
        self._conv = coeff_convention

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def pretrained(cls) -> "GlassFlow":
        """Load the shipped pretrained bundle (installed in-wheel)."""
        try:
            from importlib.resources import files

            bundle_path = files("abbeflow.pretrained").joinpath("abbeflow_v1.pt")
            bundle = torch.load(
                str(bundle_path), map_location="cpu", weights_only=False
            )
        except (FileNotFoundError, TypeError, ModuleNotFoundError) as e:
            raise FileNotFoundError(
                "Pretrained bundle 'abbeflow_v1.pt' not found. "
                "Run `python -m abbeflow.train` to generate it, or install a "
                "release wheel that ships the bundle."
            ) from e
        return cls._from_bundle(bundle)

    @classmethod
    def load(cls, path: str) -> "GlassFlow":
        """Load a user-trained bundle from *path*."""
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        return cls._from_bundle(bundle)

    @classmethod
    def _from_bundle(cls, bundle: dict[str, Any]) -> "GlassFlow":
        conv = bundle.get("coeff_convention", {})
        if conv != COEFF_CONVENTION:
            raise RuntimeError(
                f"Bundle coefficient convention mismatch.\n"
                f"  Bundle : {conv}\n"
                f"  Running: {COEFF_CONVENTION}\n"
                "Retrain the bundle with the current code, or use the matching release."
            )

        cfg = bundle["flow_config"]
        flow = NeuralSplineFlow(**cfg)
        flow.load_state_dict(bundle["flow_state_dict"])
        flow.eval()

        bundle["flow_state_dict"].get(
            "data_std",
            flow.data_std,
        )

        catalog = CatalogTable.from_bundle(bundle["catalog"], data_std=flow.data_std)
        return cls(flow, catalog, conv)

    # ------------------------------------------------------------------
    # Device management
    # ------------------------------------------------------------------

    def to(self, device) -> "GlassFlow":
        """Move flow (and catalog buffers) to *device*."""
        self._flow = self._flow.to(device)
        # Move catalog tensors
        ct = self._catalog
        ct.nd_vals = ct.nd_vals.to(device)
        ct.vd_vals = ct.vd_vals.to(device)
        ct.coeffs = ct.coeffs.to(device)
        ct.fit_rmse = ct.fit_rmse.to(device)
        ct.equiv_ids = ct.equiv_ids.to(device)
        ct.data_std = ct.data_std.to(device)
        ct._coeffs_std = ct._coeffs_std.to(device)
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_batch(self, nd, vd) -> tuple[Tensor, Tensor]:
        """Promote scalars / 0-d tensors to (B,) tensors, share device/dtype."""
        nd = torch.as_tensor(nd, dtype=torch.float32)
        vd = torch.as_tensor(vd, dtype=torch.float32)
        if nd.dim() == 0:
            nd = nd.unsqueeze(0)
        if vd.dim() == 0:
            vd = vd.unsqueeze(0)
        return nd, vd

    def _to_device(self, t: Tensor) -> Tensor:
        """Move tensor to the flow's device/dtype, preserving grad."""
        dev = self._flow.data_mean.device
        dtype = self._flow.data_mean.dtype
        return t.to(device=dev, dtype=dtype)

    # ------------------------------------------------------------------
    # Mode 1: Penalty / manifold prior
    # ------------------------------------------------------------------

    def log_prob(self, nd, vd) -> Tensor:
        """Differentiable log p(nd, vd) under the learned glass prior.

        Args:
            nd: scalar or (B,) tensor — refractive index at d-line.
            vd: scalar or (B,) tensor — Abbe number.

        Returns:
            (B,) tensor of log-probabilities. Gradients flow through nd and vd.

        Note: The density is over the lift's image; it scores how realistic a
        glass of this (nd, Vd) is, under the approximate Buchdahl lift.
        """
        nd, vd = self._ensure_batch(nd, vd)
        coeffs = nd_vd_to_coeffs(nd, vd)
        # Preserve device/dtype of input
        dev, dtype = nd.device, nd.dtype
        flow_mean = self._flow.data_mean.to(dev, dtype)
        flow_std = self._flow.data_std.to(dev, dtype)
        # Temporarily move buffers for the computation
        self._flow.data_mean = flow_mean
        self._flow.data_std = flow_std
        # Move layer weights to input device
        lp = self._flow.to(dev).log_prob(coeffs.to(dev))
        return lp

    def realism(self, nd, vd) -> Tensor:
        """Alias for log_prob — useful for one-off design audits."""
        return self.log_prob(nd, vd)

    # ------------------------------------------------------------------
    # Mode 2: Latent decode
    # ------------------------------------------------------------------

    def decode(self, z: Tensor) -> Glass:
        """Latent z → Glass.  Pure bijection; no clamping.

        Args:
            z: (4,) or (B, 4) latent vector.

        Returns:
            Glass whose .coeffs, .nd, .vd, .index_at() all carry gradients.
        """
        single = z.dim() == 1
        if single:
            z = z.unsqueeze(0)
        coeffs = self._flow.decode(z)
        if single:
            coeffs = coeffs.squeeze(0)
        return Glass(coeffs=coeffs)

    def encode(self, nd, vd) -> Tensor:
        """(nd, Vd) → latent z.  Lifts to coeffs first, then encodes.

        Round-trip decode(encode(nd,vd)) ≈ (nd,vd) up to lift error.
        """
        nd, vd = self._ensure_batch(nd, vd)
        coeffs = nd_vd_to_coeffs(nd, vd)
        return self._flow.encode(coeffs)

    def latent_prior(self, z: Tensor) -> Tensor:
        """½‖z‖²  — negative log-density of N(0, I) base distribution.

        Add `w * gf.latent_prior(z)` to your loss to keep z near the trained
        region.  Per-sample if z is (B, 4).
        """
        return 0.5 * (z**2).sum(dim=-1)

    def sample_latent(self, n: int = 1, requires_grad: bool = False) -> Tensor:
        """Sample n latent vectors from N(0, I₄)."""
        dev = self._flow.data_mean.device
        dtype = self._flow.data_mean.dtype
        z = torch.randn(n, self._flow.dim, device=dev, dtype=dtype)
        z.requires_grad_(requires_grad)
        return z

    # ------------------------------------------------------------------
    # Mode 3: Sampling
    # ------------------------------------------------------------------

    def sample(self, n: int, seed: int | None = None) -> Tensor:
        """Sample n plausible (nd, Vd) pairs.

        Returns:
            (n, 2) tensor columns [nd, vd].
        """
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self._flow.data_mean.device)
            gen.manual_seed(seed)
        with torch.no_grad():
            coeffs = self._flow.sample(n, generator=gen)
        nd = coeffs[:, 0]
        _, vd = abbe_from_coeffs(coeffs)
        return torch.stack([nd, vd], dim=1)

    def sample_glass(self, n: int, seed: int | None = None) -> list[Glass]:
        """Sample n Glass objects (full dispersion curves)."""
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self._flow.data_mean.device)
            gen.manual_seed(seed)
        with torch.no_grad():
            coeffs = self._flow.sample(n, generator=gen)
        return [Glass(coeffs=coeffs[i]) for i in range(n)]

    def sample_real(self, n: int, seed: int | None = None) -> list[GlassMatch]:
        """Generate n samples and snap each to the nearest real catalog glass."""
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self._flow.data_mean.device)
            gen.manual_seed(seed)
        with torch.no_grad():
            coeffs = self._flow.sample(n, generator=gen)
        results = []
        for i in range(n):
            matches = self._catalog.nearest_real(coeffs[i], k=1)
            m = matches[0]
            results.append(GlassMatch(**m))
        return results

    # ------------------------------------------------------------------
    # Mode 4: Snapping to real glasses
    # ------------------------------------------------------------------

    def nearest_real(
        self, nd, vd, k: int = 3
    ) -> list[GlassMatch] | list[list[GlassMatch]]:
        """Find k nearest real glasses in standardized 4D coeff space.

        Args:
            nd: scalar or (B,) tensor.
            vd: scalar or (B,) tensor.
            k: number of nearest glasses to return.

        Returns:
            list[GlassMatch] for a single query, or list[list[GlassMatch]] for a batch.
        """
        nd, vd = self._ensure_batch(nd, vd)
        B = nd.shape[0]
        with torch.no_grad():
            coeffs = nd_vd_to_coeffs(nd, vd)  # (B, 4)

        def _to_match(d: dict) -> GlassMatch:
            return GlassMatch(
                name=d["name"],
                manufacturer=d["manufacturer"],
                nd=d["nd"],
                vd=d["vd"],
                coeffs=d["coeffs"],
                distance=d["distance"],
                equivalents=d["equivalents"],
            )

        if B == 1:
            # Pass a single (4,) query so catalog returns list[dict]
            raw = self._catalog.nearest_real(coeffs[0], k=k)
            return [_to_match(d) for d in raw]
        else:
            raw = self._catalog.nearest_real(coeffs, k=k)
            return [[_to_match(d) for d in row] for row in raw]

    # ------------------------------------------------------------------
    # Mode 5: Physics convenience
    # ------------------------------------------------------------------

    def index_at(self, nd, vd, wavelength_um) -> Tensor:
        """Full dispersion n(λ) for (nd, Vd), batched and differentiable.

        Args:
            nd: scalar or (B,) tensor.
            vd: scalar or (B,) tensor.
            wavelength_um: scalar or (B,) tensor in µm.

        Returns:
            (B,) tensor of refractive indices.
        """
        nd, vd = self._ensure_batch(nd, vd)
        coeffs = nd_vd_to_coeffs(nd, vd)
        return buchdahl_index(coeffs, wavelength_um)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n = len(self._catalog)
        return f"GlassFlow(catalog_size={n}, flow={self._flow.__class__.__name__})"
