"""Catalog table container and nearest-real / equivalence logic.

The catalog is stored as a set of parallel tensors / lists in the bundle.
CatalogTable wraps them and provides nearest_real search in standardized
4D coefficient space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class _CatalogRow:
    catalog: str
    name: str
    nd: float
    vd: float
    coeffs: Tensor  # (4,)
    fit_rmse: float
    equiv_id: int


class CatalogTable:
    """In-memory catalog table for nearest-real lookups."""

    def __init__(
        self,
        catalog_names: list[str],
        glass_names: list[str],
        nd_vals: Tensor,  # (N,)
        vd_vals: Tensor,  # (N,)
        coeffs: Tensor,  # (N, 4)
        fit_rmse: Tensor,  # (N,)
        equiv_ids: Tensor,  # (N,) int
        data_std: Tensor,  # (4,) for distance normalization
    ):
        self.catalog_names = catalog_names  # list[str], length N
        self.glass_names = glass_names  # list[str], length N
        self.nd_vals = nd_vals
        self.vd_vals = vd_vals
        self.coeffs = coeffs
        self.fit_rmse = fit_rmse
        self.equiv_ids = equiv_ids
        self.data_std = data_std  # used for standardized distance

        # Pre-compute standardized catalog coefficients for fast nearest-search
        # (stored on same device/dtype as self.coeffs)
        self._coeffs_std = coeffs / data_std.to(coeffs.device, coeffs.dtype)

        # Equivalence: group name strings per equiv_id
        self._equiv_groups: dict[int, list[str]] = {}
        for i, eid in enumerate(equiv_ids.tolist()):
            tag = f"{catalog_names[i]}:{glass_names[i]}"
            self._equiv_groups.setdefault(int(eid), []).append(tag)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_bundle(cls, d: dict[str, Any], data_std: Tensor) -> "CatalogTable":
        """Reconstruct from the dict stored inside an abbeflow_v1.pt bundle."""
        return cls(
            catalog_names=d["catalog_names"],
            glass_names=d["glass_names"],
            nd_vals=d["nd_vals"],
            vd_vals=d["vd_vals"],
            coeffs=d["coeffs"],
            fit_rmse=d["fit_rmse"],
            equiv_ids=d["equiv_ids"],
            data_std=data_std,
        )

    def to_bundle_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for inclusion in the bundle."""
        return {
            "catalog_names": self.catalog_names,
            "glass_names": self.glass_names,
            "nd_vals": self.nd_vals,
            "vd_vals": self.vd_vals,
            "coeffs": self.coeffs,
            "fit_rmse": self.fit_rmse,
            "equiv_ids": self.equiv_ids,
        }

    # ------------------------------------------------------------------
    # Nearest-real search
    # ------------------------------------------------------------------

    def nearest_real(
        self,
        query_coeffs: Tensor,  # (4,) or (B, 4)
        k: int = 3,
    ) -> list[list[dict]]:
        """Find k nearest catalog glasses in standardized 4D coeff space.

        Distance metric: ‖(query_coeffs − catalog_coeffs) / data_std‖₂

        Args:
            query_coeffs: (4,) for a single query or (B, 4) for a batch.
            k: number of nearest glasses to return.

        Returns:
            For a single query: list of k dicts (sorted ascending by distance).
            For a batch: list of B lists of k dicts.
        """
        single = query_coeffs.dim() == 1
        if single:
            query_coeffs = query_coeffs.unsqueeze(0)  # (1, 4)

        # Move catalog to same device
        cat_std = self._coeffs_std.to(query_coeffs.device, query_coeffs.dtype)
        q_std = query_coeffs / self.data_std.to(query_coeffs.device, query_coeffs.dtype)

        # (B, N) pairwise distances
        diffs = q_std.unsqueeze(1) - cat_std.unsqueeze(0)  # (B, N, 4)
        dists = diffs.norm(dim=-1)  # (B, N)

        k_eff = min(k, len(self.glass_names))
        top_dists, top_idx = torch.topk(dists, k_eff, dim=1, largest=False)

        results = []
        for b in range(query_coeffs.shape[0]):
            row_results = []
            for rank in range(k_eff):
                idx = int(top_idx[b, rank].item())
                dist = float(top_dists[b, rank].item())
                eid = int(self.equiv_ids[idx].item())
                # Equivalents: all tags in the same cluster, excluding self
                self_tag = f"{self.catalog_names[idx]}:{self.glass_names[idx]}"
                equivs = tuple(
                    t for t in self._equiv_groups.get(eid, []) if t != self_tag
                )
                row_results.append(
                    {
                        "name": self.glass_names[idx],
                        "manufacturer": self.catalog_names[idx],
                        "nd": float(self.nd_vals[idx].item()),
                        "vd": float(self.vd_vals[idx].item()),
                        "coeffs": self.coeffs[idx].clone(),
                        "distance": dist,
                        "equivalents": equivs,
                    }
                )
            results.append(row_results)

        return results[0] if single else results

    def __len__(self) -> int:
        return len(self.glass_names)
