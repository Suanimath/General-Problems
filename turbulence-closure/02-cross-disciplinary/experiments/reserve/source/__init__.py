"""Offline iteration and fixed-metadata inspection for the reserved KF256 subset."""

from .cache import iter_trajectories, verified_info
from .catalog import Invalid, source_info

__all__ = ("iter_trajectories", "verified_info", "source_info", "Invalid")
