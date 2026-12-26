"""Meadow-view additions to the detect config."""

from enum import Enum

__all__ = ["MinimumRegionEnum"]


class MinimumRegionEnum(str, Enum):
    auto = "auto"
    native = "native"
