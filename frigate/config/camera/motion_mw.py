"""Meadow-view additions to the motion config."""

from enum import Enum

__all__ = ["MotionMethodEnum"]


class MotionMethodEnum(str, Enum):
    improved = "improved"
    mog2 = "mog2"
    knn = "knn"
