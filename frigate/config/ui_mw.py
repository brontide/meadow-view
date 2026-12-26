"""Meadow-view additions to the UI config."""

from pydantic import Field

from .base import FrigateBaseModel

__all__ = ["InferenceThresholdConfig"]


class InferenceThresholdConfig(FrigateBaseModel):
    warning: int = Field(
        default=50,
        ge=1,
        title="Warning threshold",
        description="Detector inference time in milliseconds above which the UI shows a warning.",
    )
    error: int = Field(
        default=100,
        ge=1,
        title="Error threshold",
        description="Detector inference time in milliseconds above which the UI shows an error.",
    )
