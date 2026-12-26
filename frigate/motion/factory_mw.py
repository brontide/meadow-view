"""Select the motion detector implementation from the camera config."""

from frigate.camera import PTZMetrics
from frigate.config.camera.motion_mw import MotionMethodEnum
from frigate.config.config import RuntimeMotionConfig
from frigate.motion import MotionDetector
from frigate.motion.bgsub_motion_mw import KNNMotionDetector, MOG2MotionDetector
from frigate.motion.improved_motion import ImprovedMotionDetector


def create_motion_detector(
    frame_shape: tuple[int, ...],
    config: RuntimeMotionConfig,
    fps: int,
    name: str = "motion",
    ptz_metrics: PTZMetrics | None = None,
) -> MotionDetector:
    """Create the motion detector configured by motion.method.

    Args:
        frame_shape: Height and width of the detect frame
        config: Motion configuration for the camera
        fps: Detect frame rate
        name: Camera name
        ptz_metrics: Autotracking metrics for the camera

    Returns:
        The configured detector, which is the stock detector by default
    """
    if config.method == MotionMethodEnum.mog2:
        return MOG2MotionDetector(
            frame_shape, config, fps, name=name, ptz_metrics=ptz_metrics
        )

    if config.method == MotionMethodEnum.knn:
        return KNNMotionDetector(
            frame_shape, config, fps, name=name, ptz_metrics=ptz_metrics
        )

    return ImprovedMotionDetector(
        frame_shape, config, fps, name=name, ptz_metrics=ptz_metrics
    )
