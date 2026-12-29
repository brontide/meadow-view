"""Motion detectors based on OpenCV background subtractors (MOG2 and KNN)."""

import logging
from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from frigate.camera import PTZMetrics
from frigate.config.config import RuntimeMotionConfig
from frigate.motion import MotionDetector
from frigate.motion.mog2_mw import NativeMOG2, load_library
from frigate.util.image import grab_cv2_contours

logger = logging.getLogger(__name__)

# contour_area is defined relative to this frame height
REFERENCE_FRAME_HEIGHT = 100

# limits the number of motion boxes produced by noisy scenes
MAX_CONTOURS = 10
MAX_LIGHTNING_BOXES = 4

# image noise, keeps flat areas from having a random texture
TEXTURE_NOISE = 4

CONTRAST_FRAME_HISTORY = 50


class BgSubMotionDetector(MotionDetector):
    """Shared detection logic, subclasses only provide the subtractor."""

    @abstractmethod
    def _create_subtractor(self) -> cv2.BackgroundSubtractor | NativeMOG2:
        """Create an untrained background subtractor from the current config."""

    def __init__(
        self,
        frame_shape: tuple[int, ...],
        config: RuntimeMotionConfig,
        fps: int,
        ptz_metrics: PTZMetrics | None = None,
        name: str = "bgsub",
    ) -> None:
        self.name = name
        self.config = config
        self.frame_shape = frame_shape
        frame_height = config.frame_height or frame_shape[0]
        self.resize_factor = frame_shape[0] / frame_height
        self.motion_frame_size = (
            frame_height,
            frame_height * frame_shape[1] // frame_shape[0],
        )
        self.contrast_values = np.zeros((CONTRAST_FRAME_HISTORY, 2), np.uint8)
        self.contrast_values[:, 1:2] = 255
        self.contrast_values_index = 0
        self.ptz_metrics = ptz_metrics
        self.last_stop_time: float | None = None
        self._current_frame: np.ndarray | None = None
        self._background: np.ndarray | None = None
        self.update_mask()

    @property
    def history(self) -> int:
        """Number of frames the background model remembers."""
        return max(50, min(2000, int(1 / max(self.config.frame_alpha, 1e-6))))

    @property
    def min_contour_area(self) -> float:
        """Minimum contour area scaled to the size of the motion frame."""
        scale = self.motion_frame_size[0] / REFERENCE_FRAME_HEIGHT
        return (self.config.contour_area or 0) * scale**2

    def is_calibrating(self) -> bool:
        return self.calibrating

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if not self.config.enabled:
            return []

        # if ptz motor is moving from autotracking, quickly return
        # a single box that is 80% of the frame
        if self.ptz_metrics is not None and (
            self.ptz_metrics.autotracker_enabled.value
            and not self.ptz_metrics.motor_stopped.is_set()
        ):
            return [
                (
                    int(self.frame_shape[1] * 0.1),
                    int(self.frame_shape[0] * 0.1),
                    int(self.frame_shape[1] * 0.9),
                    int(self.frame_shape[0] * 0.9),
                )
            ]

        resized_frame = cv2.resize(
            frame[0 : self.frame_shape[0], 0 : self.frame_shape[1]],
            dsize=(self.motion_frame_size[1], self.motion_frame_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        if self.config.improve_contrast:
            resized_frame = self._improve_contrast(resized_frame)

        self._current_frame = resized_frame
        self._background = None

        # the camera now looks at a different scene, so relearn the background
        if self._ptz_just_stopped():
            self.bg_subtractor = self._create_subtractor()
            self.bg_subtractor.apply(resized_frame, learningRate=1)
            self.calibrating = True
            return []

        # learn quickly while calibrating, then use the rate implied by history
        thresh = self._get_foreground(
            resized_frame, self.config.delta_alpha if self.calibrating else -1
        )

        # remove single pixel noise, then fill holes. a 2x2 kernel has no center, so
        # the dilation needs the opposite anchor or it moves everything by a pixel
        kernel = np.ones((2, 2), np.uint8)
        thresh = cv2.erode(thresh, kernel)
        thresh = cv2.dilate(thresh, kernel, anchor=(0, 0))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        contours = grab_cv2_contours(
            cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        )

        motion_boxes: list[tuple[int, int, int, int]] = []
        total_contour_area: float = 0
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:MAX_CONTOURS]:
            contour_area = cv2.contourArea(c)
            total_contour_area += contour_area
            if contour_area > self.min_contour_area:
                x, y, w, h = cv2.boundingRect(c)
                motion_boxes.append(
                    (
                        int(x * self.resize_factor),
                        int(y * self.resize_factor),
                        int((x + w) * self.resize_factor),
                        int((y + h) * self.resize_factor),
                    )
                )

        pct_motion = total_contour_area / (
            self.motion_frame_size[0] * self.motion_frame_size[1]
        )

        if (
            self.config.skip_motion_threshold is not None
            and pct_motion > self.config.skip_motion_threshold
        ):
            self.calibrating = True
            return []

        if pct_motion > self.config.lightning_threshold:
            self.calibrating = True
            return motion_boxes[:MAX_LIGHTNING_BOXES]

        # once the scene has settled, assume the background has been learned
        if pct_motion < 0.05 and len(motion_boxes) <= 4:
            self.calibrating = False

        return motion_boxes

    def _get_foreground(self, frame: np.ndarray, learning_rate: float) -> np.ndarray:
        """Update the background, returns 255 for foreground that is not masked."""
        foreground = np.asarray(
            self.bg_subtractor.apply(frame, learningRate=learning_rate)
        )

        # already done by the native library
        if isinstance(self.bg_subtractor, NativeMOG2):
            return foreground

        # shadows are marked as 127, only keep pixels that are certainly foreground
        foreground = cv2.bitwise_and(foreground, self.visible)
        return cv2.threshold(foreground, 254, 255, cv2.THRESH_BINARY)[1]

    def texture_change(self, box: Sequence[int]) -> float:
        """Get how different a box of the last frame looks from the background.

        Headlights and shadows change the brightness of a surface but not its pattern,
        while an object hides the pattern.

        Args:
            box: Motion box in the coordinates of the detect frame

        Returns:
            0 if the pattern is the same, around 1 if it is unrelated
        """
        if self._current_frame is None:
            return 0

        # only created when it is needed since it takes about as long as the detection
        if self._background is None:
            self._background = np.asarray(self.bg_subtractor.getBackgroundImage())

        x_min, y_min, x_max, y_max = (int(v / self.resize_factor) for v in box)
        area = np.s_[y_min : y_max + 1, x_min : x_max + 1]
        # masked pixels may not have a background
        visible = self.visible[area] > 0
        current = self._current_frame[area][visible].astype(np.float32)
        background = self._background[area][visible].astype(np.float32)
        if current.size == 0:
            return 0

        # normalized correlation, which does not depend on brightness or contrast
        current -= current.mean()
        background -= background.mean()
        correlation = (current * background).sum() / (
            np.sqrt((current**2).sum() * (background**2).sum())
            + current.size * TEXTURE_NOISE
        )
        return 1 - float(correlation)

    def _improve_contrast(self, frame: np.ndarray) -> np.ndarray:
        """Stretch contrast using a moving average of the brightness range."""
        min_value = np.percentile(frame, 4).astype(np.uint8)
        max_value = np.percentile(frame, 96).astype(np.uint8)

        # skip contrast calcs if the image is a single color
        if min_value >= max_value:
            return frame

        self.contrast_values[self.contrast_values_index] = [min_value, max_value]
        self.contrast_values_index = (
            self.contrast_values_index + 1
        ) % CONTRAST_FRAME_HISTORY

        avg_min, avg_max = np.mean(self.contrast_values, axis=0)
        clipped = np.clip(frame, avg_min, avg_max)
        stretched: np.ndarray = (
            ((clipped - avg_min) / (avg_max - avg_min)) * 255
        ).astype(np.uint8)
        return stretched

    def _ptz_just_stopped(self) -> bool:
        """Return True once for each time autotracking stops the motor."""
        if self.ptz_metrics is None or not (
            self.ptz_metrics.autotracker_enabled.value
            and self.ptz_metrics.motor_stopped.is_set()
        ):
            return False

        stop_time = self.ptz_metrics.stop_time.value

        # value is 0 on startup or when motor is moving
        if stop_time == 0 or stop_time == self.last_stop_time:
            return False

        self.last_stop_time = stop_time
        return True

    def update_mask(self) -> None:
        resized_mask = cv2.resize(
            self.config.rasterized_mask,
            dsize=(self.motion_frame_size[1], self.motion_frame_size[0]),
            interpolation=cv2.INTER_AREA,
        )
        self.visible = np.where(resized_mask == 0, 0, 255).astype(np.uint8)

        # this is called after every config change, so recreate the subtractor
        # to pick up changes to the threshold and frame_alpha
        self.bg_subtractor = self._create_subtractor()
        self.calibrating = True

    def stop(self) -> None:
        """Stop the motion detector."""


class MOG2MotionDetector(BgSubMotionDetector):
    """Models each pixel as a mixture of gaussians."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # not in _create_subtractor, which runs again after every config change
        if not isinstance(self.bg_subtractor, NativeMOG2):
            logger.warning("%s: Using OpenCV for MOG2", self.name)

    def _create_subtractor(self) -> cv2.BackgroundSubtractor | NativeMOG2:
        library = load_library()
        if library is not None:
            return NativeMOG2(
                library, self.visible, self.history, self.config.threshold
            )

        return cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.config.threshold,
            detectShadows=True,
        )


class KNNMotionDetector(BgSubMotionDetector):
    """Compares each pixel to its nearest recent samples."""

    def _create_subtractor(self) -> cv2.BackgroundSubtractor:
        return cv2.createBackgroundSubtractorKNN(
            history=self.history,
            dist2Threshold=self.config.threshold,
            detectShadows=True,
        )
