"""Faster replacement for OpenCV's MOG2 background subtractor on grayscale frames."""

import ctypes
import logging
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

# built from docker/meadowview/mog2/mog2_mw.cpp
LIBRARY_PATH = "/usr/local/lib/libmog2_mw.so"

# has to match the library
GAUSSIANS = 5

_float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_uint8_array = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL | None:
    """Load the native library, returns None if this image does not have it."""
    try:
        library = ctypes.CDLL(LIBRARY_PATH)
        library.mog2_mw_apply.restype = None
        library.mog2_mw_background.restype = None
    except (OSError, AttributeError) as err:
        logger.warning("Using OpenCV for MOG2, the faster library failed: %s", err)
        return None

    library.mog2_mw_apply.argtypes = [
        _uint8_array,  # frame
        _uint8_array,  # visible
        _uint8_array,  # foreground
        _float_array,  # weights
        _float_array,  # variances
        _float_array,  # means
        _uint8_array,  # used
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_float,
    ]
    library.mog2_mw_background.argtypes = [
        _uint8_array,  # background
        _float_array,  # weights
        _float_array,  # means
        _uint8_array,  # used
        ctypes.c_int,
    ]
    logger.info("Using the native library for MOG2")
    return library


class NativeMOG2:
    """MOG2 with the interface of OpenCV, except that masks and shadows are applied."""

    def __init__(
        self,
        library: ctypes.CDLL,
        visible: np.ndarray,
        history: int,
        var_threshold: float,
    ) -> None:
        """Create an untrained model.

        Args:
            library: Result of load_library
            visible: Has the size of the frames, pixels that are 0 are skipped
            history: Number of frames the model remembers
            var_threshold: Squared distance from the background, relative to its variance
        """
        self.library = library
        self.visible = np.ascontiguousarray(visible, np.uint8)
        self.history = history
        self.var_threshold = var_threshold
        self._reset()

    def _reset(self) -> None:
        shape = self.visible.shape
        self.frames = 0
        self.weights = np.zeros((GAUSSIANS, *shape), np.float32)
        self.variances = np.zeros((GAUSSIANS, *shape), np.float32)
        self.means = np.zeros((GAUSSIANS, *shape), np.float32)
        self.used = np.zeros(shape, np.uint8)

    def apply(self, frame: np.ndarray, learningRate: float = -1) -> np.ndarray:
        """Update the model with a frame.

        Args:
            frame: Grayscale frame
            learningRate: From 0 to 1, or negative to derive it from the history

        Returns:
            255 for foreground, 0 for background, shadows, and masked pixels
        """
        # the library does not know the size of the arrays
        if frame.shape != self.visible.shape:
            raise ValueError(f"Expected {self.visible.shape}, but got {frame.shape}")

        # same rules as OpenCV
        if learningRate >= 1:
            self._reset()
        self.frames += 1
        if learningRate < 0 or self.frames == 1:
            learningRate = 1 / min(2 * self.frames, self.history)

        foreground = np.empty(frame.shape, np.uint8)
        self.library.mog2_mw_apply(
            np.ascontiguousarray(frame),
            self.visible,
            foreground,
            self.weights,
            self.variances,
            self.means,
            self.used,
            frame.size,
            learningRate,
            self.var_threshold,
        )
        return foreground

    def getBackgroundImage(self) -> np.ndarray:
        """Get the learned background, which is 0 for masked pixels."""
        background = np.empty(self.visible.shape, np.uint8)
        self.library.mog2_mw_background(
            background, self.weights, self.means, self.used, background.size
        )
        return background
