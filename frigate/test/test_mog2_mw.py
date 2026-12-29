import unittest
from unittest.mock import patch

import cv2
import numpy as np

from frigate.motion import mog2_mw
from frigate.motion.mog2_mw import NativeMOG2, load_library

FRAME_SHAPE = (90, 160)
HISTORY = 100
THRESHOLD = 16


class TestLoadLibrary(unittest.TestCase):
    def test_missing_library(self):
        load_library.cache_clear()
        self.addCleanup(load_library.cache_clear)
        with (
            patch.object(mog2_mw, "LIBRARY_PATH", "/missing.so"),
            self.assertLogs(mog2_mw.logger, "WARNING"),
        ):
            self.assertIsNone(load_library())


@unittest.skipIf(load_library() is None, "the native library is not installed")
class TestNativeMOG2(unittest.TestCase):
    """The result must be the same as with OpenCV, not only similar."""

    def native(self, visible=None) -> NativeMOG2:
        if visible is None:
            visible = np.full(FRAME_SHAPE, 255, np.uint8)
        return NativeMOG2(load_library(), visible, HISTORY, THRESHOLD)

    def opencv(self) -> cv2.BackgroundSubtractorMOG2:
        subtractor = cv2.createBackgroundSubtractorMOG2(HISTORY, THRESHOLD, True)
        subtractor.setShadowValue(0)
        return subtractor

    def frames(self, count=300):
        """Noise, foliage, a moving object with a shadow, black, and changing light."""
        rng = np.random.default_rng(0)
        height, width = FRAME_SHAPE
        scene = rng.integers(20, 220, FRAME_SHAPE).astype(np.float32)
        scene[:10] = 0
        for i in range(count):
            frame = scene + rng.normal(0, 3, FRAME_SHAPE)
            frame[:10] = 0
            # every pixel switches between several values
            frame[20:40] = rng.choice([40, 90, 140, 190, 240, 15], (20, width))
            x = i * 2 % width
            frame[50:80, x : x + 15] *= 0.7
            frame[45:70, x + 15 : x + 30] = 230
            if i % 100 > 80:
                frame *= 1.3
            yield np.clip(frame, 0, 255).astype(np.uint8)

    def test_same_result_as_opencv(self):
        # automatic, calibrating, slow, frozen, and a reset in the middle
        for rates in ([-1], [0.2], [0.001], [-1, 0], [-1] * 149 + [1]):
            with self.subTest(rates=rates[-2:]):
                native, opencv = self.native(), self.opencv()
                foreground = 0
                for i, frame in enumerate(self.frames()):
                    rate = rates[i % len(rates)]
                    actual = native.apply(frame, learningRate=rate)
                    expected = opencv.apply(frame, learningRate=rate)
                    np.testing.assert_array_equal(actual, expected)
                    foreground += np.count_nonzero(actual)
                    if i % 20 == 0:
                        np.testing.assert_array_equal(
                            native.getBackgroundImage(), opencv.getBackgroundImage()
                        )
                self.assertGreater(foreground, 0)

    def test_masked_pixels_are_skipped(self):
        visible = np.full(FRAME_SHAPE, 255, np.uint8)
        visible[30:60, 40:120] = 0
        masked, complete = self.native(visible), self.native()
        for frame in self.frames(100):
            expected = complete.apply(frame)
            expected[visible == 0] = 0
            np.testing.assert_array_equal(masked.apply(frame), expected)

        expected = complete.getBackgroundImage()
        expected[visible == 0] = 0
        np.testing.assert_array_equal(masked.getBackgroundImage(), expected)

    def test_frame_does_not_have_to_be_contiguous(self):
        native, opencv = self.native(), self.opencv()
        for frame in self.frames(10):
            view = np.repeat(frame, 2, axis=1)[:, ::2]
            np.testing.assert_array_equal(native.apply(view), opencv.apply(frame))

    def test_wrong_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.native().apply(np.zeros((10, 10), np.uint8))
        with self.assertRaises(Exception):
            self.native().apply(np.zeros(FRAME_SHAPE, np.float32))


if __name__ == "__main__":
    unittest.main()
