import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from frigate.config.camera.motion import MotionConfig
from frigate.config.config import RuntimeMotionConfig
from frigate.motion.bgsub_motion_mw import KNNMotionDetector, MOG2MotionDetector
from frigate.motion.factory_mw import create_motion_detector
from frigate.motion.improved_motion import ImprovedMotionDetector

FRAME_SHAPE = (300, 400)
OBJECT_BOX = (100, 100, 140, 180)


class _Metric(SimpleNamespace):
    def is_set(self) -> bool:
        return bool(self.value)


def ptz_stub():
    return SimpleNamespace(
        autotracker_enabled=_Metric(value=False),
        motor_stopped=_Metric(value=True),
        stop_time=_Metric(value=0),
    )


class TestBgSubMotion(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def config(self, **kwargs) -> RuntimeMotionConfig:
        kwargs = {
            "frame_height": 300,
            "improve_contrast": False,
            "threshold": 20,
            **kwargs,
        }
        return RuntimeMotionConfig(frame_shape=FRAME_SHAPE, **kwargs)

    def frame(self, with_object=False, background=100) -> np.ndarray:
        noisy = background + self.rng.normal(0, 2, FRAME_SHAPE)
        frame = np.clip(noisy, 0, 255).astype(np.uint8)
        if with_object:
            x1, y1, x2, y2 = OBJECT_BOX
            frame[y1:y2, x1:x2] = 180
        return frame

    def settle(self, detector, background=100, frames=60):
        for _ in range(frames):
            detector.detect(self.frame(background=background))

    def each_detector(self, **kwargs):
        for cls in (MOG2MotionDetector, KNNMotionDetector):
            with self.subTest(cls.__name__):
                ptz = ptz_stub()
                yield (
                    cls(FRAME_SHAPE, self.config(**kwargs), 5, ptz_metrics=ptz),
                    ptz,
                )

    def assert_finds_object(self, detector):
        boxes = detector.detect(self.frame(with_object=True))
        self.assertEqual(len(boxes), 1)
        for actual, expected in zip(boxes[0], OBJECT_BOX):
            self.assertAlmostEqual(actual, expected, delta=1)

    def test_default_method_is_stock_detector(self):
        self.assertEqual(MotionConfig().method.value, "improved")
        detector = create_motion_detector(FRAME_SHAPE, self.config(), 5)
        self.assertIs(type(detector), ImprovedMotionDetector)

    def test_factory_selects_method(self):
        for method, cls in (("mog2", MOG2MotionDetector), ("knn", KNNMotionDetector)):
            config = self.config(method=method)
            detector = create_motion_detector(FRAME_SHAPE, config, 5)
            self.assertIs(type(detector), cls)

    def test_calibrates_then_detects_object(self):
        for detector, _ in self.each_detector():
            self.assertTrue(detector.is_calibrating())
            self.settle(detector)
            self.assertFalse(detector.is_calibrating())
            self.assertEqual(detector.detect(self.frame()), [])
            self.assert_finds_object(detector)

    def test_boxes_are_not_shifted(self):
        height, width = FRAME_SHAPE
        boxes = {
            "center": OBJECT_BOX,
            "small": (200, 150, 208, 158),
            "top left": (0, 0, 20, 30),
            "bottom right": (width - 20, height - 30, width, height),
        }
        for name, (x1, y1, x2, y2) in boxes.items():
            for detector, _ in self.each_detector(contour_area=1):
                with self.subTest(name):
                    background = np.full(FRAME_SHAPE, 100, np.uint8)
                    for _ in range(60):
                        detector.detect(background)
                    frame = background.copy()
                    frame[y1:y2, x1:x2] = 180
                    # a single pixel is noise and must not add a box
                    frame[60, 300] = 180
                    self.assertEqual(detector.detect(frame), [(x1, y1, x2, y2)])

    def test_works_without_ptz_metrics(self):
        for cls in (MOG2MotionDetector, KNNMotionDetector):
            detector = cls(FRAME_SHAPE, self.config(), 5)
            self.settle(detector)
            self.assert_finds_object(detector)

    def test_mask_hides_motion(self):
        mask = {"m": {"coordinates": "0,0,0.5,0,0.5,1,0,1"}}
        for detector, _ in self.each_detector(mask=mask):
            self.settle(detector)
            self.assertEqual(detector.detect(self.frame(with_object=True)), [])

    def test_config_update_applies_contour_area(self):
        for detector, _ in self.each_detector():
            detector.config = self.config(contour_area=1000)
            detector.update_mask()
            self.settle(detector)
            self.assertEqual(detector.detect(self.frame(with_object=True)), [])

    def test_unset_optional_values(self):
        for detector, _ in self.each_detector(frame_height=None, contour_area=None):
            self.assertEqual(detector.motion_frame_size, FRAME_SHAPE)
            detector.detect(self.frame())

    def test_skip_motion_threshold(self):
        for detector, _ in self.each_detector(skip_motion_threshold=0.4):
            self.settle(detector)
            self.assertEqual(detector.detect(self.frame(background=160)), [])
            self.assertTrue(detector.is_calibrating())

    def test_finds_very_bright_object(self):
        for improve_contrast in (False, True):
            for detector, _ in self.each_detector(improve_contrast=improve_contrast):
                self.settle(detector)
                frame = self.frame()
                x1, y1, x2, y2 = OBJECT_BOX
                frame[y1:y2, x1:x2] = 250
                self.assertTrue(detector.detect(frame))

    def test_texture_change_ignores_light(self):
        pattern = self.rng.integers(60, 120, (30, 40)).repeat(10, 0).repeat(10, 1)
        x1, y1, x2, y2 = OBJECT_BOX

        for detector, _ in self.each_detector():
            self.assertEqual(detector.texture_change(OBJECT_BOX), 0)
            self.settle(detector, background=pattern)

            lit = self.frame(background=pattern)
            lit[y1:y2, x1:x2] = np.clip(lit[y1:y2, x1:x2] * 1.8, 0, 255)
            self.assertTrue(detector.detect(lit))
            light = detector.texture_change(OBJECT_BOX)

            detector.detect(self.frame(with_object=True, background=pattern))
            larger_box = (x1 - 5, y1 - 5, x2 + 5, y2 + 5)
            person = detector.texture_change(larger_box)

            self.assertLess(light, 0.3)
            self.assertGreater(person, 0.6)

    def test_texture_change_ignores_masked_pixels(self):
        """Masked pixels have no background, which must not look like an object."""
        pattern = self.rng.integers(60, 120, (30, 40)).repeat(10, 0).repeat(10, 1)
        mask = {"m": {"coordinates": "0,0,0.3,0,0.3,1,0,1"}}
        for detector, _ in self.each_detector(mask=mask):
            self.settle(detector, background=pattern)
            detector.detect(self.frame(background=pattern))
            self.assertLess(detector.texture_change(OBJECT_BOX), 0.3)

            detector.detect(self.frame(with_object=True, background=pattern))
            self.assertGreater(detector.texture_change(OBJECT_BOX), 0.6)

            # nothing to compare
            self.assertEqual(detector.texture_change((10, 10, 60, 60)), 0)

    def test_texture_change_outside_of_frame(self):
        for detector, _ in self.each_detector():
            self.settle(detector, frames=2)
            self.assertEqual(detector.texture_change((900, 900, 950, 950)), 0)

    def test_recovers_after_ptz_stops(self):
        """Motion must still be detected after autotracking moves the camera."""
        for detector, ptz in self.each_detector():
            self.settle(detector)
            ptz.autotracker_enabled.value = True
            ptz.motor_stopped.value = False
            self.assertEqual(detector.detect(self.frame()), [(40, 30, 360, 270)])

            # the new scene has a different background
            ptz.motor_stopped.value = True
            ptz.stop_time.value = 1.0
            self.assertEqual(detector.detect(self.frame(background=60)), [])
            self.assertTrue(detector.is_calibrating())
            self.settle(detector, background=60)
            self.assertFalse(detector.is_calibrating())
            boxes = [
                detector.detect(self.frame(with_object=True, background=60))
                for _ in range(5)
            ]
            self.assertTrue(all(boxes))


class TestBgSubMotionOpenCV(TestBgSubMotion):
    """Repeats the tests without the native library for MOG2."""

    def setUp(self):
        super().setUp()
        patcher = patch(
            "frigate.motion.bgsub_motion_mw.load_library", return_value=None
        )
        patcher.start()
        self.addCleanup(patcher.stop)


if __name__ == "__main__":
    unittest.main()
