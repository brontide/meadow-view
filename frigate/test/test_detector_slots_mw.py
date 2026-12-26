import multiprocessing as mp
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from frigate.detectors.detector_config import ModelConfig
from frigate.detectors.openvino_slots_mw import (
    SlotPool,
    add_raw_image_input,
    load_slots,
)
from frigate.detectors.plugins.openvino import OvDetectorConfig
from frigate.object_detection.slots_mw import SlotDetectorRunner, uses_slots
from frigate.object_detection.util import tensor_transform
from frigate.util.image import UntrackedSharedMemory

WIDTH, HEIGHT = 6, 4


def make_config(slots=1, cpu_threads=0, path="/test.xml", **model):
    settings = {"input_tensor": "nchw", "input_dtype": "float", **model}
    config = OvDetectorConfig(
        type="openvino", device="CPU", slots=slots, cpu_threads=cpu_threads
    )
    config.model = ModelConfig(path=path, width=WIDTH, height=HEIGHT, **settings)
    return config


def make_model(shape):
    """Create a model that returns its input."""
    image = ops.parameter(shape, np.float32, name="image")
    return ov.Model([ops.add(image, np.float32(0))], [image], "test")


class FakeSlot:
    """Returns the first pixel as score, and waits until it is allowed to finish."""

    def __init__(self, is_helper=False, finish=None, error=None):
        self.is_helper = is_helper
        self.finish = finish
        self.error = error
        self.images = 0

    def detect(self, image):
        self.images += 1
        score = image[0, 0, 0, 0]
        if self.finish:
            self.finish.wait(5)
        if self.error:
            raise self.error
        return np.full((20, 6), score, np.float32)


class TestSlotOptions(unittest.TestCase):
    def test_stock_behavior_is_the_default(self):
        config = OvDetectorConfig(type="openvino", device="GPU")
        config.model = ModelConfig(path="/test.xml")
        self.assertFalse(uses_slots(config))
        self.assertFalse(uses_slots(SimpleNamespace(type="onnx")))

    def test_slots_are_used_when_configured(self):
        self.assertTrue(uses_slots(make_config(slots=0)))
        self.assertTrue(uses_slots(make_config(slots=4)))
        self.assertTrue(uses_slots(make_config(cpu_threads=4)))

    def test_unsupported_models_use_the_regular_detector(self):
        with self.assertLogs(level="WARNING"):
            self.assertFalse(uses_slots(make_config(slots=4, input_tensor="hwnc")))
            self.assertFalse(uses_slots(make_config(slots=4, model_type="dfine")))


class TestSlotPool(unittest.TestCase):
    def test_helper_is_only_used_when_nothing_else_is_free(self):
        helper, first, second = FakeSlot(True), FakeSlot(), FakeSlot()
        pool = SlotPool([helper, first, second])
        taken = [pool.take(), pool.take()]
        self.assertCountEqual(taken, [first, second])
        self.assertIs(pool.take(), helper)
        self.assertFalse(pool.wait_for_free(0.01))

        pool.give_back(helper)
        pool.give_back(first)
        self.assertTrue(pool.wait_for_free(0.01))
        self.assertIs(pool.take(), first)


class TestOpenVinoSlots(unittest.TestCase):
    def test_raw_image_is_converted_like_the_regular_detector(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, (1, HEIGHT, WIDTH, 3), np.uint8, endpoint=True)

        for layout, shape in (("nchw", [1, 3, 4, 6]), ("nhwc", [1, 4, 6, 3])):
            for dtype, divisor in (("float", 255), ("float_denorm", 1)):
                with self.subTest(layout=layout, dtype=dtype):
                    config = make_config(input_tensor=layout, input_dtype=dtype)
                    model = add_raw_image_input(make_model(shape), config)
                    result = ov.Core().compile_model(model, "CPU")(image)[0]

                    axes = tensor_transform(config.model.input_tensor)
                    expected = np.transpose(image, axes) if axes else image
                    np.testing.assert_allclose(
                        result, expected.astype(np.float32) / divisor, rtol=1e-5
                    )

    def test_loads_slots_and_helper(self):
        # an SSD model with one detection, and the brightest pixel as score
        image = ops.parameter([1, 3, HEIGHT, WIDTH], np.float32)
        score = ops.reduce_max(image, np.array([1, 2, 3]), True)
        parts = [np.zeros((1, 1, 1, 2)), np.full((1, 1, 1, 4), 0.5)]
        before, after = (ops.constant(part.astype(np.float32)) for part in parts)
        model = ov.Model([ops.concat([before, score, after], 3)], [image], "ssd")

        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/model.xml"
            ov.save_model(model, path)
            config = make_config(2, 1, path, model_type="ssd")
            pool = load_slots(config)

        self.assertEqual(pool.size, 3)
        slots = [pool.take() for _ in range(3)]
        self.assertEqual([slot.is_helper for slot in slots], [False, False, True])
        for value, slot in zip((51, 102, 255), slots):
            result = slot.detect(np.full((1, HEIGHT, WIDTH, 3), value, np.uint8))
            np.testing.assert_allclose(result[0], [0, value / 255] + [0.5] * 4, 1e-3)


class SlotRunnerTestCase(unittest.TestCase):
    """Creates a detector process without starting it."""

    runner_class = SlotDetectorRunner
    cameras = ("slot_a", "slot_b", "slot_c")

    def setUp(self):
        self.shms = {}
        self.addCleanup(self.delete_shms)
        for value, camera in enumerate(self.cameras, start=1):
            size = HEIGHT * WIDTH * 3
            image = self.create_shm(camera, size)
            image.buf[:] = bytes([value]) * size
            self.create_shm(f"out-{camera}", 480)

        self.queue = mp.Queue()
        self.stop_event = mp.Event()
        self.avg_speed, self.start_time = mp.Value("d", 0), mp.Value("d", 0)
        self.published = []
        self.publisher = SimpleNamespace(
            publish=self.published.append, stop=lambda: None
        )
        self.runner = self.runner_class(
            "test",
            self.queue,
            list(self.cameras),
            self.avg_speed,
            self.start_time,
            None,
            make_config(slots=2),
            self.stop_event,
        )

    def create_shm(self, name, size):
        self.shms[name] = UntrackedSharedMemory(name=name, create=True, size=size)
        return self.shms[name]

    def delete_shms(self):
        for shm in self.shms.values():
            shm.close()
            shm.unlink()

    def make_pool(self, *slots):
        return SlotPool(list(slots))

    def start(self, *slots, **options):
        thread = threading.Thread(
            target=self.runner.run_slots,
            args=(self.make_pool(*slots), self.publisher),
            kwargs=options,
        )
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(self.stop_event.set)

    def wait_for(self, condition):
        end = time.monotonic() + 5
        while not condition() and time.monotonic() < end:
            time.sleep(0.005)
        self.assertTrue(condition())

    def score(self, camera):
        return np.ndarray((20, 6), np.float32, self.shms[f"out-{camera}"].buf)[0, 1]


class TestSlotDetectorRunner(SlotRunnerTestCase):
    def test_results_are_returned_to_the_right_camera(self):
        self.start(FakeSlot(), FakeSlot())
        for camera in self.cameras * 5:
            self.queue.put(camera)
        self.wait_for(lambda: len(self.published) == 15)
        self.assertEqual([self.score(camera) for camera in self.cameras], [1, 2, 3])
        self.assertGreater(self.avg_speed.value, 0)
        self.assertEqual(self.start_time.value, 0)

    def test_runs_at_the_same_time_and_uses_the_helper_last(self):
        finish = threading.Event()
        self.addCleanup(finish.set)
        slots = [FakeSlot(finish=finish), FakeSlot(True, finish)]
        self.start(*slots)
        self.queue.put(self.cameras[0])
        self.wait_for(lambda: slots[0].images == 1)
        self.assertEqual(slots[1].images, 0)
        started = self.start_time.value
        self.assertGreater(started, 0)

        self.queue.put(self.cameras[1])
        self.wait_for(lambda: slots[1].images == 1)
        # the oldest detection is reported to the watchdog
        self.assertEqual(self.start_time.value, started)
        self.assertEqual(self.published, [])

        # waits in the queue until there is a free slot
        self.queue.put(self.cameras[2])
        finish.set()
        self.wait_for(lambda: len(self.published) == 3)

    def test_failed_detection_stops_the_process(self):
        self.queue.put(self.cameras[0])
        with self.assertLogs(level="ERROR"), self.assertRaises(RuntimeError):
            self.runner.run_slots(
                SlotPool([FakeSlot(error=RuntimeError("device lost"))]),
                self.publisher,
            )


if __name__ == "__main__":
    unittest.main()
