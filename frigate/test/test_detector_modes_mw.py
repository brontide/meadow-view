import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from frigate.detector_benchmark_mw import get_model_config
from frigate.detector_modes_mw import Mode, format_modes, run_mode
from frigate.detectors.detector_config import ModelConfig


def save_model(shape, path):
    image = ops.parameter(shape, np.float32, name="image")
    ov.save_model(ov.Model([ops.relu(image)], [image], "test"), path)


class TestDetectorModes(unittest.TestCase):
    def test_run_mode_uses_all_images(self):
        images = [np.full((1, 4, 6, 3), value, np.uint8) for value in range(3)]
        seen = []
        throughput, durations = run_mode(
            lambda image: seen.append(int(image[0, 0, 0, 0])), images, 3, 0.05
        )
        self.assertEqual(set(seen), {0, 1, 2})
        self.assertEqual(len(durations), len(seen))
        self.assertGreater(throughput, 0)

    def test_format_modes(self):
        modes = [
            Mode("One at a time", None, 1, [20, 24], [0.04]),
            Mode("4 slots", None, 4, [33], [0.05]),
        ]
        report = format_modes(modes, 30)
        self.assertIn("+50%", report)
        self.assertIn("50 ms", report)
        self.assertIn("1.1", report)

    def test_other_model_uses_its_own_size(self):
        config = SimpleNamespace(
            type="openvino",
            model=ModelConfig(path="/a.xml", width=6, height=4, input_tensor="nchw"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.xml")
            save_model([1, 3, 512, 416], path)
            model = get_model_config(config, path)
            self.assertEqual((model.path, model.height, model.width), (path, 512, 416))
            self.assertEqual(config.model.width, 6)

            save_model([1, 3, -1, -1], path)
            with self.assertRaises(ValueError):
                get_model_config(config, path)
            with self.assertRaises(RuntimeError):
                get_model_config(config, os.path.join(directory, "missing.xml"))


if __name__ == "__main__":
    unittest.main()
