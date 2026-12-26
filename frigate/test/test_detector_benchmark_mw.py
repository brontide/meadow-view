import unittest
import urllib.error
from unittest.mock import patch

from frigate.config import FrigateConfig
from frigate.detector_benchmark_mw import (
    MAX_DETECTORS,
    MEMORY_PER_DETECTOR,
    Result,
    format_report,
    get_frames,
    get_identical_detectors,
    get_max_count,
    get_recommended_count,
)


def make_results(*throughputs):
    return [
        Result(count, [throughput, throughput], [count / throughput] * 10)
        for count, throughput in enumerate(throughputs, start=1)
    ]


class TestDetectorBenchmark(unittest.TestCase):
    def test_recommends_count_before_gain_gets_small(self):
        for throughputs, expected in (
            ((54, 79, 84, 88), 2),
            ((50, 51, 51), 1),
            ((20, 40, 60), 3),
            ((50, 45), 1),
            ((50,), 1),
        ):
            with self.subTest(throughputs=throughputs):
                results = make_results(*throughputs)
                self.assertEqual(get_recommended_count(results), expected)

    def test_max_count(self):
        plenty = 100 * MEMORY_PER_DETECTOR
        self.assertEqual(get_max_count(20, plenty, None), MAX_DETECTORS)
        self.assertEqual(get_max_count(3, plenty, None), 3)
        self.assertEqual(get_max_count(20, plenty, 8), 8)
        self.assertEqual(get_max_count(20, 2 * MEMORY_PER_DETECTOR, None), 2)
        self.assertEqual(get_max_count(20, 0, None), 1)

    def test_unstable_results(self):
        self.assertTrue(Result(1, [50, 55]).is_stable)
        self.assertFalse(Result(1, [40, 60]).is_stable)

    def test_identical_detectors(self):
        config = FrigateConfig(
            mqtt={"enabled": False},
            detectors={
                "ov_0": {"type": "openvino", "device": "GPU"},
                "cpu": {"type": "openvino", "device": "CPU"},
                "ov_1": {"type": "openvino", "device": "GPU"},
            },
            cameras={
                "test": {
                    "ffmpeg": {
                        "inputs": [{"path": "rtsp://10.0.0.1/1", "roles": ["detect"]}]
                    },
                    "detect": {"width": 1280, "height": 720},
                }
            },
        )
        self.assertEqual(get_identical_detectors(config.detectors), ["ov_0", "ov_1"])
        self.assertEqual(get_identical_detectors(config.detectors, "cpu"), ["cpu"])

    def test_report(self):
        report = format_report(make_results(50, 75, 78), 30, 6, 3, 400 * 1024**2)
        self.assertIn("Recommended: 2 (configured: 3)", report)
        self.assertIn("+50%", report)
        self.assertIn("2.6  (now)", report)
        self.assertNotIn("varied", report)

    def test_report_when_limit_is_reached(self):
        results = make_results(20, 40)
        self.assertIn("than cameras", format_report(results, 10, 2, 1, 0))
        self.assertIn("were not measured", format_report(results, 30, 6, 1, 0))

    @patch("builtins.print")
    @patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline"))
    def test_random_images_when_api_is_not_available(self, _urlopen, _print):
        frames = get_frames(["test"], 320, 240)
        self.assertEqual([frame.shape for frame in frames], [(1, 240, 320, 3)])


if __name__ == "__main__":
    unittest.main()
