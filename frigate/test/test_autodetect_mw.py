import os
import tempfile
import unittest
from unittest.mock import patch

from frigate.config import FrigateConfig
from frigate.config.autodetect_mw import add_resolution, save_detected_resolutions
from frigate.config.camera.detect import DetectConfig
from frigate.config.config import stream_info_retriever

CONFIG = """\
# my cameras
mqtt:
  enabled: false

detect:
  autodetect_resolution: true

cameras:
  # the driveway
  front:
    ffmpeg:
      inputs:
        - path: rtsp://127.0.0.1:8554/front
          roles:
            - detect
    detect: # distant
      fps: 5 # enough

  # no detect section
  back:
    ffmpeg:
      inputs:
        - path: rtsp://127.0.0.1:8554/back
          roles:
            - detect
"""

GOOD = {"has_valid_video": True, "width": 1536, "height": 576}
FAILED = {"has_valid_video": False}


class TestAddResolution(unittest.TestCase):
    def test_only_adds_two_lines(self):
        new = add_resolution(CONFIG, "front", 1536, 576)
        added = ["      width: 1536 # autodetected", "      height: 576 # autodetected"]
        lines = [" ".join(line.split()) for line in new.splitlines()]
        for line in added:
            self.assertEqual(lines.count(line.strip()), 1)
        self.assertEqual(
            [line for line in lines if "autodetected" not in line],
            [" ".join(line.split()) for line in CONFIG.splitlines()],
        )

    def test_adds_missing_or_empty_section(self):
        for text in (CONFIG, CONFIG + "    detect:\n"):
            with self.subTest(text=text[-20:]):
                new = add_resolution(text, "back", 704, 480)
                self.assertEqual(new.count("# autodetected"), 2)
                self.assertIn("  # no detect section\n  back:\n", new)

    def test_keeps_configured_resolution(self):
        camera = CONFIG.replace("fps: 5", "width: 640\n      height: 360")
        shared = CONFIG.replace("detect:\n", "detect:\n  width: 1\n  height: 1\n", 1)
        self.assertIsNone(add_resolution(camera, "front", 1536, 576))
        self.assertIsNone(add_resolution(shared, "front", 1536, 576))

    def test_refuses_to_change_a_shared_section(self):
        text = CONFIG.replace("detect: # distant", "detect: &shared") + (
            "    detect: *shared\n"
        )
        with self.assertRaises(ValueError):
            add_resolution(text, "front", 1536, 576)


class TestSaveDetectedResolutions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "config.yml")
        self.addCleanup(stream_info_retriever.stream_cache.clear)
        env = patch.dict(os.environ, {"CONFIG_FILE": self.path})
        env.start()
        self.addCleanup(env.stop)

    def start(self, text, front, back):
        """Save the config and do the same as a start of Frigate."""
        stream_info_retriever.stream_cache.clear()
        stream_info_retriever.stream_cache.update(
            {
                "rtsp://127.0.0.1:8554/front": front,
                "rtsp://127.0.0.1:8554/back": back,
            }
        )
        with open(self.path, "w") as f:
            f.write(text)
        config = FrigateConfig.parse(text, is_json=False)
        save_detected_resolutions(config)
        with open(self.path) as f:
            return config, f.read()

    def test_is_opt_in(self):
        self.assertFalse(DetectConfig().autodetect_resolution)
        text = CONFIG.replace("autodetect_resolution: true", "enabled: true")
        self.assertEqual(self.start(text, GOOD, GOOD)[1], text)

    def test_saved_config_is_used_by_the_next_start(self):
        _, saved = self.start(CONFIG, GOOD, {**GOOD, "width": 704, "height": 480})
        # failed streams do not matter anymore
        with self.assertNoLogs("frigate.config.autodetect_mw", "WARNING"):
            config, unchanged = self.start(saved, FAILED, FAILED)
        self.assertEqual(config.cameras["front"].frame_shape, (576, 1536))
        self.assertEqual(config.cameras["back"].frame_shape, (480, 704))
        self.assertEqual(unchanged, saved)

    def test_default_is_never_saved(self):
        with self.assertLogs("frigate.config.autodetect_mw", "WARNING") as logs:
            config, saved = self.start(CONFIG, GOOD, FAILED)
        self.assertEqual(config.cameras["back"].frame_shape, (720, 1280))
        self.assertIn("back", logs.output[0])
        self.assertNotIn("1280", saved)
        self.assertEqual(saved.count("# autodetected"), 2)

    def test_warns_once_about_a_large_resolution(self):
        large = {**GOOD, "width": 2560, "height": 1440}
        limit = {**GOOD, "width": 1920, "height": 1080}
        with self.assertLogs("frigate.config.autodetect_mw", "WARNING") as logs:
            _, saved = self.start(CONFIG, large, limit)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("front was detected at 2560x1440", logs.output[0])
        self.assertTrue(logs.output[0].endswith("1280x720"))
        self.assertIn("width: 2560", saved)
        with self.assertNoLogs("frigate.config.autodetect_mw", "WARNING"):
            self.start(saved, large, limit)

    def test_read_only_config_does_not_stop_the_start(self):
        with patch("frigate.config.autodetect_mw.os.access", return_value=False):
            self.assertEqual(self.start(CONFIG, GOOD, GOOD)[1], CONFIG)


if __name__ == "__main__":
    unittest.main()
