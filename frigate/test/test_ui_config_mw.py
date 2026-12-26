"""Tests for the meadow-view UI config additions."""

import unittest

from pydantic import ValidationError

from frigate.config.ui import UIConfig


class TestInferenceThresholdConfig(unittest.TestCase):
    def test_defaults_match_stock_frontend_thresholds(self):
        threshold = UIConfig().inference_threshold
        self.assertEqual((threshold.warning, threshold.error), (50, 100))

    def test_one_value_can_be_set_alone(self):
        threshold = UIConfig(inference_threshold={"warning": 75}).inference_threshold
        self.assertEqual((threshold.warning, threshold.error), (75, 100))

    def test_rejects_zero(self):
        with self.assertRaises(ValidationError):
            UIConfig(inference_threshold={"error": 0})
