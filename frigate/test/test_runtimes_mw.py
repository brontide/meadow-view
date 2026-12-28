"""Tests for detector runtimes that are not part of the image."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from frigate.detectors import create_detector
from frigate.detectors.detector_types import api_types
from frigate.detectors.runtimes_mw import OPTIONAL_RUNTIMES, check_runtime

FIND_SPEC = "frigate.detectors.runtimes_mw.importlib.util.find_spec"


class TestOptionalRuntimes(unittest.TestCase):
    def test_detector_types_exist(self):
        for detector_type in OPTIONAL_RUNTIMES:
            self.assertIn(detector_type, api_types)

    def test_missing_runtime_explains_how_to_add_it(self):
        with patch(FIND_SPEC, return_value=None):
            for detector_type, (_, runtime) in OPTIONAL_RUNTIMES.items():
                with (
                    self.subTest(detector_type),
                    self.assertRaisesRegex(ImportError, f'EXTRA_RUNTIMES="{runtime}"'),
                ):
                    create_detector(SimpleNamespace(type=detector_type))

    def test_installed_runtime_is_accepted(self):
        with patch(FIND_SPEC, return_value=object()):
            for detector_type in OPTIONAL_RUNTIMES:
                check_runtime(detector_type)

    def test_other_detectors_are_not_checked(self):
        with patch(FIND_SPEC, return_value=None) as find_spec:
            check_runtime("openvino")

        find_spec.assert_not_called()
