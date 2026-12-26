"""Run several detections at the same time with OpenVINO in one process."""

import copy
import logging
import threading
from typing import Any

import numpy as np
import openvino as ov
from openvino.preprocess import PrePostProcessor

from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputDTypeEnum,
)
from frigate.detectors.plugins import openvino as openvino_plugin

logger = logging.getLogger(__name__)


class SlotRunner:
    """Replaces the model runner of the OpenVINO detector with a single request."""

    def __init__(self, compiled_model: Any) -> None:
        self.compiled_model = compiled_model
        self._request = compiled_model.create_infer_request()

    def get_input_names(self) -> list[str]:
        """Get the only input."""
        return ["image"]

    def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Run the model and wait for the result, other threads can run meanwhile."""
        self._request.infer({0: inputs["image"]})
        return [tensor.data for tensor in self._request.output_tensors]


class Slot:
    """Can run one detection at a time."""

    def __init__(self, compiled_model: Any, detector: Any, is_helper: bool) -> None:
        self.is_helper = is_helper
        self._detector = copy.copy(detector)
        self._detector.runner = SlotRunner(compiled_model)

    def detect(self, image: np.ndarray) -> np.ndarray:
        """Run a detection.

        Args:
            image: Image in the size of the model, without any conversion
        """
        return self._detector.detect_raw(image)


class SlotPool:
    """Keeps track of free slots, helpers are only used if nothing else is free."""

    def __init__(self, slots: list[Slot]) -> None:
        self.size = len(slots)
        self._free = list(slots)
        self._condition = threading.Condition()

    def wait_for_free(self, timeout: float) -> bool:
        """Wait until there is a free slot."""
        with self._condition:
            return self._condition.wait_for(lambda: bool(self._free), timeout)

    def take(self) -> Slot:
        """Take a slot, and wait for one if necessary."""
        with self._condition:
            self._condition.wait_for(lambda: bool(self._free))
            slot = min(self._free, key=lambda slot: slot.is_helper)
            self._free.remove(slot)
            return slot

    def give_back(self, slot: Slot) -> None:
        """Make a slot available again."""
        with self._condition:
            self._free.append(slot)
            self._condition.notify()


def add_raw_image_input(model: Any, config: BaseDetectorConfig) -> Any:
    """Make the model accept images as they are, and convert them on the device."""
    processor = PrePostProcessor(model)
    processor.input().tensor().set_element_type(ov.Type.u8).set_layout(
        ov.Layout("NHWC")
    )
    processor.input().model().set_layout(
        ov.Layout(config.model.input_tensor.value.upper())
    )
    if config.model.input_dtype != InputDTypeEnum.int:
        steps = processor.input().preprocess().convert_element_type(ov.Type.f32)
        if config.model.input_dtype == InputDTypeEnum.float:
            steps.scale(255.0)
    return processor.build()


def _create_detector(config: BaseDetectorConfig, compiled_model: Any) -> Any:
    """Create the regular detector for the output, without loading the model again."""
    original = openvino_plugin.OpenVINOModelRunner
    openvino_plugin.OpenVINOModelRunner = lambda **_: SlotRunner(compiled_model)
    try:
        return openvino_plugin.OvDetector(config)
    finally:
        openvino_plugin.OpenVINOModelRunner = original


def load_slots(config: BaseDetectorConfig) -> SlotPool:
    """Load the model on the configured device, and on the CPU if it should help."""
    core = ov.Core()
    model = add_raw_image_input(core.read_model(config.model.path), config)

    options: dict[str, Any] = {
        "PERFORMANCE_HINT": "THROUGHPUT",
        # a batch would wait for other images, even if there are none
        "ALLOW_AUTO_BATCHING": False,
    }
    if config.slots > 0:
        options["PERFORMANCE_HINT_NUM_REQUESTS"] = config.slots
    if config.device == "GPU":
        options["GPU_QUEUE_THROTTLE"] = "LOW"

    compiled_model = core.compile_model(model, config.device, options)
    count = config.slots or compiled_model.get_property(
        "OPTIMAL_NUMBER_OF_INFER_REQUESTS"
    )
    detector = _create_detector(config, compiled_model)
    slots = [Slot(compiled_model, detector, False) for _ in range(count)]

    if config.cpu_threads > 0:
        cpu_model = core.compile_model(
            model,
            "CPU",
            {"NUM_STREAMS": 1, "INFERENCE_NUM_THREADS": config.cpu_threads},
        )
        slots.append(Slot(cpu_model, detector, True))

    logger.info(
        "Using %s detection slots on %s%s",
        count,
        config.device,
        f", and the CPU with {config.cpu_threads} threads"
        if config.cpu_threads
        else "",
    )
    return SlotPool(slots)
