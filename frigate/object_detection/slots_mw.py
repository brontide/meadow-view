"""Detector process that runs several detections at the same time."""

import datetime
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Queue
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import numpy as np

from frigate.comms.object_detector_signaler import ObjectDetectorPublisher
from frigate.config import FrigateConfig
from frigate.const import PROCESS_PRIORITY_HIGH
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputTensorEnum,
    ModelTypeEnum,
)
from frigate.util.image import SharedMemoryFrameManager, UntrackedSharedMemory
from frigate.util.process import FrigateProcess

logger = logging.getLogger(__name__)


def uses_slots(config: BaseDetectorConfig) -> bool:
    """Check if a detector should run more than one detection at a time."""
    if config.type != "openvino" or not (
        config.slots != 1  # type: ignore[attr-defined]
        or config.cpu_threads > 0  # type: ignore[attr-defined]
        or config.prioritize_regions  # type: ignore[attr-defined]
    ):
        return False

    if reason := get_unsupported_reason(config):
        logger.warning("Detection slots can not be used, %s", reason)
        return False

    return True


def get_unsupported_reason(config: BaseDetectorConfig) -> str | None:
    """Get why the model of a detector can not be used with slots."""
    model = config.model
    if model is None or model.model_type == ModelTypeEnum.dfine:
        return "models with more than one input are not supported"
    if model.input_tensor not in (InputTensorEnum.nchw, InputTensorEnum.nhwc):
        return f"the input tensor {model.input_tensor.value} is not supported"
    return None


def get_slot_runner(config: FrigateConfig) -> type["SlotDetectorRunner"]:
    """Get the detector process for a detector that uses slots."""
    from .region_list_mw import RegionListRunner, uses_region_list

    return RegionListRunner if uses_region_list(config) else SlotDetectorRunner


class SlotDetectorRunner(FrigateProcess):
    """Takes requests from the detection queue whenever a slot is free."""

    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(stop_event, PROCESS_PRIORITY_HIGH, name=name, daemon=True)
        self.detection_queue = detection_queue
        self.cameras = cameras
        self.avg_speed = avg_speed
        self.start_time = start_time
        self.config = config
        self.detector_config = detector_config

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        # only needed in this process
        from frigate.detectors.openvino_slots_mw import load_slots

        # connect before the model is loaded, or the first messages can be lost
        publishers = self._create_publishers()
        self.run_slots(load_slots(self.detector_config), *publishers)
        logger.info("Exited detection process...")

    def _create_publishers(self) -> list[Any]:
        return [ObjectDetectorPublisher()]

    def run_slots(self, pool: Any, publisher: Any) -> None:
        """Process requests until Frigate is stopped or a detection fails."""
        self._setup(pool, publisher)

        with ThreadPoolExecutor(pool.size, thread_name_prefix="slot") as executor:
            while not self.is_stopping:
                # a request stays in the queue until it can be run, so that another
                # detector can take it
                if not pool.wait_for_free(1):
                    continue
                try:
                    connection_id = self.detection_queue.get(timeout=1)
                except queue.Empty:
                    continue
                executor.submit(self._run_request, pool.take(), connection_id)

        self._finish()

    @property
    def is_stopping(self) -> bool:
        """Whether Frigate is stopped or a detection failed."""
        return self.stop_event.is_set() or self._error is not None

    def _setup(self, pool: Any, publisher: Any) -> None:
        self._pool = pool
        self._publisher = publisher
        self._outputs: dict[str, tuple[UntrackedSharedMemory, np.ndarray]] = {}
        self._running: dict[Any, float] = {}
        self._error: Exception | None = None
        # protects the publisher, the metrics, and the running detections
        self._lock = threading.Lock()

    def _finish(self) -> None:
        self._publisher.stop()
        # the watchdog restarts Frigate if the process stops
        if self._error is not None:
            raise self._error

    def _run_request(self, slot: Any, connection_id: str) -> None:
        try:
            self._detect(slot, connection_id)
        except Exception as err:
            logger.exception("Detection failed for %s", connection_id)
            self._error = err
        finally:
            self._pool.give_back(slot)

    def _detect(self, slot: Any, connection_id: str) -> None:
        model = self.detector_config.model
        # not shared, since a camera that timed out can already have sent a new request
        frame_manager = SharedMemoryFrameManager()
        image = frame_manager.get(
            connection_id,
            (1, model.height, model.width, 3),  # type: ignore[union-attr]
        )
        if image is None:
            logger.warning("Failed to get frame %s from SHM", connection_id)
            return

        self._set_running(slot, datetime.datetime.now().timestamp())
        start = time.monotonic()
        try:
            detections = slot.detect(image)
        finally:
            self._set_running(slot, None)
            frame_manager.close(connection_id)
        duration = time.monotonic() - start

        self._get_output(connection_id)[:] = detections
        with self._lock:
            self._publisher.publish(connection_id)
        self._add_duration(slot, duration)

    def _add_duration(self, slot: Any, duration: float) -> None:
        # the CPU is slower, but this should show how fast the device is
        if slot.is_helper:
            return
        with self._lock:
            self.avg_speed.value = (self.avg_speed.value * 9 + duration) / 10

    def _set_running(self, slot: Any, start: float | None) -> None:
        """Report the oldest detection, so that the watchdog notices if it is stuck."""
        with self._lock:
            if start is None:
                self._running.pop(slot, None)
            else:
                self._running[slot] = start
            self.start_time.value = min(self._running.values(), default=0.0)

    def _get_output(self, connection_id: str) -> np.ndarray:
        if connection_id not in self._outputs:
            shm = UntrackedSharedMemory(name=f"out-{connection_id}", create=False)
            self._outputs[connection_id] = (
                shm,
                np.ndarray((20, 6), dtype=np.float32, buffer=shm.buf),
            )
        return self._outputs[connection_id][1]
