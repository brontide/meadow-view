"""Choose the most important regions of all cameras when a detection slot is free.

Each camera sends all regions of a frame at once, with the coordinates and the name of
the frame instead of an image. The detector decides which one is next whenever a slot
is free, and answers when all regions of the frame are completed or deferred.
"""

import logging
import pickle
import queue
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import zmq

from frigate.comms.object_detector_signaler import SOCKET_PUB, SOCKET_SUB
from frigate.config import FrigateConfig
from frigate.util.image import SharedMemoryFrameManager

from .slots_mw import SlotDetectorRunner, uses_slots

logger = logging.getLogger(__name__)

TOPIC = "region_list/"

# a camera continues without the results if the detector does not answer
ANSWER_TIMEOUT = 5.0

# a camera that is late only waits for its last region, so it goes before all others
# except new objects
OVERDUE_URGENCY = -50

Region = Sequence[int]


def uses_region_list(config: FrigateConfig) -> bool:
    """Check if the detector should choose from the regions of all cameras."""
    detectors = list(config.detectors.values())
    if not any(getattr(det, "prioritize_regions", False) for det in detectors):
        return False

    if len(detectors) > 1:
        logger.warning("prioritize_regions can only be used with a single detector")
        return False

    return uses_slots(detectors[0])


@dataclass
class RegionRequest:
    """The regions of a frame, or a single image of a camera without a list."""

    camera: str
    id: int = 0
    frame_name: str | None = None
    frame_shape: tuple[int, int] = (0, 0)
    # the most urgent first
    regions: list[Region] = field(default_factory=lambda: [(0, 0, 0, 0)])
    # comparable between cameras, lower is more urgent
    urgencies: list[int] = field(default_factory=lambda: [OVERDUE_URGENCY])
    # monotonic time, regions that were not started until then are deferred
    start_by: float = 0.0
    # regions that are run even if it gets late
    minimum: int = 1


@dataclass
class RegionAnswer:
    """The results of a request, regions without a result were deferred."""

    id: int
    results: dict[int, np.ndarray] = field(default_factory=dict)
    durations: list[float] = field(default_factory=list)


class ActiveRequest:
    """Progress of a request."""

    def __init__(self, request: RegionRequest) -> None:
        self.request = request
        self.answer = RegionAnswer(request.id)
        self.waiting = list(range(len(request.regions)))
        self.started = 0
        self.running = 0
        # free slots are always used, even if there is no time left
        self.was_offered = False

    @property
    def is_done(self) -> bool:
        """Whether everything is completed or deferred."""
        return not self.waiting and not self.running


class RegionList:
    """Regions of all cameras that wait for a slot."""

    def __init__(self) -> None:
        self._active: list[ActiveRequest] = []

    def add(self, request: RegionRequest) -> None:
        """Add the regions of a frame."""
        # the camera gave up on its previous request if there still is one
        for active in self._active:
            if active.request.camera == request.camera:
                active.waiting = []
        self._active.append(ActiveRequest(request))

    def get_next(self, now: float) -> tuple[ActiveRequest, int] | None:
        """Take the most urgent region, it has to be finished with complete()."""

        def order(active: ActiveRequest) -> tuple[int, int, float]:
            urgency = active.request.urgencies[active.waiting[0]]
            if now > active.request.start_by:
                urgency = min(urgency, OVERDUE_URGENCY)
            # cameras take turns if their regions are equally urgent
            return (urgency, active.started, active.request.start_by)

        candidates = [active for active in self._active if active.waiting]
        if not candidates:
            return None

        active = min(candidates, key=order)
        active.started += 1
        active.running += 1
        return active, active.waiting.pop(0)

    def complete(
        self, active: ActiveRequest, index: int, result: np.ndarray | None, time: float
    ) -> None:
        """Set the result of a region, or None if it could not be run."""
        active.running -= 1
        if result is not None:
            active.answer.results[index] = result
            active.answer.durations.append(time)

    def set_offered(self) -> None:
        """Mark that all slots are in use, so that late regions can be deferred."""
        for active in self._active:
            active.was_offered = True

    def take_done(self, now: float) -> list[ActiveRequest]:
        """Defer regions that are too late, and remove requests that are done."""
        for active in self._active:
            if active.was_offered and now > active.request.start_by:
                keep = max(0, active.request.minimum - active.started)
                active.waiting = active.waiting[:keep]

        done = [active for active in self._active if active.is_done]
        self._active = [active for active in self._active if not active.is_done]
        return done

    def get_next_deadline(self, now: float) -> float | None:
        """Get when the next region has to be deferred."""
        return min(
            (
                active.request.start_by
                for active in self._active
                if active.waiting and active.request.start_by >= now
            ),
            default=None,
        )


class RegionAnswerPublisher:
    """Sends answers to the cameras."""

    def __init__(self) -> None:
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.connect(SOCKET_PUB)

    def publish(self, camera: str, answer: RegionAnswer) -> None:
        """Send an answer to a camera."""
        self._socket.send_multipart(
            [f"{TOPIC}{camera}/".encode(), pickle.dumps(answer)]
        )

    def stop(self) -> None:
        """Close the connection."""
        self._context.destroy()


class RegionListClient:
    """Requests the regions of a camera."""

    def __init__(self, object_detector: Any, frame_shape: tuple[int, int]) -> None:
        self._object_detector = object_detector
        self._frame_shape = (frame_shape[0] * 3 // 2, frame_shape[1])
        self._last_id = 0
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, f"{TOPIC}{object_detector.name}/")
        self._socket.connect(SOCKET_SUB)

    def detect(
        self,
        frame_name: str,
        regions: list[Region],
        urgencies: list[int],
        start_by: float,
        minimum: int,
        threshold: float = 0.4,
    ) -> tuple[dict[int, list], float | None]:
        """Run the regions of a frame.

        Args:
            frame_name: Name of the frame in shared memory
            regions: Regions, the most urgent first
            urgencies: Urgency of each region, comparable between cameras
            start_by: Monotonic time when the remaining regions are deferred
            minimum: Regions that are run even after that
            threshold: Lowest score of a detection

        Returns:
            Detections for the index of each region that was run, and the average
            time for a region
        """
        self._last_id += 1
        self._object_detector.detection_queue.put(
            RegionRequest(
                self._object_detector.name,
                self._last_id,
                frame_name,
                self._frame_shape,
                [tuple(int(value) for value in region) for region in regions],
                urgencies,
                start_by,
                minimum,
            )
        )
        answer = self._get_answer()
        if answer is None:
            return {}, None

        labels = self._object_detector.labels
        detections = {}
        for index, result in sorted(answer.results.items()):
            self._object_detector.fps.update()
            detections[index] = [
                (labels[int(d[0])], float(d[1]), (d[2], d[3], d[4], d[5]))
                for d in result
                if d[1] >= threshold
            ]
        durations = answer.durations
        return detections, sum(durations) / len(durations) if durations else None

    def _get_answer(self) -> RegionAnswer | None:
        end = time.monotonic() + ANSWER_TIMEOUT
        while (remaining := end - time.monotonic()) > 0:
            if self._object_detector.stop_event.is_set():
                return None
            if not self._socket.poll(int(min(remaining, 1) * 1000)):
                continue

            answer: RegionAnswer = pickle.loads(self._socket.recv_multipart()[1])
            # can be the answer to a request that took too long
            if answer.id == self._last_id:
                return answer

        logger.warning(
            "%s: the detector did not answer in time", self._object_detector.name
        )
        return None


def create_region_list_client(
    metrics: Any, object_detector: Any, frame_shape: tuple[int, int]
) -> RegionListClient | None:
    """Create a client if the detector chooses from the regions of all cameras."""
    if not getattr(metrics, "uses_region_list", False):
        return None

    return RegionListClient(object_detector, frame_shape)


class RegionListRunner(SlotDetectorRunner):
    """Runs the most urgent region of all cameras whenever a slot is free."""

    def _create_publishers(self) -> list[Any]:
        return [*super()._create_publishers(), RegionAnswerPublisher()]

    def run_slots(self, pool: Any, publisher: Any, answers: Any = None) -> None:
        """Process requests until Frigate is stopped or a detection fails."""
        self._setup(pool, publisher)
        self._answers = answers
        # regions are cropped by the threads of the slots
        cv2.setNumThreads(1)
        self._list = RegionList()
        # protects the list, and is notified if there may be something to do
        self._changed = threading.Condition()
        receiver = threading.Thread(target=self._receive_requests, name="receiver")
        receiver.start()

        with ThreadPoolExecutor(pool.size, thread_name_prefix="slot") as executor:
            while not self.is_stopping:
                with self._changed:
                    self._start_regions(executor)
                    self._send_answers()
                    deadline = self._list.get_next_deadline(time.monotonic())
                    timeout = 1.0
                    if deadline is not None:
                        timeout = min(max(deadline - time.monotonic(), 0) + 0.001, 1.0)
                    self._changed.wait(timeout)

        receiver.join()
        self._answers.stop()
        self._finish()

    def _receive_requests(self) -> None:
        while not self.is_stopping:
            try:
                request = self.detection_queue.get(timeout=1)
            except queue.Empty:
                continue

            # cameras without a frame budget only send their name
            if isinstance(request, str):
                request = RegionRequest(request, start_by=time.monotonic())
            with self._changed:
                self._list.add(request)
                self._changed.notify()

    def _start_regions(self, executor: ThreadPoolExecutor) -> None:
        while self._pool.wait_for_free(0):
            item = self._list.get_next(time.monotonic())
            if item is None:
                break
            executor.submit(self._run_region, self._pool.take(), *item)
        else:
            self._list.set_offered()

    def _send_answers(self) -> None:
        for active in self._list.take_done(time.monotonic()):
            if active.request.frame_name is not None:
                self._answers.publish(active.request.camera, active.answer)

    def _run_region(self, slot: Any, active: ActiveRequest, index: int) -> None:
        result = None
        start = time.monotonic()
        try:
            if active.request.frame_name is None:
                self._detect(slot, active.request.camera)
            else:
                result = self._detect_region(slot, active.request, index)
        except Exception as err:
            logger.exception("Detection failed for %s", active.request.camera)
            self._error = err
        finally:
            self._pool.give_back(slot)
            with self._changed:
                self._list.complete(active, index, result, time.monotonic() - start)
                self._changed.notify()

    def _detect_region(
        self, slot: Any, request: RegionRequest, index: int
    ) -> np.ndarray | None:
        # only needed in this process
        from frigate.util.object import create_tensor_input

        # single images without a frame are not run here, and the model is always
        # set after the config is loaded
        assert request.frame_name is not None
        assert self.detector_config.model is not None

        frame_manager = SharedMemoryFrameManager()
        frame = frame_manager.get(request.frame_name, request.frame_shape)
        if frame is None:
            logger.warning("Failed to get frame %s from SHM", request.frame_name)
            return None

        try:
            image = create_tensor_input(
                frame, self.detector_config.model, request.regions[index]
            )
        finally:
            del frame
            frame_manager.close(request.frame_name)

        self._set_running(slot, datetime.now().timestamp())
        start = time.monotonic()
        try:
            result = np.array(slot.detect(image), dtype=np.float32)
        finally:
            self._set_running(slot, None)
        self._add_duration(slot, time.monotonic() - start)
        return result
