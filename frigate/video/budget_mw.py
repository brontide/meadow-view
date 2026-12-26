"""Limit the detection regions of a frame to the time that a camera can spend on it."""

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from frigate.camera import CameraMetrics
from frigate.config.camera.detect import DetectConfig
from frigate.object_detection.region_list_mw import RegionListClient
from frigate.track import ObjectTracker
from frigate.util.builtin import EventsPerSecond
from frigate.util.object import intersects_any

logger = logging.getLogger(__name__)

Box = Sequence[int]

# unused time that can be saved up, in frames
MAX_SAVED_FRAMES = 1.0

# seconds of video that can wait after the camera stream stalled. The frames arrive all
# at once then, and skipping them would make a moving object jump too far to be tracked.
MAX_WAITING_SECONDS = 2

# frames that can wait in stock Frigate
STOCK_QUEUE_SIZE = 2

# weight of the latest region in the average region time
REGION_TIME_WEIGHT = 0.2

# how many frames each kind of region can wait before it is as urgent as a region
# with a moving object that was looked at in the previous frame. A new object is always
# first, because the tracker only confirms it if it is found again right away.
NEW_OBJECT_DELAY = -100
OBJECT_DELAY = 0
MOTION_DELAY = 2
# regions of all cameras compete in a region list, so objects stay ahead for longer
LIST_OBJECT_DELAY = -3
MISSING_DELAY = 3
RECHECK_DELAY = 10

LOG_INTERVAL = 60


def get_frame_queue_size(detect: DetectConfig, shm_frame_count: int) -> int:
    """Get how many frames of a camera can wait until they are processed.

    Args:
        detect: Detect config of the camera
        shm_frame_count: Frames in shared memory before the oldest is overwritten
    """
    if not detect.auto_frame_budget:
        return STOCK_QUEUE_SIZE

    # the frames are also needed after they were processed, so only use a part of them
    return max(
        STOCK_QUEUE_SIZE, min(detect.fps * MAX_WAITING_SECONDS, shm_frame_count // 4)
    )


class FrameBudget:
    """Track how much time is left to run detection on the current frame.

    Every frame adds the time between two frames, and the time that the camera
    process is busy is subtracted. Frames get less time while others are waiting, so
    that the camera catches up.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.region_time = 0.0
        self._available = 0.0
        self._interval = 0.0
        self._started: float | None = None

    def start_frame(self, fps: int, waiting: int = 0) -> None:
        self._interval = 1 / max(fps, 1)
        self._available = min(
            self._available + self._interval, self._interval * (1 + MAX_SAVED_FRAMES)
        )
        # a single waiting frame is normal, since frames do not arrive evenly
        if waiting > 1:
            self._available = min(self._available, self._interval / waiting)
        self._started = self.clock()

    def end_frame(self) -> None:
        if self._started is None:
            return

        # a stuck detector should not hold back the frames that follow for long
        self._available = max(
            self._available - (self.clock() - self._started), -self._interval
        )
        self._started = None

    def add_region_time(self, duration: float) -> None:
        # limit the effect of a region that timed out
        duration = min(duration, self._interval * (1 + MAX_SAVED_FRAMES))
        if self.region_time == 0:
            self.region_time = duration
        else:
            self.region_time += REGION_TIME_WEIGHT * (duration - self.region_time)

    def has_time_for(self, regions: int) -> bool:
        if self._started is None:
            return True

        elapsed = self.clock() - self._started
        return elapsed + self.region_time * regions <= self._available

    def get_start_by(self) -> float:
        """Get the time until the last region of this frame should be started."""
        now = self.clock()
        started = now if self._started is None else self._started
        return max(now, started + self._available - self.region_time)


class RegionScheduler:
    """Run the most important regions first and defer those that do not fit.

    What was in a deferred region becomes more urgent with every frame, so a tree that
    is always moving can not keep a person from being looked at.
    """

    def __init__(
        self,
        name: str,
        metrics: CameraMetrics,
        clock: Callable[[], float] = time.monotonic,
        region_list: RegionListClient | None = None,
    ) -> None:
        self.name = name
        self.region_list = region_list
        self.metrics = metrics
        self.clock = clock
        self.budget = FrameBudget(clock)

        # boxes that were in a deferred region, with the number of frames they waited
        self.waiting: list[tuple[Box, int]] = []
        # new objects that could not be confirmed yet, the tracker forgets about these
        self.unconfirmed: list[Box] = []
        # stationary objects that still need to be checked
        self.pending_rechecks: set[str] = set()
        # objects that were looked for but not found, they may have left the frame
        self.missing: set[str] = set()

        # no region was run in the last frame, only motion was detected
        self.is_motion_only = False
        self._is_behind = False
        self._minimum = 1

        self._planned: list[Box] = []
        self._completed: list[Box] = []
        self._object_tracker: ObjectTracker | None = None
        self._objects: dict[str, Box] = {}
        self._searched: set[str] = set()
        self._object_boxes: list[Box] = []
        self._missing_boxes: list[Box] = []
        self._new_boxes: list[Box] = []
        self._motion_boxes: list[Box] = []
        self._motion_scores: list[float] = []
        self._rechecks: dict[str, dict[str, Any]] = {}

        self._deferred_eps = EventsPerSecond()
        self._deferred_eps.start()
        self._deferred_fps = 0.0
        self._deferred_total = metrics.deferred_regions.value
        self._log_start: float | None = None
        self._log_count = 0
        self._log_longest_wait = 0

    def start_frame(self, fps: int, waiting: int = 0) -> None:
        self.budget.start_frame(fps, waiting)
        self._is_behind = waiting > 1

    def end_frame(self) -> None:
        self.budget.end_frame()

    def reset(self) -> None:
        """Forget deferred regions, for example when the camera is disabled."""
        self.waiting = []
        self.unconfirmed = []
        self.is_motion_only = False
        self.pending_rechecks = set()
        self.missing = set()
        self._searched = set()
        self._set_deferred_fps(0)

    def retry_rechecks(self, stationary_object_ids: list[str]) -> list[str]:
        """Remove objects that still need to be checked from the stationary objects."""
        return [id for id in stationary_object_ids if id not in self.pending_rechecks]

    def prioritize(
        self,
        regions: Sequence[Box],
        object_tracker: ObjectTracker,
        stationary_object_ids: list[str],
        stationary_threshold: int,
        motion_boxes: Sequence[Box],
        motion_score: Callable[[Box], float] | None = None,
    ) -> None:
        """Set the regions of this frame and sort them by importance.

        Args:
            regions: Regions that should be run in this frame
            object_tracker: Tracker with the current objects
            stationary_object_ids: Objects that are not checked in this frame
            stationary_threshold: Frames without motion until an object is stationary
            motion_boxes: Motion detected in this frame
            motion_score: Rates how likely motion is an object, the default is its size
        """
        self._object_tracker = object_tracker
        self._completed = []
        self._motion_boxes = list(motion_boxes)
        self._new_boxes = [*object_tracker.untracked_object_boxes, *self.unconfirmed]
        self._objects = {}
        self._rechecks = {}

        # being deferred also counts as disappeared, so only consider an object missing
        # if a region with it was run
        disappeared = {
            id
            for id in object_tracker.tracked_objects
            if object_tracker.disappeared[id] > 0
        }
        self.missing = disappeared & (self.missing | self._searched)

        for id, obj in object_tracker.tracked_objects.items():
            if id in stationary_object_ids:
                continue

            if obj["motionless_count"] < stationary_threshold:
                self._objects[id] = obj["estimate"]
            elif id in disappeared or intersects_any(obj["box"], motion_boxes):
                self._objects[id] = obj["box"]
            else:
                self._rechecks[id] = obj

        self._object_boxes = [
            box for id, box in self._objects.items() if id not in self.missing
        ]
        self._missing_boxes = [
            box for id, box in self._objects.items() if id in self.missing
        ]

        # the order does not matter much if everything can be run
        if motion_score is None or self.budget.has_time_for(len(regions)):
            motion_score = _area
        self._motion_scores = [motion_score(box) for box in self._motion_boxes]

        # the tracker can predict where objects are for a frame, but a new object is only
        # confirmed if it is found again right away
        can_skip = self._is_behind or (
            # leave the time to cameras that have something to track
            self.region_list is not None and not self._object_boxes
        )
        self._minimum = int(
            not can_skip or self.is_motion_only or bool(self._new_boxes)
        )
        self._planned = sorted(regions, key=self._urgency)

    def run(self, frame_name: str) -> Iterator[tuple[Box, list | None]]:
        """Yield regions while there is time, usually at least one.

        Args:
            frame_name: Name of the frame in shared memory

        Returns:
            Regions, and their detections if the detector already ran them
        """
        if self.region_list is not None:
            yield from self._run_region_list(self.region_list, frame_name)
            return

        for region in self._planned:
            if len(self._completed) >= self._minimum and not self.budget.has_time_for(
                1
            ):
                break

            self._completed.append(region)
            start = self.clock()
            yield region, None
            self.budget.add_region_time(self.clock() - start)

    def _run_region_list(
        self, region_list: RegionListClient, frame_name: str
    ) -> Iterator[tuple[Box, list]]:
        """Let the detector choose between these regions and those of other cameras."""
        if not self._planned:
            return

        detections, region_time = region_list.detect(
            frame_name,
            self._planned,
            [self._urgency(region)[0] for region in self._planned],
            self.budget.get_start_by(),
            self._minimum,
        )
        if region_time is not None:
            self.budget.add_region_time(region_time)

        for index, region_detections in detections.items():
            self._completed.append(self._planned[index])
            yield self._planned[index], region_detections

    def finish(self) -> tuple[list[Box], list[tuple[Any, ...]]]:
        """Defer the regions that were not run.

        Returns:
            Regions that were run, and detections for the stationary objects that could
            not be checked. Without those they would be considered missing.
        """
        deferred = [
            region
            for region in self._planned
            if not any(region is completed for completed in self._completed)
        ]
        self.is_motion_only = bool(self._planned) and not self._completed
        missed = [
            (box, wait)
            for region in deferred
            for wait in [self._wait(region) + 1]
            for box in self._boxes()
            if _is_in(box, region) and not _is_in_any(box, self._completed)
        ]
        self.unconfirmed = [
            box
            for box in self._new_boxes
            if _is_in_any(box, deferred) and not _is_in_any(box, self._completed)
        ]
        # checked in the next frames instead of waiting for another interval
        unchecked = {
            id: obj
            for id, obj in self._rechecks.items()
            if _is_in_any(obj["box"], deferred)
        }
        self.pending_rechecks = set(unchecked)
        self._searched = {
            id for id, box in self._objects.items() if _is_in_any(box, self._completed)
        }
        self.waiting = missed
        self._hold_deferred_objects()
        self._report(len(deferred))

        return self._completed, [
            (
                obj["label"],
                obj["score"],
                obj["box"],
                obj["area"],
                obj["ratio"],
                obj["region"],
            )
            for obj in unchecked.values()
        ]

    def _hold_deferred_objects(self) -> None:
        """Keep the tracker from treating a deferred object as not detected.

        A recently found object only survives a few frames without a detection, and it
        would not be found again if it does not move.
        """
        if self._object_tracker is None:
            return

        held = {
            id
            for id in self._objects
            if id not in self._searched and id not in self.missing
        }
        unconfirmed = {tuple(box) for box in self.unconfirmed}
        if not held and not unconfirmed:
            return

        trackers = [
            tracker
            for modes in self._object_tracker.trackers.values()
            for tracker in modes.values()
        ] + list(self._object_tracker.default_tracker.values())
        for obj in (o for tracker in trackers for o in tracker.tracked_objects):
            if obj.is_initializing:
                deferred = tuple(obj.last_detection.data["box"]) in unconfirmed
            else:
                id = self._object_tracker.track_id_map.get(str(obj.global_id))
                deferred = id in held

            # norfair subtracts one in every frame
            if deferred:
                obj.hit_counter += 1

    def _boxes(self) -> list[Box]:
        return [
            *self._new_boxes,
            *self._object_boxes,
            *self._motion_boxes,
            *self._missing_boxes,
            *(obj["box"] for obj in self._rechecks.values()),
        ]

    def _wait(self, region: Box) -> int:
        return max(
            (wait for box, wait in self.waiting if _is_in(box, region)), default=0
        )

    def _urgency(self, region: Box) -> tuple[int, float]:
        """Get the sort key of a region, the lowest is the most urgent."""
        object_delay = OBJECT_DELAY if self.region_list is None else LIST_OBJECT_DELAY
        for boxes, scores, delay in (
            (self._new_boxes, None, NEW_OBJECT_DELAY),
            (self._object_boxes, None, object_delay),
            (self._motion_boxes, self._motion_scores, MOTION_DELAY),
            (self._missing_boxes, None, MISSING_DELAY),
        ):
            scores = scores or [_area(box) for box in boxes]
            in_region = [s for box, s in zip(boxes, scores) if _is_in(box, region)]
            if in_region:
                return (delay - self._wait(region), -max(in_region))

        return (RECHECK_DELAY - self._wait(region), 0)

    def _report(self, deferred: int) -> None:
        for _ in range(deferred):
            self._deferred_eps.update()

        self._set_deferred_fps(self._deferred_eps.eps())

        now = self.clock()
        if deferred:
            self._deferred_total += deferred
            self.metrics.deferred_regions.value = self._deferred_total
            self._log_count += deferred
            self._log_longest_wait = max(
                self._log_longest_wait, *(wait for _, wait in self.waiting), 0
            )
            if self._log_start is None:
                self._log_start = now

        # one summary per minute, so that a storm can be reviewed later
        if self._log_start is not None and now - self._log_start >= LOG_INTERVAL:
            logger.warning(
                "%s: deferred %d detection regions in the last %d seconds, "
                "longest wait %d frames, %d ms per region",
                self.name,
                self._log_count,
                now - self._log_start,
                self._log_longest_wait,
                self.budget.region_time * 1000,
            )
            self._log_start = None
            self._log_count = 0
            self._log_longest_wait = 0

    def _set_deferred_fps(self, deferred_fps: float) -> None:
        # each write is a round trip to the metrics process
        if deferred_fps != self._deferred_fps:
            self._deferred_fps = deferred_fps
            self.metrics.deferred_fps.value = deferred_fps


def _area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _is_in(box: Box, region: Box) -> bool:
    """Check if the center of a box is inside of a region."""
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return region[0] <= x <= region[2] and region[1] <= y <= region[3]


def _is_in_any(box: Box, regions: Sequence[Box]) -> bool:
    return any(_is_in(box, region) for region in regions)
