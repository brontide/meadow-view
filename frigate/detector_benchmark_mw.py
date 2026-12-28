"""Measure how many identical object detectors are worth running.

Run it inside the container while Frigate is running:

    python3 -m frigate.detector_benchmark_mw
"""

import argparse
import logging
import multiprocessing as mp
import os
import queue
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from itertools import pairwise
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import cv2
import numpy as np
import psutil

from frigate.config import FrigateConfig
from frigate.config.config import stream_info_retriever
from frigate.detectors.detector_config import BaseDetectorConfig, ModelConfig
from frigate.detectors.plugins.openvino import OvDetectorConfig

# devices of other detectors can only be used by a single process
SUPPORTED_TYPES = ("openvino", "onnx")

MAX_DETECTORS = 6

# another detector has to add at least this much throughput to be worth it
MIN_GAIN = 0.1

# results of the same number of detectors that differ more than this are unreliable
MAX_VARIATION = 0.2

# rough upper limit, only used to not run out of memory
MEMORY_PER_DETECTOR = 1024**3

LOAD_TIMEOUT = 240
WARM_UP_SECONDS = 2.0

# time after the number of detectors was changed that is not measured
SETTLE_SECONDS = 0.3

API_URL = "http://127.0.0.1:5000/api"


@dataclass
class Result:
    """Measurements of a number of detectors."""

    count: int
    rounds: list[float] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)

    @property
    def throughput(self) -> float:
        """Detections per second of all detectors together."""
        return sum(self.rounds) / len(self.rounds) if self.rounds else 0.0

    @property
    def is_stable(self) -> bool:
        """Whether the rounds had similar results."""
        return max(self.rounds) - min(self.rounds) <= MAX_VARIATION * self.throughput

    def percentile(self, percent: int) -> float:
        """Get a percentile of the time for a detection in milliseconds."""
        return float(np.percentile(self.durations, percent)) * 1000


def get_recommended_count(results: list[Result]) -> int:
    """Get the smallest count where one more detector adds less than MIN_GAIN."""
    for result, following in pairwise(results):
        if following.throughput < result.throughput * (1 + MIN_GAIN):
            return result.count

    return results[-1].count


def get_identical_detectors(
    detectors: dict[str, BaseDetectorConfig], name: str | None = None
) -> list[str]:
    """Get the names of all detectors that are configured like the given or first one."""

    def settings(detector: BaseDetectorConfig) -> dict[str, Any]:
        return detector.model_dump(mode="json", warnings=False)

    selected = settings(detectors[name or next(iter(detectors))])
    return [key for key, value in detectors.items() if settings(value) == selected]


def get_max_count(cameras: int, available_memory: int, requested: int | None) -> int:
    """Get how many detectors to measure.

    Args:
        cameras: Enabled cameras, each one only waits for one detection at a time
        available_memory: Free memory in bytes
        requested: Limit set by the user
    """
    return max(
        1,
        min(
            requested or MAX_DETECTORS, cameras, available_memory // MEMORY_PER_DETECTOR
        ),
    )


def get_frames(cameras: list[str], width: int, height: int) -> list[np.ndarray]:
    """Get square parts of the current camera images as model input."""
    frames = []
    for camera in cameras:
        try:
            with urllib.request.urlopen(
                f"{API_URL}/{camera}/latest.jpg", timeout=5
            ) as response:
                data = response.read()
        except (urllib.error.URLError, TimeoutError):
            continue

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        # the type stubs of OpenCV miss that broken images return None
        if image is None:
            continue  # type: ignore[unreachable]

        size = min(image.shape[:2])
        for x in {0, (image.shape[1] - size) // 2, image.shape[1] - size}:
            crop = cv2.resize(image[:size, x : x + size], (width, height))
            frames.append(crop[np.newaxis])

    if not frames:
        print("No camera images available, using random images")
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 255, (1, height, width, 3), np.uint8)]

    return frames


def run_detector(
    index: int,
    config: BaseDetectorConfig,
    frames: list[np.ndarray],
    phase: Any,
    stop_event: MpEvent,
    results: Any,
) -> None:
    """Run detections while the current phase uses this detector."""
    # drivers print the same warnings for each process, errors are sent to the parent
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    logging.disable(logging.ERROR)
    cv2.setNumThreads(1)

    # not needed by the parent process, and slow to import
    from frigate.object_detection.base import LocalObjectDetector

    try:
        detector = LocalObjectDetector(detector_config=config)
        detector.detect_raw(frames[0])
    except Exception as err:
        results.put(("error", index, f"{type(err).__name__}: {err}"))
        return

    results.put(("ready", index, None))
    position = index

    while not stop_event.is_set():
        current_phase, count = divmod(phase.value, 100)
        if index >= count:
            time.sleep(0.005)
            continue

        start = time.monotonic()
        detector.detect_raw(frames[position % len(frames)])
        results.put(("time", current_phase, (start, time.monotonic())))
        position += 1

    results.put(("memory", index, psutil.Process().memory_full_info().pss))


def get_message(results: Any, processes: list[Any], timeout: float) -> Any:
    """Get the next message of a detector, and stop if one of them failed."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            message = results.get(timeout=0.5)
        except queue.Empty:
            if any(process.exitcode for process in processes):
                raise RuntimeError("A detector stopped unexpectedly") from None
            continue

        if message[0] == "error":
            raise RuntimeError(f"A detector could not be started: {message[2]}")
        return message

    raise RuntimeError("The detectors did not respond in time")


def measure(
    config: BaseDetectorConfig, frames: list[np.ndarray], max_count: int, seconds: float
) -> tuple[list[Result], float]:
    """Measure all numbers of detectors up to a limit.

    Returns:
        The results in ascending order, and the average memory of a detector in bytes
    """
    context = mp.get_context("spawn")
    # the phase and the number of active detectors, in one value so they always match
    phase: Any = context.Value("i", 0)
    stop_event = context.Event()
    messages = context.Queue()
    processes = [
        context.Process(
            target=run_detector,
            args=(index, config, frames, phase, stop_event, messages),
            daemon=True,
        )
        for index in range(max_count)
    ]

    try:
        for process in processes:
            process.start()
        for _ in processes:
            get_message(messages, processes, LOAD_TIMEOUT)

        # measure up and down, so that a change of the other load affects all of them
        counts = list(range(1, max_count + 1))
        order = counts + counts[::-1]
        windows = []
        duration = WARM_UP_SECONDS + len(order) * (SETTLE_SECONDS + seconds)
        print(f"Measuring for {duration:.0f} seconds", flush=True)
        phase.value = min(2, max_count)
        time.sleep(WARM_UP_SECONDS)

        for number, count in enumerate(order, start=1):
            phase.value = number * 100 + count
            start = time.monotonic()
            time.sleep(SETTLE_SECONDS + seconds)
            windows.append((start + SETTLE_SECONDS, time.monotonic()))

        phase.value = 0
        stop_event.set()

        times: dict[int, list[tuple[float, float]]] = {}
        memory: list[int] = []
        while len(memory) < max_count:
            kind, key, value = get_message(messages, processes, 30)
            if kind == "memory":
                memory.append(value)
            elif kind == "time":
                times.setdefault(key, []).append(value)
    finally:
        stop_event.set()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()

    results = {count: Result(count) for count in counts}
    for number, (count, (start, end)) in enumerate(zip(order, windows), start=1):
        completed = [t for t in times.get(number, []) if start <= t[1] <= end]
        if not completed:
            raise RuntimeError("A measurement had no detections, try more --seconds")
        results[count].rounds.append(len(completed) / (end - start))
        results[count].durations.extend(t[1] - t[0] for t in completed)

    return list(results.values()), sum(memory) / len(memory)


def format_report(
    results: list[Result], total_fps: int, cameras: int, current: int, memory: float
) -> str:
    """Format the measurements and the recommendation.

    Args:
        results: Measurements in ascending order
        total_fps: Sum of the detect FPS of all cameras
        cameras: Number of enabled cameras
        current: Number of detectors that are configured
        memory: Memory of one detector in bytes
    """
    lines = [
        "",
        "Detectors  Detections/s   Gain  Time p50  Time p95  Regions per frame",
    ]
    previous: Result | None = None
    for result in results:
        gain = (
            f"{result.throughput / previous.throughput - 1:+.0%}" if previous else "-"
        )
        marker = "  (now)" if result.count == current else ""
        lines.append(
            f"{result.count:>9}  {result.throughput:>12.1f}  {gain:>5}"
            f"  {result.percentile(50):>5.0f} ms  {result.percentile(95):>5.0f} ms"
            f"  {result.throughput / total_fps:>17.1f}{marker}"
        )
        previous = result

    recommended = get_recommended_count(results)
    lines += [
        "",
        "Regions per frame: what each camera can use if all are busy at the same time",
        f"Memory: about {memory / 1024**2:.0f} MB for each detector, without GPU memory",
        "",
        f"Recommended: {recommended} (configured: {current})",
    ]
    if recommended < results[-1].count:
        lines.append(f"One more would add less than {MIN_GAIN:.0%} throughput")
    elif recommended == cameras:
        lines.append("More detectors than cameras can not be used")
    else:
        lines.append("More might be faster, but were not measured")

    if not all(result.is_stable for result in results):
        lines.append(
            "The results varied a lot, run it again while there is less activity"
        )

    return "\n".join(lines)


def get_model(detector: BaseDetectorConfig) -> ModelConfig:
    """Get the model of a detector, which is always set after the config is loaded."""
    assert detector.model is not None
    return detector.model


def format_detector(detector: BaseDetectorConfig) -> str:
    """Format what is measured."""
    model = get_model(detector)
    return (
        f"Detector: {detector.type} {getattr(detector, 'device', None) or ''}\n"
        f"Model: {model.path} ({model.width}x{model.height})"
    )


def get_model_config(detector: BaseDetectorConfig, path: str) -> ModelConfig:
    """Get the config for another model that has the same type and input format."""
    import openvino as ov

    if detector.type != "openvino":
        raise ValueError("only possible with OpenVINO detectors")

    model = get_model(detector)
    shape = ov.Core().read_model(path).inputs[0].get_partial_shape()
    layout = model.input_tensor.value
    height, width = (shape[layout.index(axis)] for axis in "hw")
    if height.is_dynamic or width.is_dynamic:
        raise ValueError("the model has no fixed input size")

    return model.model_copy(
        update={
            "path": path,
            "width": width.get_length(),
            "height": height.get_length(),
        }
    )


def run_modes(
    detector: BaseDetectorConfig, cameras: list[str], total_fps: int, seconds: float
) -> int:
    """Compare the modes of a detector and print the results."""
    from frigate.detector_modes_mw import format_modes, measure_modes
    from frigate.object_detection.slots_mw import get_unsupported_reason

    if not isinstance(detector, OvDetectorConfig):
        print("Only OpenVINO detectors have slots")
        return 1
    if reason := get_unsupported_reason(detector):
        print(f"Detection slots can not be used, {reason}")
        return 1

    model = get_model(detector)
    frames = get_frames(cameras, model.width, model.height)
    print(
        f"{format_detector(detector)}\n"
        "Loading the model. Detection is slower until the test is done.",
        flush=True,
    )
    try:
        results = measure_modes(detector, frames, len(cameras), seconds)
    except RuntimeError as err:
        print(err)
        return 1
    except KeyboardInterrupt:
        print("Canceled")
        return 1

    print(format_modes(results, total_fps))
    return 0


def main() -> int:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(
        prog="python3 -m frigate.detector_benchmark_mw", description=__doc__
    )
    parser.add_argument("--detector", help="name of the detector to measure")
    parser.add_argument("--max", type=int, help="highest number of detectors")
    parser.add_argument(
        "--seconds", type=float, default=3, help="duration of each measurement"
    )
    parser.add_argument(
        "--modes",
        action="store_true",
        help="compare detection slots instead of the number of detectors",
    )
    parser.add_argument(
        "--model", help="path of another OpenVINO model of the same type to measure"
    )
    args = parser.parse_args()

    if args.seconds <= 0 or (args.max is not None and args.max < 1):
        parser.error("--seconds and --max must be positive")

    logging.disable(logging.WARNING)
    # the resolution of the streams is not needed, and getting it can take a while
    stream_info_retriever.get_stream_info = lambda *_: {}  # type: ignore[method-assign, assignment]
    config = FrigateConfig.load()

    if args.detector and args.detector not in config.detectors:
        parser.error(f"--detector must be one of: {', '.join(config.detectors)}")

    names = get_identical_detectors(config.detectors, args.detector)
    detector = config.detectors[names[0]]
    if detector.type not in SUPPORTED_TYPES:
        print(
            f"{names[0]} uses {detector.type}, but only these can be measured: "
            f"{', '.join(SUPPORTED_TYPES)}"
        )
        return 1

    if args.model:
        try:
            detector.model = get_model_config(detector, args.model)
        except (RuntimeError, ValueError) as err:
            print(f"{args.model} can not be used: {err}")
            return 1

    cameras = {
        name: camera
        for name, camera in config.cameras.items()
        if camera.enabled_in_config and camera.detect.enabled
    }
    if not cameras:
        print("No camera uses object detection")
        return 1

    total_fps = sum(camera.detect.fps for camera in cameras.values())
    if args.modes:
        return run_modes(detector, list(cameras), total_fps, args.seconds)

    max_count = get_max_count(len(cameras), psutil.virtual_memory().available, args.max)
    frames = get_frames(list(cameras), detector.model.width, detector.model.height)
    print(
        f"{format_detector(detector)}\n"
        f"Loading {max_count} detectors, this can take a minute. "
        "Detection is slower until the test is done.",
        flush=True,
    )

    try:
        results, memory = measure(detector, frames, max_count, args.seconds)
    except RuntimeError as err:
        print(err)
        return 1
    except KeyboardInterrupt:
        print("Canceled")
        return 1

    print(
        format_report(
            results,
            total_fps,
            len(cameras),
            len(names),
            memory,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
