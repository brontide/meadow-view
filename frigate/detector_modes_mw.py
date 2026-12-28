"""Compare detection slots with one detection at a time, used by the benchmark."""

import contextlib
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from frigate.detectors.plugins.openvino import OvDetectorConfig

WARM_UP_SECONDS = 1.0

# used for the comparison if the detector is not configured to use the CPU
DEFAULT_CPU_THREADS = 4

Detect = Callable[[np.ndarray], np.ndarray]


@dataclass
class Mode:
    """A way to run the model, with its measurements."""

    name: str
    detect: Detect
    # detections that can run at the same time
    size: int
    rounds: list[float] = field(default_factory=list)
    # seconds for a detection while nothing else is waiting
    alone: list[float] = field(default_factory=list)

    @property
    def throughput(self) -> float:
        """Detections per second."""
        return sum(self.rounds) / len(self.rounds) if self.rounds else 0.0


@contextlib.contextmanager
def hide_driver_messages() -> Iterator[None]:
    """Hide the warnings that GPU drivers print when a model is loaded."""
    stderr = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(stderr, 2)
        os.close(devnull)
        os.close(stderr)


def load_modes(config: OvDetectorConfig) -> list[Mode]:
    """Load the model for each mode."""
    # slow to import
    from frigate.detectors.openvino_slots_mw import SlotPool, load_slots
    from frigate.object_detection.base import LocalObjectDetector

    def detect_with(pool: SlotPool) -> Detect:
        def detect(image: np.ndarray) -> np.ndarray:
            slot = pool.take()
            try:
                return slot.detect(image)
            finally:
                pool.give_back(slot)

        return detect

    # without the option to run one after another, unless that is configured
    slots = config.slots if config.slots != 1 else 0
    threads = config.cpu_threads or DEFAULT_CPU_THREADS
    modes = [
        Mode("One at a time", LocalObjectDetector(detector_config=config).detect_raw, 1)
    ]

    for cpu_threads in (0, threads) if config.device != "CPU" else (0,):
        pool = load_slots(
            config.model_copy(update={"slots": slots, "cpu_threads": cpu_threads})
        )
        name = f"{pool.size - bool(cpu_threads)} slots"
        if cpu_threads:
            name += f" + {cpu_threads} CPU threads"
        modes.append(Mode(name, detect_with(pool), pool.size))

    return modes


def run_mode(
    detect: Detect, frames: list[np.ndarray], requests: int, seconds: float
) -> tuple[float, list[float]]:
    """Run as many detections as possible.

    Args:
        detect: Runs a detection
        frames: Images in the size of the model
        requests: Detections that are requested at the same time
        seconds: How long to run

    Returns:
        Detections per second, and the seconds that each of them took
    """

    def request_detections(index: int) -> list[float]:
        durations: list[float] = []
        now = time.monotonic()
        while now < end:
            detect(frames[(index + len(durations)) % len(frames)])
            now, started = time.monotonic(), now
            durations.append(now - started)
        return durations

    start = time.monotonic()
    end = start + seconds
    with ThreadPoolExecutor(requests) as executor:
        results = executor.map(request_detections, range(requests))
        durations = [duration for result in results for duration in result]
    return len(durations) / (time.monotonic() - start), durations


def measure_modes(
    config: OvDetectorConfig, frames: list[np.ndarray], cameras: int, seconds: float
) -> list[Mode]:
    """Measure all modes.

    Args:
        config: Detector to compare
        frames: Images in the size of the model
        cameras: Number of cameras, each one requests one detection at a time
        seconds: Duration of each measurement
    """
    with hide_driver_messages():
        modes = load_modes(config)

    # warming up, measured in both directions, and with a single request
    duration = len(modes) * (WARM_UP_SECONDS + 2 * seconds + 1)
    print(f"Measuring for {duration:.0f} seconds", flush=True)

    for mode in modes:
        run_mode(mode.detect, frames, min(mode.size, cameras), WARM_UP_SECONDS)
    for mode in modes + modes[::-1]:
        requests = min(mode.size, cameras)
        mode.rounds.append(run_mode(mode.detect, frames, requests, seconds)[0])
    for mode in modes:
        mode.alone = run_mode(mode.detect, frames, 1, 1)[1]

    return modes


def format_modes(modes: list[Mode], total_fps: int) -> str:
    """Format the measurements, compared to the first one."""
    lines = [
        "",
        f"{'One detector process':<26}  Detections/s   Gain  Time alone  Regions per frame",
    ]
    for mode in modes:
        gain = f"{mode.throughput / modes[0].throughput - 1:+.0%}"
        lines.append(
            f"{mode.name:<26}  {mode.throughput:>12.1f}"
            f"  {gain if mode is not modes[0] else '-':>5}"
            f"  {float(np.median(mode.alone)) * 1000:>7.0f} ms"
            f"  {mode.throughput / total_fps:>17.1f}"
        )

    lines += [
        "",
        "Time alone: time for a detection while nothing else is waiting",
        "Regions per frame: what each camera can use if all are busy at the same time",
    ]
    return "\n".join(lines)
