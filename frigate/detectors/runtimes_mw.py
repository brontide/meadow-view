"""Explain how to add detector runtimes that are not part of the image."""

import importlib.util

# detector type -> (Python module of the runtime, name in EXTRA_RUNTIMES)
OPTIONAL_RUNTIMES = {
    "hailo8l": ("hailo_platform", "hailo"),
    "memryx": ("memryx", "memryx"),
}


def check_runtime(detector_type: str) -> None:
    """Raise an ImportError if the runtime of a detector was left out of the image.

    Args:
        detector_type: The type of the detector in the configuration
    """
    if detector_type not in OPTIONAL_RUNTIMES:
        return

    module, runtime = OPTIONAL_RUNTIMES[detector_type]

    if importlib.util.find_spec(module) is None:
        raise ImportError(
            f"The runtime of the {detector_type} detector is not part of this image. "
            f'Build it with: make local-runtimes EXTRA_RUNTIMES="{runtime}"'
        )
