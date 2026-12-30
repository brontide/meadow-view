"""Save the detected resolution of detect streams in the config file."""

import io
import logging
import os
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.error import YAMLError

from frigate.config.camera.ffmpeg import CameraRoleEnum
from frigate.config.config import (
    DEFAULT_DETECT_DIMENSIONS,
    FrigateConfig,
    stream_info_retriever,
)
from frigate.util.config import find_config_file

logger = logging.getLogger(__name__)

COMMENT = "autodetected"
DEFAULT_RESOLUTION = (
    DEFAULT_DETECT_DIMENSIONS["width"],
    DEFAULT_DETECT_DIMENSIONS["height"],
)

# Same limit as the warning in the detect settings of the UI
MAX_RECOMMENDED_SIDE = 1080
SUGGESTED_SIDE = 720


def _warn_if_large(camera: str, width: int, height: int) -> None:
    """Suggest a smaller resolution if the detected one is larger than recommended."""
    side = min(width, height)

    if side <= MAX_RECOMMENDED_SIDE:
        return

    # multiples of 4 avoid artifacts in the detect stream
    suggested = [round(v * SUGGESTED_SIDE / side / 4) * 4 for v in (width, height)]
    logger.warning(
        "%s was detected at %sx%s, which is larger than recommended for detection. A smaller detect.width and detect.height with the same aspect ratio needs less CPU, for example %sx%s",
        camera,
        width,
        height,
        *suggested,
    )


def _has_resolution(section: Any) -> bool:
    """Check if a detect section of the config file has a width or height."""
    return isinstance(section, dict) and (
        section.get("width") is not None or section.get("height") is not None
    )


def add_resolution(text: str, camera: str, width: int, height: int) -> str | None:
    """Add a detect resolution to a camera in the text of a config file.

    Args:
        text: Content of the config file
        camera: Name of the camera
        width: Detected width
        height: Detected height

    Returns:
        The new content, or None if the resolution is already configured

    Raises:
        ValueError: If the resolution can not be added without other changes
    """
    yaml = YAML()
    yaml.indent(mapping=2, sequence=4, offset=2)
    data = yaml.load(text)
    camera_data = data["cameras"][camera]

    if _has_resolution(data.get("detect")) or _has_resolution(
        camera_data.get("detect")
    ):
        return None

    # New keys go first, since blank lines and comments below a section belong
    # to its last key
    if "detect" not in camera_data:
        camera_data.insert(0, "detect", CommentedMap())
    elif camera_data["detect"] is None:
        camera_data["detect"] = CommentedMap()

    detect = camera_data["detect"]

    for key, value in (("height", height), ("width", width)):
        detect.pop(key, None)
        detect.insert(0, key, value, comment=COMMENT)

    output = io.StringIO()
    yaml.dump(data, output)
    new_text = output.getvalue()

    # Nothing else may change, for example another camera that shares the
    # section with a YAML alias
    expected = YAML(typ="safe").load(text)
    camera_config = expected["cameras"][camera]
    camera_config["detect"] = {
        **(camera_config.get("detect") or {}),
        "width": width,
        "height": height,
    }

    if YAML(typ="safe").load(new_text) != expected:
        raise ValueError("Unexpected changes to the config")

    return new_text


def save_detected_resolutions(config: FrigateConfig) -> None:
    """Save detected resolutions of cameras with autodetect_resolution.

    Only resolutions that were read from the stream are saved, never the
    default that is used when that fails.
    """
    detected: dict[str, tuple[int, int]] = {}

    for name, camera in config.cameras.items():
        if not camera.detect.autodetect_resolution:
            continue

        path = next(
            i.path for i in camera.ffmpeg.inputs if CameraRoleEnum.detect in i.roles
        )

        if path not in stream_info_retriever.stream_cache:
            continue  # it is configured, so it was not detected

        info: dict[str, Any] = stream_info_retriever.stream_cache[path]  # type: ignore[assignment]

        if info.get("width") and info.get("height"):
            detected[name] = (info["width"], info["height"])
        elif (camera.detect.width, camera.detect.height) == DEFAULT_RESOLUTION:
            logger.warning(
                "Could not detect the resolution of %s, using %sx%s until Frigate is restarted",
                name,
                camera.detect.width,
                camera.detect.height,
            )

    if not detected:
        return

    config_file = find_config_file()

    if not config_file.endswith((".yml", ".yaml")) or not os.access(
        config_file, os.W_OK
    ):
        logger.warning(
            "Detected resolutions can not be saved, the config is read-only or not a YAML file"
        )
        return

    try:
        with open(config_file) as f:
            text = f.read()
    except OSError:
        logger.exception("Unable to read the config to save detected resolutions")
        return

    saved: dict[str, tuple[int, int]] = {}

    for name, (width, height) in detected.items():
        try:
            new_text = add_resolution(text, name, width, height)
        except (YAMLError, ValueError, KeyError, AttributeError, TypeError):
            logger.warning(
                "The resolution of %s (%sx%s) can not be added to the config automatically",
                name,
                width,
                height,
            )
            continue

        if new_text is not None:
            text = new_text
            saved[name] = (width, height)

    if not saved:
        return

    try:
        with open(config_file, "w") as f:
            f.write(text)
    except OSError:
        logger.exception("Unable to save detected resolutions in the config")
        return

    logger.info(
        "Saved detected resolutions in the config: %s",
        ", ".join(f"{name} ({w}x{h})" for name, (w, h) in saved.items()),
    )

    for name, (width, height) in saved.items():
        _warn_if_large(name, width, height)
