"""Plan the fewest detection regions that cover all motion and tracked objects."""

import math
from collections.abc import Sequence
from itertools import combinations

from frigate.config.camera.detect_mw import MinimumRegionEnum
from frigate.detectors.detector_config import ModelConfig
from frigate.util.object import box_inside, box_overlaps, get_min_region_size

Box = tuple[int, int, int, int]

# context added to each side of a box, relative to its longest side
OBJECT_PADDING = 0.15
MOTION_PADDING = 0.25

# anything up to this fraction of a crop is sent without scaling
MAX_CROP_FILL = 0.9

# allows crop origins to be aligned to the chroma planes without losing pixels
ALIGNMENT = 4
CROP_SLACK = 2 * ALIGNMENT

# motion is only grouped into a region that is larger than a crop when that region is
# barely scaled, or when motion fills most of it because it is a single large object
MAX_GROUP_SCALE = 1.25
MIN_LARGE_GROUP_FILL = 0.8

# objects smaller than this fraction of a downscaled region need their own crop
MIN_SCALED_OBJECT_AREA = 0.05

# limits the search for a better solution than the greedy one
MAX_COMBINATIONS = 2000


def get_region_min_size(
    model_config: ModelConfig, minimum_region: MinimumRegionEnum
) -> int:
    """Get the smallest region that may be sent to the detector."""
    if minimum_region == MinimumRegionEnum.native:
        largest_dimension = max(model_config.height, model_config.width)
        return math.ceil(largest_dimension / ALIGNMENT) * ALIGNMENT

    return get_min_region_size(model_config)


def plan_regions(
    frame_shape: tuple[int, int],
    crop_size: int,
    object_boxes: Sequence[Sequence[int]],
    motion_boxes: Sequence[Sequence[int]],
) -> list[Box]:
    """Cover all objects and motion using as few regions as possible.

    Regions are exactly crop_size unless a single object or motion group does not
    fit, in which case it gets one larger region that is scaled down.

    Args:
        frame_shape: Height and width of the detect frame
        crop_size: Size of the square crops, the model size avoids any scaling
        object_boxes: Objects that must be looked at in this frame
        motion_boxes: Motion detected in this frame

    Returns:
        Square regions as x_min, y_min, x_max, y_max
    """
    objects = [
        _pad_box(frame_shape, crop_size, box, OBJECT_PADDING, crop_size // 32)
        for box in _clip_boxes(frame_shape, object_boxes)
    ]
    motion = [
        _pad_motion(frame_shape, crop_size, box)
        for box in _group_boxes(
            frame_shape, crop_size, _clip_boxes(frame_shape, motion_boxes)
        )
    ]

    scaled: list[Box] = []

    def in_scaled_region(box: Box, is_object: bool) -> bool:
        # a small object may not be recognizable once the region is scaled down
        return any(
            box_inside(region, box)
            and (not is_object or _area(box) / _area(region) >= MIN_SCALED_OBJECT_AREA)
            for region in scaled
        )

    # start with the largest since its region can also cover others
    boxes = [(box, True) for box in objects] + [(box, False) for box in motion]
    boxes.sort(key=lambda b: _longest_side(b[0]), reverse=True)
    remaining: list[Box] = []
    for box, is_object in boxes:
        if in_scaled_region(box, is_object):
            continue

        if _longest_side(box) <= crop_size - CROP_SLACK:
            remaining.append(box)
            continue

        size = min(_longest_side(box) + CROP_SLACK, max(frame_shape))
        size = math.ceil(size / ALIGNMENT) * ALIGNMENT
        scaled.append(_place_region(frame_shape, max(size, crop_size), box))

    return scaled + [
        _place_region(frame_shape, crop_size, _union(group))
        for group in _cover_boxes(remaining, crop_size - CROP_SLACK)
    ]


def _longest_side(box: Box) -> int:
    return max(box[2] - box[0], box[3] - box[1])


def _area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _union(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _clip_boxes(
    frame_shape: tuple[int, int], boxes: Sequence[Sequence[int]]
) -> list[Box]:
    """Clip to the frame, estimates of moving objects can be outside of it."""
    height, width = frame_shape
    clipped = []
    for box in boxes:
        x_min = min(max(int(box[0]), 0), width - 1)
        y_min = min(max(int(box[1]), 0), height - 1)
        x_max = max(min(int(box[2]), width), x_min + 1)
        y_max = max(min(int(box[3]), height), y_min + 1)
        clipped.append((x_min, y_min, x_max, y_max))
    return clipped


def _group_boxes(
    frame_shape: tuple[int, int], crop_size: int, boxes: list[Box]
) -> list[Box]:
    """Merge motion that is close together relative to its size.

    One moving object usually causes several motion boxes. Merging them keeps the
    object in one region instead of cutting it apart. Scattered motion is left alone
    if merging it would require scaling the region down.
    """

    def is_close(a: Box, b: Box) -> bool:
        return box_overlaps(_grow(a), _grow(b))

    def can_merge(merged: Box, motion_area: int) -> bool:
        if _longest_side(merged) <= crop_size * MAX_CROP_FILL:
            return True

        padded = _pad_motion(frame_shape, crop_size, merged)
        return (
            _longest_side(padded) <= crop_size * MAX_GROUP_SCALE
            or motion_area / _area(merged) >= MIN_LARGE_GROUP_FILL
        )

    # each group is stored with the total area of the motion inside of it
    groups: list[tuple[Box, int]] = []
    for box in sorted(boxes, key=_area, reverse=True):
        motion_area = _area(box)

        # a merged group can reach other groups, so repeat until nothing is close
        while options := [
            (_longest_side(merged), index)
            for index, (group, group_area) in enumerate(groups)
            if is_close(group, box)
            and can_merge(merged := _union([group, box]), motion_area + group_area)
        ]:
            group, group_area = groups.pop(min(options)[1])
            box = _union([group, box])
            motion_area += group_area

        groups.append((box, motion_area))

    return [box for box, _ in groups]


def _grow(box: Box) -> Box:
    padding = int(_longest_side(box) * MOTION_PADDING)
    return (box[0] - padding, box[1] - padding, box[2] + padding, box[3] + padding)


def _pad_motion(frame_shape: tuple[int, int], crop_size: int, box: Box) -> Box:
    # extra context for motion that does not fit would only scale it down further
    fits = _longest_side(box) <= crop_size * MAX_CROP_FILL
    ratio = MOTION_PADDING if fits else 0
    return _pad_box(frame_shape, crop_size, box, ratio, crop_size // 16)


def _pad_box(
    frame_shape: tuple[int, int],
    crop_size: int,
    box: Box,
    ratio: float,
    min_padding: int,
) -> Box:
    """Add context around a box, but not so much that it needs to be scaled."""
    height, width = frame_shape
    padding = max(int(_longest_side(box) * ratio), min_padding)
    pad_x = pad_y = padding

    if _longest_side(box) <= crop_size * MAX_CROP_FILL:
        available = crop_size - CROP_SLACK
        pad_x = min(padding, (available - (box[2] - box[0])) // 2)
        pad_y = min(padding, (available - (box[3] - box[1])) // 2)

    return (
        max(box[0] - pad_x, 0),
        max(box[1] - pad_y, 0),
        min(box[2] + pad_x, width),
        min(box[3] + pad_y, height),
    )


def _place_region(frame_shape: tuple[int, int], size: int, box: Box) -> Box:
    """Center a region on a box while staying inside the frame if possible."""

    def origin(low: int, high: int, limit: int) -> int:
        centered = max((low + high - size) // 2, 0)
        last = max(limit - size, 0)
        if centered < last:
            return centered // ALIGNMENT * ALIGNMENT
        # round up so that the edge of the frame is always included
        return math.ceil(last / ALIGNMENT) * ALIGNMENT

    x = origin(box[0], box[2], frame_shape[1])
    y = origin(box[1], box[3], frame_shape[0])
    return (x, y, x + size, y + size)


def _cover_boxes(boxes: list[Box], size: int) -> list[list[Box]]:
    """Split boxes into the fewest groups that each fit in a square.

    Any square can be moved right and down until it touches the left and top edge
    of the boxes inside of it, so only those positions need to be considered. Sets
    of boxes are represented as bitmasks.
    """
    if not boxes:
        return []

    columns = [
        sum(1 << i for i, b in enumerate(boxes) if b[0] >= x and b[2] <= x + size)
        for x in {b[0] for b in boxes}
    ]
    rows = [
        sum(1 << i for i, b in enumerate(boxes) if b[1] >= y and b[3] <= y + size)
        for y in {b[1] for b in boxes}
    ]

    # drop squares that cover nothing more than another square does
    squares: list[int] = []
    for square in sorted(
        {c & r for c in columns for r in rows}, key=int.bit_count, reverse=True
    ):
        if square and not any(square & s == square for s in squares):
            squares.append(square)

    everything = (1 << len(boxes)) - 1
    chosen: list[int] = []
    missing = everything
    while missing:
        best = max(squares, key=lambda s: (s & missing).bit_count())
        chosen.append(best)
        missing &= ~best

    # greedy is not always optimal, check if fewer squares are enough
    for count in range(2, len(chosen)):
        if math.comb(len(squares), count) > MAX_COMBINATIONS:
            break
        better = next(
            (c for c in combinations(squares, count) if _combine(c) == everything),
            None,
        )
        if better:
            chosen = list(better)
            break

    groups = []
    missing = everything
    for square in chosen:
        group = [b for i, b in enumerate(boxes) if square & missing & (1 << i)]
        missing &= ~square
        if group:
            groups.append(group)
    return groups


def _combine(squares: Sequence[int]) -> int:
    combined = 0
    for square in squares:
        combined |= square
    return combined
