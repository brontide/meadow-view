import random
import unittest
from itertools import product

from frigate.config.camera.detect import DetectConfig
from frigate.config.camera.detect_mw import MinimumRegionEnum
from frigate.detectors.detector_config import ModelConfig
from frigate.util.object import get_min_region_size
from frigate.video.regions_mw import (
    _cover_boxes,
    get_region_min_size,
    plan_regions,
)

FRAME_4K = (2160, 3840)
CROP = 640


def contains(region, box):
    return (
        region[0] <= box[0]
        and region[1] <= box[1]
        and region[2] >= box[2]
        and region[3] >= box[3]
    )


def size(region):
    return region[2] - region[0]


class TestRegionMinSize(unittest.TestCase):
    def test_defaults_match_stock(self):
        config = DetectConfig()
        self.assertFalse(config.merge_regions)
        for dimension in (300, 320, 640):
            model = ModelConfig(width=dimension, height=dimension)
            self.assertEqual(
                get_region_min_size(model, config.minimum_region),
                get_min_region_size(model),
            )

    def test_native_is_model_size(self):
        model = ModelConfig(width=640, height=640)
        self.assertEqual(get_region_min_size(model, MinimumRegionEnum.native), 640)


class TestPlanRegions(unittest.TestCase):
    def test_nothing_to_do(self):
        self.assertEqual(plan_regions(FRAME_4K, CROP, [], []), [])

    def test_nearby_motion_shares_one_native_crop(self):
        motion = [(1000, 1000, 1040, 1080), (1300, 1100, 1350, 1200)]
        regions = plan_regions(FRAME_4K, CROP, [], motion)
        self.assertEqual(len(regions), 1)
        self.assertEqual(size(regions[0]), CROP)
        self.assertTrue(all(contains(regions[0], m) for m in motion))

    def test_objects_and_motion_share_crops(self):
        person, motion = (1000, 1000, 1100, 1300), (1200, 1100, 1250, 1150)
        regions = plan_regions(FRAME_4K, CROP, [person], [motion])
        self.assertEqual(len(regions), 1)

    def test_object_without_motion_is_covered(self):
        """Every known object must be confirmed, even when it is not moving."""
        person = (3000, 500, 3100, 800)
        regions = plan_regions(FRAME_4K, CROP, [person], [(100, 100, 150, 150)])
        self.assertEqual(len(regions), 2)
        self.assertTrue(any(contains(r, person) for r in regions))

    def test_object_estimate_outside_frame(self):
        regions = plan_regions(FRAME_4K, CROP, [(3900, -50, 4000, 100)], [])
        self.assertEqual(regions, [(3200, 0, 3840, 640)])

    def test_fragments_of_large_object_are_not_cut_apart(self):
        fragments = [(1000, 400, 1400, 900), (1050, 950, 1350, 1500)]
        regions = plan_regions(FRAME_4K, CROP, [], fragments)
        self.assertEqual(len(regions), 1)
        self.assertGreater(size(regions[0]), CROP)
        self.assertTrue(all(contains(regions[0], f) for f in fragments))

    def test_scattered_motion_is_not_scaled(self):
        """Headlights along a street must not cause one large region."""
        lights = [(x, 300, x + 200, 360) for x in range(50, 1400, 290)]
        regions = plan_regions((576, 1536), CROP, [], lights)
        self.assertLessEqual(len(regions), 3)
        self.assertEqual({size(r) for r in regions}, {CROP})

    def test_slightly_larger_frame_uses_one_region(self):
        """One region with minimal scaling is better than two overlapping ones."""
        motion = [(20, 100, 300, 460), (320, 120, 680, 450)]
        regions = plan_regions((480, 704), CROP, [], motion)
        self.assertEqual(regions, [(0, 0, 704, 704)])

    def test_object_that_barely_fits_is_not_scaled(self):
        regions = plan_regions(FRAME_4K, CROP, [(1000, 1000, 1300, 1570)], [])
        self.assertEqual([size(r) for r in regions], [CROP])

    def test_small_object_next_to_large_one_gets_own_crop(self):
        car, cat = (1000, 800, 2200, 1500), (1500, 1550, 1560, 1590)
        regions = plan_regions(FRAME_4K, CROP, [car, cat], [])
        self.assertEqual(sorted(size(r) == CROP for r in regions), [False, True])
        native = next(r for r in regions if size(r) == CROP)
        self.assertTrue(contains(native, cat))

    def test_frame_smaller_than_crop(self):
        regions = plan_regions((480, 704), CROP, [], [(600, 400, 690, 470)])
        self.assertEqual(regions, [(64, 0, 704, 640)])

    def test_thin_object_inside_scaled_region(self):
        """Too long for a crop, but tiny compared to the larger region."""
        large, thin = (0, 0, 3000, 2100), (500, 1000, 1200, 1020)
        regions = plan_regions(FRAME_4K, CROP, [large, thin], [])
        self.assertEqual(len(regions), 2)
        self.assertTrue(all(contains(regions[1], b) for b in [thin]))

    def test_random_scenes(self):
        rng = random.Random(0)
        for frame_shape in (FRAME_4K, (480, 704), (576, 1536), (1082, 1922)):
            for _ in range(150):
                height, width = frame_shape
                boxes = []
                for _ in range(rng.randint(1, 14)):
                    x, y = rng.randrange(width - 10), rng.randrange(height - 10)
                    w, h = rng.randint(5, width // 4), rng.randint(5, height // 2)
                    boxes.append((x, y, min(x + w, width), min(y + h, height)))
                split = rng.randint(0, len(boxes))
                regions = plan_regions(frame_shape, CROP, boxes[:split], boxes[split:])
                self.assertLessEqual(len(regions), len(boxes))
                for box in boxes:
                    self.assertTrue(any(contains(r, box) for r in regions))
                for r in regions:
                    self.assertGreaterEqual(size(r), CROP)
                    self.assertEqual(size(r), r[3] - r[1])
                    self.assertEqual([r[0] % 4, r[1] % 4, size(r) % 4], [0, 0, 0])

    def test_cover_is_minimal(self):
        rng = random.Random(1)

        def fits(group):
            return (
                max(b[2] for b in group) - min(b[0] for b in group) <= 100
                and max(b[3] for b in group) - min(b[1] for b in group) <= 100
            )

        for _ in range(60):
            boxes = []
            for _ in range(5):
                x, y = rng.randrange(250), rng.randrange(250)
                boxes.append((x, y, x + rng.randint(5, 60), y + rng.randint(5, 60)))
            # try every way of splitting the boxes into groups
            minimum = min(
                len(set(split))
                for split in product(range(5), repeat=5)
                if all(
                    fits([b for b, s in zip(boxes, split) if s == g])
                    for g in set(split)
                )
            )
            self.assertEqual(len(_cover_boxes(boxes, 100)), minimum)


if __name__ == "__main__":
    unittest.main()
