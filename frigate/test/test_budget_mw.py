import unittest
from types import SimpleNamespace

from frigate.config.camera.detect import DetectConfig
from frigate.video.budget_mw import (
    FrameBudget,
    RegionScheduler,
    get_frame_queue_size,
)

FPS = 5
THRESHOLD = 50


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make_metrics():
    return SimpleNamespace(
        deferred_fps=SimpleNamespace(value=0.0),
        deferred_regions=SimpleNamespace(value=0),
    )


def make_tracker(objects=None, untracked=None, disappeared=None):
    objects = objects or {}
    return SimpleNamespace(
        tracked_objects=objects,
        untracked_object_boxes=untracked or [],
        disappeared={id: (disappeared or {}).get(id, 0) for id in objects},
        track_id_map={f"norfair-{id}": id for id in objects},
        trackers={},
        default_tracker={
            "static": SimpleNamespace(
                tracked_objects=[
                    SimpleNamespace(
                        global_id=f"norfair-{id}", is_initializing=False, hit_counter=3
                    )
                    for id in objects
                ]
            )
        },
    )


def hit_counters(tracker):
    return {
        obj.global_id.removeprefix("norfair-"): obj.hit_counter
        for obj in tracker.default_tracker["static"].tracked_objects
    }


def make_object(box, motionless=0):
    return {
        "label": "car",
        "score": 0.8,
        "box": box,
        "estimate": box,
        "area": 100,
        "ratio": 1.0,
        "region": (0, 0, 640, 640),
        "motionless_count": motionless,
    }


def region(index):
    return (index * 1000, 0, index * 1000 + 640, 640)


def box(index, size=50):
    x = index * 1000 + 300
    return (x, 300, x + size, 300 + size)


class TestFrameBudget(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.budget = FrameBudget(self.clock)

    def run_frame(self, wanted, region_time, waiting=0):
        """Process a frame that wants a number of regions."""
        self.budget.start_frame(FPS, waiting)
        count = 0
        while count < wanted and (count == 0 or self.budget.has_time_for(1)):
            self.clock.now += region_time
            self.budget.add_region_time(region_time)
            count += 1
        self.budget.end_frame()
        return count

    def test_less_time_while_frames_are_waiting(self):
        for waiting, expected in ((0, 8), (1, 8), (2, 2), (4, 1), (9, 1)):
            with self.subTest(waiting=waiting):
                self.budget = FrameBudget(self.clock)
                self.run_frame(1, 0.05)
                self.clock.now += 5
                self.run_frame(1, 0.05)
                self.assertEqual(self.run_frame(20, 0.05, waiting), expected)

    def test_catches_up_after_stream_stalled(self):
        self.run_frame(1, 0.05)
        start, arrived, processed, delays = self.clock.now, 10, 0, []
        # ten frames arrive at once, then one for each interval, and all want more
        # regions than there is time for
        while processed < 40:
            arrived = 10 + int((self.clock.now - start) * FPS)
            if arrived == processed:
                self.clock.now += 0.01
                continue
            self.run_frame(20, 0.05, arrived - processed - 1)
            processed += 1
            delays.append(arrived - processed)

        self.assertLess(max(delays), 12)
        self.assertLessEqual(max(delays[20:]), 2)

    def test_frame_queue_size(self):
        enabled = DetectConfig(fps=5, auto_frame_budget=True)
        self.assertEqual(get_frame_queue_size(DetectConfig(fps=5), 50), 2)
        self.assertEqual(get_frame_queue_size(enabled, 50), 10)
        # frames that wait must not be overwritten
        self.assertEqual(get_frame_queue_size(enabled, 20), 5)
        self.assertEqual(get_frame_queue_size(enabled, 0), 2)

    def test_sustained_load_matches_fps(self):
        counts = [self.run_frame(20, 0.06) for _ in range(100)]
        self.assertAlmostEqual(sum(counts[10:]) / 90, 0.2 / 0.06, delta=0.1)

    def test_unused_time_allows_a_burst(self):
        for _ in range(5):
            self.run_frame(1, 0.05)
        self.assertGreaterEqual(self.run_frame(20, 0.05), 7)
        # and is then used up
        self.assertLessEqual(self.run_frame(20, 0.05), 4)

    def test_burst_is_limited_to_the_frame_queue(self):
        for _ in range(100):
            self.run_frame(0, 0.05)
        start = self.clock.now
        self.run_frame(100, 0.05)
        self.assertLessEqual(self.clock.now - start, 2 / FPS + 1e-6)

    def test_recovers_from_a_timeout(self):
        self.run_frame(1, 0.05)
        self.run_frame(1, 5)
        counts = [self.run_frame(3, 0.05) for _ in range(20)]
        self.assertTrue(all(count >= 1 for count in counts))
        self.assertEqual(counts[-1], 3)

    def test_adapts_to_a_slower_detector(self):
        for _ in range(20):
            self.run_frame(20, 0.02)
        counts = [self.run_frame(20, 0.1) for _ in range(30)]
        self.assertAlmostEqual(sum(counts[10:]) / 20, 2, delta=0.1)


class TestRegionScheduler(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.metrics = make_metrics()
        self.scheduler = RegionScheduler("test", self.metrics, self.clock)

    def run_frame(
        self,
        regions,
        tracker=None,
        motion=(),
        region_time=0.15,
        motion_score=None,
        waiting=0,
    ):
        """Process a frame, the default only leaves time for a single region."""
        tracker = tracker or make_tracker()
        self.scheduler.start_frame(FPS, waiting)
        self.scheduler.prioritize(regions, tracker, [], THRESHOLD, motion, motion_score)
        for _ in self.scheduler.run("frame"):
            self.clock.now += region_time
        completed, unchecked = self.scheduler.finish()
        self.scheduler.end_frame()
        return completed, unchecked

    def use_up_saved_time(self):
        self.run_frame([region(9)], region_time=0.4)

    def test_disabled_by_default(self):
        self.assertFalse(DetectConfig().auto_frame_budget)

    def test_everything_runs_when_there_is_time(self):
        regions = [region(i) for i in range(4)]
        motion = [box(i) for i in range(4)]
        completed, unchecked = self.run_frame(regions, motion=motion, region_time=0.01)
        self.assertCountEqual(completed, regions)
        self.assertEqual(unchecked, [])
        self.assertEqual(self.metrics.deferred_regions.value, 0)

    def test_objects_before_motion_before_rechecks(self):
        tracker = make_tracker(
            {"car": make_object(box(0), THRESHOLD), "person": make_object(box(2))}
        )
        completed, _ = self.run_frame(
            [region(0), region(1), region(2)], tracker, [box(1, 200)], 0.001
        )
        self.assertEqual(completed, [region(2), region(1), region(0)])

    def test_larger_motion_first(self):
        completed, _ = self.run_frame(
            [region(0), region(1)], motion=[box(0, 20), box(1, 80)], region_time=0.001
        )
        self.assertEqual(completed, [region(1), region(0)])

    def test_motion_score_is_used_when_there_is_not_enough_time(self):
        self.use_up_saved_time()
        regions = [region(0), region(1)]
        headlights, person = box(0, 300), box(1, 40)
        scores = {headlights: 0.1, person: 0.9}
        completed, _ = self.run_frame(
            regions, motion=[headlights, person], motion_score=scores.get
        )
        self.assertEqual(completed, [region(1)])

    def test_motion_score_is_not_calculated_when_everything_fits(self):
        def motion_score(_):
            self.fail("motion score is not needed")

        self.run_frame([region(0)], motion=[box(0)], region_time=0.01)
        regions = [region(0), region(1)]
        completed, _ = self.run_frame(
            regions,
            motion=[box(0), box(1)],
            region_time=0.01,
            motion_score=motion_score,
        )
        self.assertCountEqual(completed, regions)

    def test_large_motion_does_not_block_small_motion(self):
        self.use_up_saved_time()
        regions = [region(0), region(1)]
        motion = [box(0, 300), box(1, 20)]
        seen = [self.run_frame(regions, motion=motion)[0] for _ in range(4)]
        self.assertIn([region(1)], seen)

    def test_tracked_objects_do_not_block_motion(self):
        self.use_up_saved_time()
        tracker = make_tracker({str(i): make_object(box(i)) for i in range(3)})
        regions = [region(i) for i in range(4)]
        seen = [
            r for _ in range(8) for r in self.run_frame(regions, tracker, [box(3)])[0]
        ]
        self.assertEqual(set(seen), set(regions))

    def test_deferred_recheck_is_kept_and_retried(self):
        self.use_up_saved_time()
        car = make_object(box(0), THRESHOLD)
        tracker = make_tracker({"car": car})
        completed, unchecked = self.run_frame([region(0), region(1)], tracker, [box(1)])
        self.assertEqual(completed, [region(1)])
        self.assertEqual([d[2] for d in unchecked], [car["box"]])
        self.assertEqual(self.scheduler.retry_rechecks(["car", "bike"]), ["bike"])

        _, unchecked = self.run_frame([region(0)], tracker)
        self.assertEqual(unchecked, [])
        self.assertEqual(self.scheduler.retry_rechecks(["car"]), ["car"])

    def test_missing_object_is_not_kept(self):
        """An object that disappeared must be able to expire."""
        self.use_up_saved_time()
        tracker = make_tracker(
            {"a": make_object(box(0), THRESHOLD), "b": make_object(box(1, 200))},
            disappeared={"a": 1},
        )
        completed, unchecked = self.run_frame([region(0), region(1)], tracker)
        self.assertEqual(len(completed), 1)
        self.assertEqual(unchecked, [])

    def test_motion_before_object_that_was_not_found(self):
        self.use_up_saved_time()
        gone = {"gone": make_object(box(0))}
        self.run_frame([region(0)], make_tracker(gone))
        tracker = make_tracker(gone, disappeared={"gone": 1})
        completed, _ = self.run_frame([region(0), region(1)], tracker, [box(1)])
        self.assertEqual(completed, [region(1)])
        # found again
        self.run_frame([region(0)], make_tracker(gone))
        self.assertEqual(self.scheduler.missing, set())

    def test_deferred_object_is_not_considered_missing(self):
        self.use_up_saved_time()
        objects = {"a": make_object(box(0, 200)), "b": make_object(box(1))}
        self.run_frame([region(0), region(1)], make_tracker(objects))
        tracker = make_tracker(objects, disappeared={"b": 1})
        completed, _ = self.run_frame([region(0), region(1)], tracker, [box(2)])
        self.assertEqual(completed, [region(1)])

    def test_new_object_before_motion_that_waited(self):
        self.use_up_saved_time()
        regions = [region(i) for i in range(6)]
        motion = [box(i) for i in range(6)]
        for _ in range(4):
            self.run_frame(regions, motion=motion)
        self.assertGreaterEqual(max(wait for _, wait in self.scheduler.waiting), 4)

        tracker = make_tracker(untracked=[box(6, 20)])
        completed, _ = self.run_frame([*regions, region(6)], tracker, motion)
        self.assertEqual(completed[0], region(6))

    def test_new_object_is_remembered_until_it_is_confirmed(self):
        self.use_up_saved_time()
        regions = [region(0), region(1)]
        self.run_frame(regions, make_tracker(untracked=[box(0, 200), box(1)]))
        self.assertEqual(self.scheduler.unconfirmed, [box(1)])
        completed, _ = self.run_frame(regions, make_tracker(), [box(0, 200)])
        self.assertEqual(completed, [region(1)])
        self.assertEqual(self.scheduler.unconfirmed, [])

    def test_deferred_object_does_not_expire(self):
        self.use_up_saved_time()
        tracker = make_tracker(
            {"a": make_object(box(0, 200)), "b": make_object(box(1))}
        )
        self.run_frame([region(0), region(1)], tracker)
        self.assertEqual(hit_counters(tracker), {"a": 3, "b": 4})

    def test_missing_object_expires_when_deferred(self):
        self.use_up_saved_time()
        objects = {"gone": make_object(box(0)), "a": make_object(box(1))}
        self.run_frame([region(0)], make_tracker({"gone": objects["gone"]}))
        tracker = make_tracker(objects, disappeared={"gone": 1})
        completed, _ = self.run_frame([region(0), region(1)], tracker)
        self.assertEqual(completed, [region(1)])
        self.assertEqual(hit_counters(tracker), {"gone": 3, "a": 3})

    def test_metrics_and_log(self):
        self.use_up_saved_time()
        regions = [region(i) for i in range(3)]
        motion = [box(i) for i in range(3)]
        self.run_frame(regions, motion=motion)
        self.assertEqual(self.metrics.deferred_regions.value, 2)
        self.assertGreater(self.metrics.deferred_fps.value, 0)

        self.clock.now += 60
        with self.assertLogs("frigate.video.budget_mw", "WARNING") as logs:
            self.run_frame(regions[:1], motion=motion[:1])
        self.assertIn("test: deferred 2 detection regions", logs.output[0])

        self.scheduler.reset()
        self.assertEqual(self.metrics.deferred_fps.value, 0)
        self.assertEqual(self.scheduler.waiting, [])

    def test_only_motion_in_every_other_frame_when_behind(self):
        self.use_up_saved_time()
        tracker = make_tracker({"a": make_object(box(0))})
        self.scheduler.budget._available = -1
        seen = []
        for _ in range(4):
            completed, _ = self.run_frame([region(0)], tracker, waiting=5)
            seen.append((len(completed), self.scheduler.is_motion_only))
        self.assertEqual(seen, [(0, True), (1, False)] * 2)
        # the object was not looked for in two frames, so it is kept
        self.assertEqual(hit_counters(tracker), {"a": 5})

    def test_new_object_is_checked_when_behind(self):
        self.use_up_saved_time()
        self.scheduler.budget._available = -1
        tracker = make_tracker(untracked=[box(0)])
        completed, _ = self.run_frame([region(0)], tracker, waiting=5)
        self.assertEqual(completed, [region(0)])

    def test_frame_without_regions_is_not_motion_only(self):
        self.run_frame([], waiting=5)
        self.assertFalse(self.scheduler.is_motion_only)

    def test_region_list_gets_all_regions(self):
        requests = []

        def detect(frame_name, regions, urgencies, start_by, minimum):
            requests.append((frame_name, regions, urgencies, start_by, minimum))
            return {0: ["person"], 2: []}, 0.05

        self.scheduler.region_list = SimpleNamespace(detect=detect)
        tracker = make_tracker({"a": make_object(box(2))})
        regions = [region(0), region(1), region(2)]
        self.scheduler.start_frame(FPS)
        self.scheduler.prioritize(
            regions, tracker, [], THRESHOLD, [box(0, 80), box(1, 20)]
        )
        results = list(self.scheduler.run("frame1"))
        completed, _ = self.scheduler.finish()

        frame_name, sent, urgencies, start_by, minimum = requests[0]
        self.assertEqual((frame_name, minimum), ("frame1", 1))
        self.assertEqual(sent, [region(2), region(0), region(1)])
        self.assertEqual(urgencies, sorted(urgencies))
        self.assertGreater(start_by, self.clock.now)
        self.assertEqual(results, [(region(2), ["person"]), (region(1), [])])
        self.assertEqual(completed, [region(2), region(1)])
        self.assertEqual([b for b, _ in self.scheduler.waiting], [box(0, 80)])
        self.assertEqual(self.scheduler.budget.region_time, 0.05)

    def test_region_list_can_skip_a_camera_without_objects(self):
        minimums = []

        def detect(_, regions, urgencies, start_by, minimum):
            minimums.append(minimum)
            return ({0: []} if minimum else {}), 0.1

        self.scheduler.region_list = SimpleNamespace(detect=detect)
        for _ in range(3):
            self.run_frame([region(0)], motion=[box(0)])
        self.assertEqual(minimums, [0, 1, 0])

        self.scheduler.reset()
        tracker = make_tracker({"a": make_object(box(0))})
        for _ in range(2):
            self.run_frame([region(0)], tracker)
        self.assertEqual(minimums[3:], [1, 1])

    def test_region_list_without_an_answer(self):
        self.scheduler.region_list = SimpleNamespace(detect=lambda *_: ({}, None))
        completed, _ = self.run_frame([region(0)], motion=[box(0)])
        self.assertEqual(completed, [])
        self.assertTrue(self.scheduler.is_motion_only)
        self.assertEqual(self.metrics.deferred_regions.value, 1)


if __name__ == "__main__":
    unittest.main()
