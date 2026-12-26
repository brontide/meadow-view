import os
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from frigate.comms.object_detector_signaler import DetectorProxy
from frigate.object_detection.region_list_mw import (
    RegionAnswerPublisher,
    RegionList,
    RegionListRunner,
    RegionRequest,
    create_region_list_client,
    uses_region_list,
)
from frigate.object_detection.slots_mw import SlotDetectorRunner, get_slot_runner
from frigate.test.test_detector_slots_mw import FakeSlot, SlotRunnerTestCase
from frigate.test.test_detector_slots_mw import make_config as make_slot_config

WIDTH, HEIGHT = 8, 4


def make_request(camera, urgencies, start_by=10.0, minimum=1):
    regions = [(i, 0, i + 1, 1) for i in range(len(urgencies))]
    return RegionRequest(
        camera, 1, "frame", (6, 8), regions, urgencies, start_by, minimum
    )


def make_config(*detectors):
    return SimpleNamespace(detectors=dict(enumerate(detectors)))


def make_detector(**options):
    return make_slot_config().model_copy(update=options)


class TestRegionListOptions(unittest.TestCase):
    def test_disabled_by_default(self):
        self.assertFalse(uses_region_list(make_config(make_detector(slots=4))))
        self.assertIsNone(create_region_list_client(SimpleNamespace(), None, (4, 8)))

    def test_needs_a_single_detector(self):
        detector = make_detector(prioritize_regions=True)
        with self.assertLogs(level="WARNING"):
            self.assertFalse(uses_region_list(make_config(detector, detector)))


class TestRegionList(unittest.TestCase):
    def setUp(self):
        self.list = RegionList()

    def take(self, now=0.0):
        item = self.list.get_next(now)
        return item and (item[0].request.camera, item[1])

    def test_most_urgent_region_of_all_cameras_first(self):
        self.list.add(make_request("tree", [2, 2]))
        self.list.add(make_request("runner", [0, 3]))
        order = [self.take() for _ in range(5)]
        self.assertEqual(
            order, [("runner", 0), ("tree", 0), ("tree", 1), ("runner", 1), None]
        )

    def test_equally_urgent_cameras_take_turns(self):
        self.list.add(make_request("a", [2, 2, 2]))
        self.list.add(make_request("b", [2, 2, 2]))
        self.assertEqual([self.take()[0] for _ in range(4)], ["a", "b", "a", "b"])

    def test_overdue_region_is_urgent(self):
        self.list.add(make_request("late", [10], start_by=1))
        self.list.add(make_request("object", [-3]))
        self.list.add(make_request("new_object", [-100]))
        order = [self.take(now=2)[0] for _ in range(3)]
        self.assertEqual(order, ["new_object", "late", "object"])

    def test_answers_when_everything_is_completed(self):
        self.list.add(make_request("a", [0, 0]))
        first, second = self.list.get_next(0), self.list.get_next(0)
        result = np.ones((20, 6))
        self.list.complete(*second, result, 0.1)
        self.assertEqual(self.list.take_done(0), [])
        self.list.complete(*first, None, 0.1)
        (done,) = self.list.take_done(0)
        self.assertEqual(list(done.answer.results), [1])
        self.assertEqual(done.answer.durations, [0.1])
        self.assertEqual(self.list.take_done(0), [])

    def test_late_regions_are_deferred_after_the_minimum(self):
        self.list.add(make_request("a", [0, 0, 0], start_by=1))
        self.list.add(make_request("b", [0], start_by=1, minimum=0))
        # they get a chance to use a free slot first
        self.assertEqual(self.list.take_done(2), [])
        self.list.set_offered()
        self.assertEqual(self.list.take_done(1), [])
        self.assertEqual([d.request.camera for d in self.list.take_done(2)], ["b"])
        self.assertEqual(self.take(2), ("a", 0))
        self.assertIsNone(self.take(2))

    def test_new_request_replaces_the_previous_one(self):
        self.list.add(make_request("a", [0, 0]))
        self.list.add(make_request("a", [0]))
        self.assertEqual(self.take(), ("a", 0))
        self.assertIsNone(self.take())

    def test_next_deadline(self):
        self.assertIsNone(self.list.get_next_deadline(0))
        self.list.add(make_request("a", [0], start_by=3))
        self.list.add(make_request("b", [0], start_by=2))
        self.assertEqual(self.list.get_next_deadline(0), 2)
        self.assertEqual(self.list.get_next_deadline(2.5), 3)


class TestRegionListRunner(SlotRunnerTestCase):
    """Runs the detector and the client with the real messages between them."""

    runner_class = RegionListRunner

    @classmethod
    def setUpClass(cls):
        os.makedirs("/tmp/cache", exist_ok=True)
        cls.proxy = DetectorProxy()

    @classmethod
    def tearDownClass(cls):
        cls.proxy.stop()

    def setUp(self):
        super().setUp()
        # the first 4 rows are the brightness, gray 0 to 7 from left to right
        self.frame = self.create_shm("region_frame", HEIGHT * WIDTH * 3 // 2)
        self.frame.buf[:] = bytes([128]) * (HEIGHT * WIDTH * 3 // 2)

    def make_client(self, camera="slot_a"):
        detector = SimpleNamespace(
            name=camera,
            labels={i: str(i) for i in range(256)},
            detection_queue=self.queue,
            stop_event=self.stop_event,
            fps=SimpleNamespace(update=lambda: None),
        )
        metrics = SimpleNamespace(uses_region_list=True)
        client = create_region_list_client(metrics, detector, (HEIGHT, WIDTH))
        self.addCleanup(client._context.destroy)
        return client

    def start_answering(self, *slots):
        answers = RegionAnswerPublisher()
        time.sleep(0.2)
        self.start(*slots, answers=answers)

    def test_runner_is_selected(self):
        config = make_config(make_detector(prioritize_regions=True))
        self.assertIs(get_slot_runner(config), RegionListRunner)
        config = make_config(make_detector(slots=4))
        self.assertIs(get_slot_runner(config), SlotDetectorRunner)

    def test_client_gets_the_detections_of_each_region(self):
        client = self.make_client()
        self.start_answering(FakeSlot(), FakeSlot())
        regions = [(0, 0, 4, 4), (4, 0, 8, 4)]
        for _ in range(3):
            detections, region_time = client.detect(
                "region_frame", regions, [0, 2], time.monotonic() + 5, 1
            )
            self.assertEqual(list(detections), [0, 1])
            self.assertEqual(len(detections[0]), 20)
            self.assertGreater(region_time, 0)

    def test_regions_of_one_camera_run_at_the_same_time(self):
        finish = threading.Event()
        self.addCleanup(finish.set)
        slots = [FakeSlot(finish=finish), FakeSlot(True, finish)]
        client = self.make_client()
        self.start_answering(*slots)
        results = []
        thread = threading.Thread(
            target=lambda: results.append(
                client.detect(
                    "region_frame", [(0, 0, 4, 4)] * 4, [2] * 4, time.monotonic(), 1
                )
            )
        )
        thread.start()
        self.addCleanup(thread.join)
        self.wait_for(lambda: slots[0].images == 1 and slots[1].images == 1)
        finish.set()
        self.wait_for(lambda: results)
        # there was no time for the others
        self.assertEqual(list(results[0][0]), [0, 1])

    def test_missing_frame_is_deferred(self):
        client = self.make_client()
        self.start_answering(FakeSlot())
        with self.assertLogs(level="WARNING"):
            result = client.detect("no_frame", [(0, 0, 4, 4)], [0], time.monotonic(), 1)
        self.assertEqual(result, ({}, None))

    def test_camera_without_a_list(self):
        self.start_answering(FakeSlot())
        self.queue.put("slot_b")
        self.wait_for(lambda: self.published == ["slot_b"])
        self.assertEqual(self.score("slot_b"), 2)

    def test_failed_region_stops_the_process(self):
        self.queue.put(make_request("slot_a", [0]))
        self.queue.put("slot_a")
        with self.assertLogs(level="ERROR"), self.assertRaises(RuntimeError):
            self.runner.run_slots(
                self.make_pool(FakeSlot(error=RuntimeError("device lost"))),
                self.publisher,
                SimpleNamespace(publish=lambda *_: None, stop=lambda: None),
            )


if __name__ == "__main__":
    unittest.main()
