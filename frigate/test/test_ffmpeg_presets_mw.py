import os
import statistics
import subprocess as sp
import tempfile
import unittest
from itertools import pairwise

from frigate.api.app import ffmpeg_presets
from frigate.ffmpeg_presets import PRESETS_RECORD_OUTPUT, parse_preset_output_record
from frigate.ffmpeg_presets_mw import SMOOTH_RECORD_PRESETS, SMOOTH_TIMESTAMPS_ARGS

FFMPEG_BIN = "/usr/lib/ffmpeg/8.0/bin"


class TestSmoothRecordPresets(unittest.TestCase):
    def test_smooth_presets_only_add_the_filter(self):
        for name in SMOOTH_RECORD_PRESETS:
            stock = parse_preset_output_record(name, False)
            assert "-bsf" not in stock
            assert (
                parse_preset_output_record(f"{name}-smooth", False)
                == stock + SMOOTH_TIMESTAMPS_ARGS
            )

    def test_smooth_presets_support_hvc1(self):
        args = parse_preset_output_record("preset-record-generic-smooth", True)
        assert args[-2:] == ["-tag:v", "hvc1"]

    def test_all_record_presets_are_offered_in_the_ui(self):
        offered = ffmpeg_presets().body.decode()
        for name in PRESETS_RECORD_OUTPUT:
            assert f'"{name}"' in offered

    @unittest.skipUnless(os.path.exists(FFMPEG_BIN), "requires the bundled ffmpeg")
    def test_jitter_is_removed_at_different_frame_rates(self):
        for fps in (5, 12, 25):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as tmp:
                source, output = f"{tmp}/in.mkv", f"{tmp}/out.mkv"
                jitter = f"setts=ts='TS+random(1)*0.8/{fps}/TB'"
                ffmpeg = [f"{FFMPEG_BIN}/ffmpeg", "-v", "error", "-f"]
                sp.run(
                    ffmpeg
                    + ["lavfi", "-i", f"testsrc=s=160x120:r={fps}:d=40"]
                    + ["-c:v", "libx264", "-bf", "0", "-bsf:v", jitter, source],
                    check=True,
                )
                sp.run(
                    ffmpeg
                    + ["matroska", "-i", source, "-c", "copy"]
                    + SMOOTH_TIMESTAMPS_ARGS
                    + [output],
                    check=True,
                )

                before, after = self._intervals(source), self._intervals(output)
                assert len(before) == len(after)
                assert statistics.pstdev(after) < statistics.pstdev(before) / 5
                self.assertAlmostEqual(statistics.mean(after), 1 / fps, delta=0.002)

    @unittest.skipUnless(os.path.exists(FFMPEG_BIN), "requires the bundled ffmpeg")
    def test_camera_clock_jumps_are_removed(self):
        for jump in (43490, -43490):
            with self.subTest(jump=jump), tempfile.TemporaryDirectory() as tmp:
                output = f"{tmp}/out.mkv"
                clock = f"setts=ts='TS+60000/TB+if(gte(N,300),{jump}/TB,0)'"
                sp.run(
                    [f"{FFMPEG_BIN}/ffmpeg", "-v", "error", "-f", "lavfi"]
                    + ["-i", "testsrc=s=160x120:r=15:d=40", "-c:v", "libx264"]
                    + ["-bf", "0", "-bsf:v", f"{clock},{SMOOTH_TIMESTAMPS_ARGS[1]}"]
                    + [output],
                    check=True,
                )

                intervals = self._intervals(output)
                assert len(intervals) == 40 * 15 - 1 - 60
                assert min(intervals) > 0.01
                assert max(intervals) < 0.5

    def _intervals(self, path: str) -> list[float]:
        """Return the time between frames, without the learning phase."""
        result = sp.run(
            [f"{FFMPEG_BIN}/ffprobe", "-v", "error", "-show_entries"]
            + ["packet=pts_time", "-of", "csv=p=0", path],
            check=True,
            capture_output=True,
            text=True,
        )
        times = [float(line.strip(",")) for line in result.stdout.split()]
        return [b - a for a, b in pairwise(times)][60:]


if __name__ == "__main__":
    unittest.main()
