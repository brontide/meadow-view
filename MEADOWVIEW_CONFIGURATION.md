# Meadow-View Configuration Reference

All meadow-view options are **opt-in**. With none of them set, behavior matches stock Frigate v0.18.

---

## Recording

### `-smooth` record presets

| | |
|---|---|
| **YAML path** | `ffmpeg.output_args.record` |
| **Type** | string, one of the presets below |
| **Default** | `preset-record-generic-audio-aac` (stock Frigate) |
| **Scope** | global or per-camera |
| **Restart required** | yes |

Fixes recordings that stutter during playback because the camera sends frames with uneven timestamps. The video is not re-encoded and no frames are added or dropped.

| Preset | Same as the stock preset, with smooth timestamps |
|---|---|
| `preset-record-generic-smooth` | `preset-record-generic` (no audio) |
| `preset-record-generic-audio-copy-smooth` | `preset-record-generic-audio-copy` |
| `preset-record-generic-audio-aac-smooth` | `preset-record-generic-audio-aac` |

```yaml
ffmpeg:
  output_args:
    record: preset-record-generic-audio-copy-smooth
```

There is nothing to tune per camera. The frame rate and audio sample rate are learned from each stream, so the same preset can be used globally, and it has little effect on cameras that already have even timestamps.

The default `input_args` (`preset-rtsp-generic`) can be kept. It replaces the camera's timestamps with the time each frame arrived, which adds network jitter, but the smooth presets remove that as well. With `preset-rtsp-restream` the result is slightly smoother on some cameras, by a few milliseconds per frame.

How it behaves:

- Each frame is placed one average frame period after the previous one, and 5% of the difference from the original timestamp is corrected per frame. Recordings therefore stay in sync with real time, and audio stays in sync with video.
- The period is learned during the first 50 frames after ffmpeg starts, so the first few seconds can still be uneven.
- When more than a second of video is missing, the gap is kept and the period is learned again. This can also happen once, as a jump of about a second, when a camera lowers its frame rate a lot, for example at night.
- When the clock of a camera jumps, which can happen each time it reconnects, the recording continues from the previous frame. With the stock presets and `preset-rtsp-restream`, a jump can leave recordings unplayable until ffmpeg restarts.
- Only new recordings are affected.

To check whether a camera needs this, compare the time between frames in one of its recordings. Even spacing means it does not:

```bash
docker exec frigate /usr/lib/ffmpeg/8.0/bin/ffprobe -v error -select_streams v \
  -show_entries packet=duration_time -of csv=p=0 /media/frigate/recordings/<date>/<hour>/<camera>/<file>.mp4
```

For custom record arguments, append the `-bsf` option from `frigate/ffmpeg_presets_mw.py` to them.

---

## User Interface

### `inference_threshold`

| | |
|---|---|
| **YAML path** | `ui.inference_threshold.warning`, `ui.inference_threshold.error` |
| **Type** | integer, milliseconds, at least 1 |
| **Default** | `warning: 50`, `error: 100` (stock Frigate) |
| **Scope** | global only |

Sets the detector inference time above which the UI reports a detector as slow (`warning`) or very slow (`error`). It applies to the status messages and to the colors of the inference graph on the System metrics page. It does not change detection.

Raise both values on hardware that is slower but still keeps up with the cameras, so that the UI stops reporting a problem.

---

## Recommended Container Settings

### `OPENCV_FOR_THREADS_NUM`

OpenCV splits its work across all CPU cores by default. Most frames that Frigate handles are so small that starting and synchronizing the threads costs more CPU time than the work itself.

Camera tracking, birdseye, previews, and enrichments already run OpenCV on one thread and need no setting. This optional variable does the same for the rest of Frigate, such as review thumbnails, snapshots, and images from the API:

```yaml
services:
  frigate:
    environment:
      OPENCV_FOR_THREADS_NUM: "1"
```

This is an environment variable of the container, not a Frigate config option, and is not set by default. These remaining tasks run less often, so expect a small saving. Large snapshots can take a few milliseconds longer.

---

## Full Example

```yaml
ffmpeg:
  output_args:
    record: preset-record-generic-audio-copy-smooth

ui:
  inference_threshold:
    warning: 75
    error: 150
```
