# Meadow-View Configuration Reference

All meadow-view options are **opt-in**. With none of them set, behavior matches stock Frigate v0.18.

---

## Motion Detection

### `method`

| | |
|---|---|
| **YAML path** | `motion.method` |
| **Type** | string enum: `improved`, `mog2` or `knn` |
| **Default** | `improved` |
| **Scope** | global or per-camera |
| **Restart required** | yes |

Selects the motion detection algorithm.

- **`improved`**: The stock Frigate frame-differencing detector.
- **`mog2`**: OpenCV's MOG2 (Mixture of Gaussians) background subtractor. It builds a statistical model of the background over time and handles shadows and repetitive motion like wind-blown foliage well. A good general-purpose choice for outdoor scenes.
- **`knn`**: OpenCV's KNN (K-Nearest Neighbors) background subtractor. It compares each pixel to a history of recent samples, so it adapts to backgrounds with several stable states, such as rippling water, flickering monitors, or complex indoor lighting. It uses more CPU than MOG2 and is best used for individual cameras where MOG2 struggles.

```yaml
motion:
  method: mog2

cameras:
  garage:
    motion:
      method: knn
      threshold: 200
```

The other `motion` options have a slightly different meaning with `mog2` and `knn`:

| Option | Meaning with `mog2` and `knn` |
|---|---|
| `threshold` | Squared distance from the background model (`varThreshold` for MOG2, `dist2Threshold` for KNN), not a brightness difference. Higher is less sensitive. The two methods use different scales, so tune this separately for each. OpenCV's own defaults are 16 for MOG2 and 400 for KNN. Frigate limits this option to 255, so start KNN at around 200. |
| `frame_alpha` | Sets how many frames the background model remembers: `1 / frame_alpha`, limited to 50 through 2000. |
| `delta_alpha` | Learning rate while the detector is calibrating. |
| `contour_area` | Relative to a frame height of 100 and scaled to `frame_height`. At `frame_height: 300`, a value of 10 requires 90 pixels. Values tuned for `improved` at a larger `frame_height` are therefore too high. |

`improve_contrast: false` is recommended for `mog2` and `knn`. They already adapt to the noise and brightness of each pixel, and stretching the contrast of the whole frame can hide objects that are brighter than most of the scene.

`mog2` runs in a small native library that gives the same result as OpenCV in about half the time and skips masked pixels. OpenCV is used if the library is missing, for example in a devcontainer. The log shows `Using the native library for MOG2` or a warning when a camera starts.

Changing any `motion` option or mask while Frigate is running makes the detector relearn the background.

---

## Object Detection

`minimum_region` and `merge_regions` decide which parts of the frame are sent to the object detector. Used together, they send as few regions as possible and avoid resizing them, so the model sees the original pixels.

```yaml
detect:
  minimum_region: native
  merge_regions: true
```

### `minimum_region`

| | |
|---|---|
| **YAML path** | `detect.minimum_region` |
| **Type** | string enum: `auto` or `native` |
| **Default** | `auto` |
| **Scope** | global or per-camera |
| **Restart required** | yes |

Controls the smallest area of the frame that is sent to the object detector.

- **`auto`**: Stock Frigate behavior. Regions can be as small as 320 pixels, so with a 640 pixel model they are enlarged to twice their size. That also enlarges noise, which can cause false positives.
- **`native`**: Regions are never smaller than the model input size, so nothing is enlarged. Recommended for models that handle small objects well.

### `merge_regions`

| | |
|---|---|
| **YAML path** | `detect.merge_regions` |
| **Type** | boolean |
| **Default** | `false` |
| **Scope** | global or per-camera |
| **Restart required** | no |

Replaces the stock region selection for motion and tracked objects:

1. Motion boxes that are close together relative to their size are grouped, so a moving object is not cut apart. Scattered motion is not grouped if that would require scaling the region down by more than 1.25x.
2. Every object that is being tracked, or that was detected in the previous frame but is not tracked yet, is always covered by a region so that it can be confirmed. Objects that Frigate considers stationary are skipped until they are due for a check or something moves near them, as in stock Frigate.
3. Objects and motion are padded for context and then covered with the fewest regions of the minimum size.
4. An object or area of motion that is too large for one region gets a single larger region that is scaled down. Small objects inside of it still get their own region.

The scan of commonly used regions when a camera starts is unchanged. The historical region size grid is only used for that scan.

### `auto_frame_budget`

| | |
|---|---|
| **YAML path** | `detect.auto_frame_budget` |
| **Type** | boolean |
| **Default** | `false` |
| **Scope** | global or per-camera |
| **Restart required** | yes, for the longer frame queue |

```yaml
detect:
  auto_frame_budget: true
```

A camera runs its regions one after another. When there are more regions than the detector can handle before the next frame arrives, stock Frigate skips whole frames, and then nothing in them is tracked. With this option, the frames are still processed, but only the most important regions are run. The others are deferred to the next frames.

There is nothing to tune. Each camera measures how long a region takes, including the time spent waiting for a detector that is busy with other cameras. Each frame may use the time between two frames (`1 / fps`). Unused time is saved for bursts, up to one additional frame.

Regions are run in this order. At least one is run for every frame, or for every other frame while a camera catches up:

1. New objects that still need to be confirmed.
2. Objects that are being tracked.
3. Motion. With `mog2` and `knn`, motion that looks the least like the background goes first. Headlights and shadows change the brightness of a surface but not its pattern, so they are looked at after people and cars. With `improved`, the largest motion goes first.
4. Objects that were looked for but not found, since they may have left.
5. Regular checks of stationary objects.

A deferred region becomes more urgent with every frame, so a tree that is always moving cannot keep a person from being detected. Objects in deferred regions are not treated as missing, so they do not expire.

It works with both the stock region selection and `merge_regions`, but `merge_regions` needs fewer regions to begin with.

#### Stalled camera streams

Frames can also be lost when the detector is fast enough. If the stream of a camera stalls, for example because of a bad cable or a weak wireless connection, the delayed frames arrive all at once. Stock Frigate lets two frames wait and skips the others, so a person or car seems to jump, and the tracker reports it as a new object.

With this option, up to 2 seconds of frames can wait (10 frames at 5 FPS). While more than one frame is waiting, each frame gets less time and only runs its most important regions, so the camera catches up. If there is no time left at all, every other frame only detects motion, and the tracker predicts where the objects are. Longer stalls can still split an object into several. The queue is limited to a quarter of the frames that fit into shared memory, so if `/dev/shm` is too small, fewer frames can wait.

`skipped_fps` shows the frames that were lost anyway.

#### Monitoring

Deferred regions mean that the detector cannot keep up with everything that moves. A few during a storm are harmless, but if they are common, consider a faster detector, a lower detect resolution, or a motion mask.

| Where | What |
|---|---|
| **System metrics > Cameras** | `deferred` line in the Frames / Detections graph, only for cameras that use this option |
| **`/api/stats`** and MQTT `frigate/stats` | `deferred_fps`: regions deferred per second, `deferred_regions`: total since Frigate was started, both per camera |
| **`/api/metrics`** (Prometheus) | `frigate_deferred_regions_total` |
| **Log** | One warning per minute and camera while regions are being deferred, for example: `front: deferred 98 detection regions in the last 60 seconds, longest wait 3 frames, 51 ms per region` |

`deferred_regions` counts a region again for every frame it is deferred.

### `autodetect_resolution`

| | |
|---|---|
| **YAML path** | `detect.autodetect_resolution` |
| **Type** | boolean |
| **Default** | `false` |
| **Scope** | global or per-camera |
| **Restart required** | yes |

```yaml
detect:
  autodetect_resolution: true
```

If `detect.width` and `detect.height` are not set, Frigate reads the resolution of the detect stream at every start. That takes up to about 5 seconds per camera, and if it fails, 1280x720 is used without a warning. This distorts the picture if the stream has another aspect ratio.

With this option, a resolution that was read from the stream is saved in the config, so it only has to work once:

```yaml
cameras:
  front:
    detect:
      width: 1536 # autodetected
      height: 576 # autodetected
```

- If the resolution can not be read, nothing is saved. 1280x720 is used until the next start as in stock Frigate, but a warning is logged.
- If the shorter side of a saved resolution is above 1080, a warning with a smaller suggestion is logged once. The detected resolution is still saved, since it can help with small objects.
- A configured resolution is never changed, for the camera or in the global `detect` section.
- After changing the resolution of the camera, remove both lines and restart Frigate to detect it again.
- The config has to be a writable YAML file. A `detect` section that several cameras share with a YAML alias is not changed.

### `slots` and `cpu_threads`

| | |
|---|---|
| **YAML path** | `detectors.<name>.slots`, `detectors.<name>.cpu_threads` |
| **Type** | integer |
| **Default** | `slots: 1`, `cpu_threads: 0` |
| **Scope** | each detector with `type: openvino` |
| **Restart required** | yes |

```yaml
detectors:
  ov:
    type: openvino
    device: GPU
    slots: 0
    cpu_threads: 4
```

Stock Frigate runs one detection at a time in each detector, so the GPU waits while the images and results are processed. With `slots`, a single detector runs several detections at the same time, each for a different camera. This is faster than several detectors and needs less memory, so configure only one for each GPU. The model converts the images on the GPU instead of the CPU.

| Option | Description |
|---|---|
| `slots` | Detections at the same time. `0` lets OpenVINO choose, which is a good start. `1` is the stock behavior. |
| `cpu_threads` | Also run detections on the CPU with this number of threads, but only while all slots are in use. `0` does not use the CPU. |

The CPU can help an integrated GPU if it supports DL Boost (VNNI). More threads are not always faster, for example if they do not fit on the performance cores. Use the [benchmark](#comparing-detection-slots) to find out if it is worth it.

A detection on the CPU should take less time than there is between two frames, 200 ms at 5 FPS. A camera waits for all regions of a frame, so with `prioritize_regions` a CPU helper with too few threads can delay it more than it helps.

The inference time in the UI is the average of the slots without the CPU. It increases while several detections run at the same time, although more of them are completed.

Models with the type `dfine`, and models that do not use `nchw` or `nhwc` as input tensor, run without slots.

### `prioritize_regions`

| | |
|---|---|
| **YAML path** | `detectors.<name>.prioritize_regions` |
| **Type** | boolean |
| **Default** | `false` |
| **Scope** | a single detector with `type: openvino` |
| **Restart required** | yes |

```yaml
detect:
  auto_frame_budget: true

detectors:
  ov:
    type: openvino
    device: GPU
    slots: 0
    prioritize_regions: true
```

Stock Frigate runs detections in the order in which the cameras ask for them, and a camera only asks for its next region after the previous one is done. With this option, each camera sends all regions of a frame at once, and the detector picks the most important region of all cameras whenever a slot is free:

1. New objects that need a second detection to be confirmed
2. Cameras that are late
3. Moving objects
4. Motion, and objects that were not found in the last frame
5. Checks of stationary objects

Regions become more important with every frame they wait, and cameras take turns if their regions are equally important. When the time of a frame is up, the remaining regions are deferred to the next frame.

This has two effects:

- A single busy camera can use all slots, and the CPU with `cpu_threads`.
- If all cameras are busy, a moving person is checked more often than moving trees. A camera without moving objects can skip detection in every other frame, and only detects motion.

It is only used for cameras with [`auto_frame_budget`](#auto_frame_budget). Other cameras, and cameras that are added while Frigate is running, send one region at a time. It has no effect if more than one detector is configured, or if the model can not be used with [slots](#slots-and-cpu_threads).

### Detector benchmark

Measures how many identical detectors are worth running. It is a command and not a setting, and it never changes the configuration.

```bash
docker exec frigate python3 -m frigate.detector_benchmark_mw
```

It loads up to 6 copies of the configured detector, but not more than there are cameras, and measures the throughput with 1, 2, 3, and more of them. This takes one to two minutes. Frigate keeps running, so the load of decoding the camera streams is included, but detection is slower until the test is done. Run it at a quiet time, and again after changing the model or the hardware.

| Option | Description |
|---|---|
| `--detector` | Name of the detector to measure, if they are not all the same. The first one is the default. |
| `--max` | Highest number of detectors to measure. |
| `--seconds` | Duration of each measurement, 3 seconds by default. Use more if the results vary. |
| `--modes` | Compare ways to run OpenVINO instead of the number of detectors, see below. |
| `--model` | Path of another OpenVINO model to measure without changing the configuration, for example with a smaller input size. It must have the same type as the configured model. |

| Column | Description |
|---|---|
| `Detections/s` | Throughput of all detectors together. |
| `Gain` | Additional throughput compared to one detector less. |
| `Time p50`, `Time p95` | Time for a detection, for half and for 95% of them. It increases with every detector, because they share the hardware. |
| `Regions per frame` | How many regions each camera can use for a frame if all cameras are busy. |

The recommendation is the smallest number where one more detector adds less than 10%. More detectors than cameras are never useful, because each camera waits for one detection at a time. To use the result, configure that many detectors with the same settings and different names:

```yaml
detectors:
  ov_0:
    type: openvino
    device: GPU
  ov_1:
    type: openvino
    device: GPU
```

Only `openvino` and `onnx` detectors can be measured. Other devices, such as a Coral, can only be used by a single process.

#### Comparing detection slots

```bash
docker exec frigate python3 -m frigate.detector_benchmark_mw --modes
```

This compares the stock detector with [`slots`](#slots-and-cpu_threads), with and without the CPU, before you change the configuration. It uses the configured number of slots and threads, or the number that OpenVINO suggests and 4 threads. `Time alone` is the time for a detection while nothing else is waiting. It takes about one minute, and a bit longer on slow devices.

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
motion:
  method: mog2
  threshold: 12
  frame_alpha: 0.01
  frame_height: 300
  contour_area: 10
  improve_contrast: false

detect:
  minimum_region: native
  merge_regions: true
  auto_frame_budget: true
  autodetect_resolution: true

detectors:
  ov:
    type: openvino
    device: GPU
    slots: 0
    cpu_threads: 4
    prioritize_regions: true

ffmpeg:
  output_args:
    record: preset-record-generic-audio-copy-smooth

ui:
  inference_threshold:
    warning: 75
    error: 150
```
