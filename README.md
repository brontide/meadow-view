> **This is an unofficial fork of Frigate NVR. It is not affiliated with, endorsed by, or associated with Frigate, Inc. in any way. "Frigate" and the Frigate logo are trademarks of Frigate, Inc.**

<p align="center">
  <img alt="Meadow-View logo" width="128" src="web/public/images/apple-touch-icon.png">
</p>

# Meadow-View: Detection Pipeline Enhancements for Frigate

Meadow-View is a patchset on top of Frigate NVR v0.18. All new options are opt-in and the defaults match stock Frigate, except that the [Hailo and MemryX runtimes](#hailo-and-memryx-runtimes) have to be added when building. See [MEADOWVIEW_CONFIGURATION.md](MEADOWVIEW_CONFIGURATION.md) for the full configuration reference.

## Why Don't You Submit PRs?

The most substantial changes have been explicitly rejected by the upstream maintainers. Selectable motion detectors ([#17049](https://github.com/blakeblackshear/frigate/pull/17049)) and adjustable detector speed warnings ([#22407](https://github.com/blakeblackshear/frigate/pull/22407)) were both declined because upstream does not want more user-configurable options. That is their call to make, so those features live here instead.

Please do not report problems with a Meadow-View build to the Frigate project. Reproduce them on a stock Frigate image first. Meadow-View builds have `-mv-` in the version, for example `0.18.4-mv-bdafb98c9`.

## Background-Subtractor Motion Detection (MOG2 & KNN)

Two alternative motion detectors learn what the background looks like over time, which suppresses shadows, wind-blown foliage, and other persistent noise before regions reach the object detector.

- **MOG2**: a good general-purpose choice, especially for outdoor scenes.
- **KNN**: uses more CPU but adapts better to rippling water, flickering monitors, or complex indoor lighting. Best used for individual cameras where MOG2 struggles.

```yaml
motion:
  method: mog2 # or knn
  frame_height: 300
```

Tune `threshold` and `contour_area` after reviewing both daytime and nighttime footage.

## Native Resolution Detection Regions

Stock Frigate sends many small regions to the object detector and enlarges them to the model size, which also enlarges noise. These options group motion and tracked objects into as few regions as possible and send them at their original resolution. A region is only scaled down when a single object does not fit.

```yaml
detect:
  minimum_region: native
  merge_regions: true
```

## Automatic Frame Budget

When there is more motion than the object detector can handle, for example trees in a storm, stock Frigate skips whole frames. This option keeps processing the frames, runs the most important regions first, and defers the others to the next frames. It also keeps up to 2 seconds of frames that arrive at once after a camera stream stalled, so that moving objects are not split into several. It adapts to the speed of the detector, and deferred regions are reported in the system metrics, the stats API, Prometheus, and the log.

```yaml
detect:
  auto_frame_budget: true
```

## Saved Detect Resolution

Without a configured detect resolution, stock Frigate reads it from every camera at every start, and uses 1280x720 without a warning if that fails. With this option, it is saved in the config with a comment once it was read successfully:

```yaml
detect:
  autodetect_resolution: true
```

## Detection Slots

Stock Frigate runs one detection at a time in each OpenVINO detector. With this option, one detector runs several at the same time, which is faster than configuring several detectors and needs less memory. If the GPU is busy, the CPU can help.

```yaml
detectors:
  ov:
    type: openvino
    device: GPU
    slots: 0 # chosen by OpenVINO
    cpu_threads: 4 # optional
```

## Region Priority

Stock Frigate runs detections in the order in which the cameras ask for them. With this option, the detector picks the most important region of all cameras instead, so a person on one camera goes before moving trees on the others. A single busy camera can also use all detection slots. It needs a single OpenVINO detector and `auto_frame_budget`.

```yaml
detectors:
  ov:
    type: openvino
    device: GPU
    slots: 0
    prioritize_regions: true
```

## Detector Benchmark

Running several copies of a detector on one GPU helps up to a point, after that they only take turns and use more memory. This command measures it with your model, hardware, and camera images, and recommends how many to configure:

```bash
docker exec frigate python3 -m frigate.detector_benchmark_mw
```

## Smooth Recording Playback

Some cameras send frames with uneven timestamps, which makes recordings stutter in the browser. The `-smooth` record presets even them out without re-encoding. They learn the frame rate of each camera, so there is nothing to tune.

```yaml
ffmpeg:
  output_args:
    record: preset-record-generic-audio-copy-smooth
```

## Detector Speed Warnings

The inference times at which the UI reports a detector as slow or very slow can be changed, for hardware that is slower than stock Frigate expects but still keeps up.

```yaml
ui:
  inference_threshold:
    warning: 75
    error: 150
```

## Hailo and MemryX Runtimes

The runtimes of the Hailo and MemryX detectors are left out of the image for now. This follows v0.19, which does not include them either and installs them when Frigate starts with one of these detectors. This patchset does not have that installer, so they have to be added when building the image:

```bash
make local-runtimes                       # both
make local-runtimes EXTRA_RUNTIMES=hailo  # only one: hailo or memryx
```

This is the one place where the defaults differ from stock Frigate v0.18. Without the runtime, these detectors do not start, and the log shows how to add it. All other detectors work as before. Both runtimes need old versions of Python packages (NumPy below 2, for example), which held back updates for everyone.

When rebasing onto v0.19, drop this change and use upstream's installer.

## Miscellaneous Fixes

These fixes are backported from Frigate's `dev` branch, so they can be dropped when rebasing onto v0.19. They need no configuration.

- **Live view**: the MSE player reconnects after a decode error instead of freezing ([5cbfe3be2](https://github.com/blakeblackshear/frigate/commit/5cbfe3be2)).
- **Stalled cameras**: ffmpeg is stopped without loading raw frames into memory or competing with the capture thread ([15da89e56](https://github.com/blakeblackshear/frigate/commit/15da89e56), [5d3b955bc](https://github.com/blakeblackshear/frigate/commit/5d3b955bc)).
- **Clip downloads**: recordings that cause many ffmpeg warnings no longer hang the download ([a16ca285f](https://github.com/blakeblackshear/frigate/commit/a16ca285f)).
- **Detector restarts**: a detector that recovers while it is being restarted is no longer killed ([8cd36416e](https://github.com/blakeblackshear/frigate/commit/8cd36416e)).
- **CPU usage**: camera tracking, birdseye, previews, and enrichments run OpenCV on one thread, which uses less CPU for small frames (parts of [bc06b8c75](https://github.com/blakeblackshear/frigate/commit/bc06b8c75) and [b79e04397](https://github.com/blakeblackshear/frigate/commit/b79e04397)).
- **Frame capture**: frames stay mapped in shared memory instead of being reopened for every frame, which uses about 40% less CPU in the capture processes with 4K detect streams (part of [ff9eb8f18](https://github.com/blakeblackshear/frigate/commit/ff9eb8f18)).
- **Custom classification**: frames are skipped for cameras without an enabled state model ([ed183877e](https://github.com/blakeblackshear/frigate/commit/ed183877e)).
- **Tracking details**: seeking stays correct while the annotation offset is adjusted ([fba967c74](https://github.com/blakeblackshear/frigate/commit/fba967c74)).
- **Recordings API**: the default range is the last hour before the request, not before Frigate started ([9416e74ae](https://github.com/blakeblackshear/frigate/commit/9416e74ae)).
- **Unavailable recordings API**: a request without a time range covers the last hour instead of failing (part of [410038373](https://github.com/blakeblackshear/frigate/commit/410038373)).
- **Clips and thumbnails**: files that are rewritten under the same name are no longer cut off or outdated because of a stale nginx cache ([8263f13d1](https://github.com/blakeblackshear/frigate/commit/8263f13d1), [46a34e66e](https://github.com/blakeblackshear/frigate/commit/46a34e66e)).
- **Recording access**: recordings are no longer served from an nginx cache that skipped the check whether the user can access the camera ([2573dcebe](https://github.com/blakeblackshear/frigate/commit/2573dcebe)).
- **Compression**: API responses, scripts, and styles are compressed again, which loads the UI faster on slow connections ([cc1f840ac](https://github.com/blakeblackshear/frigate/commit/cc1f840ac)).
- **Object tracker**: the state of objects that are no longer tracked is freed (part of [b15caecfc](https://github.com/blakeblackshear/frigate/commit/b15caecfc)).
- **ffmpeg logs**: output that is not valid UTF-8 no longer stops the log reader (part of [c18ad46ee](https://github.com/blakeblackshear/frigate/commit/c18ad46ee)).

Two more fixes are not backports:

- The review timeline does not leave a resize observer behind each time it updates. `dev` no longer needs this either.
- Camera images for dashboards are encoded in a thread, so they do not hold up other API requests. This was [discussed upstream](https://github.com/blakeblackshear/frigate/discussions/25111), so check if `dev` has its own version when rebasing.

## Updated Dependencies

These are newer than the versions in v0.18.4, mostly for security fixes. When rebasing, take upstream's version if it is newer.

- **nginx** 1.30.9 with the VOD module 1.11.4, and **go2rtc** 1.11.0
- **SQLite** 3.54.1, which also fixes a rare database corruption
- **OpenVINO** 2026.4 and **ONNX Runtime** 1.32. The MemryX installer no longer replaces ONNX Runtime with 1.18
- **Python**: FastAPI 0.136, Starlette 1.11, aiohttp 3.14, cryptography 51.0, joserfc 1.8, python-multipart 0.0.37, requests 2.34. FastAPI 0.137 and later need code changes from v0.19
- Unused pins of old HailoRT dependencies are removed, like in v0.19
- **Web UI**: compatible updates in `web/package-lock.json` only

---

# Frigate NVR™ - Realtime Object Detection for IP Cameras

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/language-badge.svg" alt="Translation status" />
</a>

\[English\] | [简体中文](https://github.com/blakeblackshear/frigate/blob/dev/README_CN.md)

A complete and local NVR designed for [Home Assistant](https://www.home-assistant.io) with AI object detection. Uses OpenCV and Tensorflow to perform realtime object detection locally for IP cameras.

Use of a GPU or AI accelerator is highly recommended. AI accelerators will outperform even the best CPUs with very little overhead. See Frigate's supported [object detectors](https://docs.frigate.video/configuration/object_detectors/).

- Tight integration with Home Assistant via a [custom component](https://github.com/blakeblackshear/frigate-hass-integration)
- Designed to minimize resource use and maximize performance by only looking for objects when and where it is necessary
- Leverages multiprocessing heavily with an emphasis on realtime over processing every frame
- Uses a very low overhead motion detection to determine where to run object detection
- Object detection with TensorFlow runs in separate processes for maximum FPS
- Communicates over MQTT for easy integration into other systems
- Records video with retention settings based on detected objects
- 24/7 recording
- Re-streaming via RTSP to reduce the number of connections to your camera
- WebRTC & MSE support for low-latency live view

## Documentation

View the documentation at https://docs.frigate.video

## Donations

If you would like to make a donation to support development, please use [Github Sponsors](https://github.com/sponsors/blakeblackshear).

## License

This project is licensed under the **MIT License**.

- **Code:** The source code, configuration files, and documentation in this repository are available under the [MIT License](LICENSE). You are free to use, modify, and distribute the code as long as you include the original copyright notice.
- **Trademarks:** The "Frigate" name, the "Frigate NVR" brand, and the Frigate logo are **trademarks of Frigate, Inc.** and are **not** covered by the MIT License.

Please see our [Trademark Policy](TRADEMARK.md) for details on acceptable use of our brand assets.

## Screenshots

### Live dashboard

<div>
<img width="800" alt="Live dashboard" src="https://github.com/blakeblackshear/frigate/assets/569905/5e713cb9-9db5-41dc-947a-6937c3bc376e">
</div>

### Streamlined review workflow

<div>
<img width="800" alt="Streamlined review workflow" src="https://github.com/blakeblackshear/frigate/assets/569905/6fed96e8-3b18-40e5-9ddc-31e6f3c9f2ff">
</div>

### Multi-camera scrubbing

<div>
<img width="800" alt="Multi-camera scrubbing" src="https://github.com/blakeblackshear/frigate/assets/569905/d6788a15-0eeb-4427-a8d4-80b93cae3d74">
</div>

### Built-in mask and zone editor

<div>
<img width="800" alt="Built-in mask and zone editor" src="https://github.com/blakeblackshear/frigate/assets/569905/d7885fc3-bfe6-452f-b7d0-d957cb3e31f5">
</div>

## Translations

We use [Weblate](https://hosted.weblate.org/projects/frigate-nvr/) to support language translations. Contributions are always welcome.

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/multi-auto.svg" alt="Translation status" />
</a>

---

**Copyright © 2026 Frigate, Inc.**
