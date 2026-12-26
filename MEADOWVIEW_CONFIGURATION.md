# Meadow-View Configuration Reference

All meadow-view options are **opt-in**. With none of them set, behavior matches stock Frigate v0.18.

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
