# Mark builds of this patchset, e.g. 0.18.4-mv-c90d6382b, with "-dirty" appended when
# tracked files have uncommitted changes. The Frigate version has to stay in front:
# the Home Assistant integration reads everything before the first dash as the version.
COMMIT_HASH := mv-$(shell git describe --always --dirty --exclude '*')

# Like "local", but with the detector runtimes that are not part of the image by default
EXTRA_RUNTIMES ?= hailo memryx
local-runtimes: version
	docker buildx build --target=frigate --file docker/main/Dockerfile . \
		--build-arg EXTRA_RUNTIMES="$(EXTRA_RUNTIMES)" \
		--tag frigate:latest \
		--load
