#!/bin/bash
# Build the ColliderML simulation and tracking image.
#
#   ./build.sh LIB [VERSION]      VERSION defaults to today's date (YYYYMMDD)
#
# LIB is colliderml_vertex_links.cpython-313-x86_64-linux-gnu.so, compiled from
# ../vertex_track_links/VertexTrackLinkWriter.cpp inside the base image by
# ../vertex_track_links/build.sh. The published image holds the build with the sha256 below;
# the same file can be copied out of the published image (ACTS python directory).
#
# Environment:
#   CONTAINER_ENGINE   podman (default) or docker. Not podman-hpc: its build adds
#                      ENV PODMANHPC_MODULES_DIR and a hook annotation to the image. At NERSC use
#                      ../colliderml-reco/nersc/podman-plain.
#   IMAGE_NAME         local image name (default: colliderml/sim)
#   REVISION           commit for the revision label (default: HEAD of this checkout)
#   CREATED            RFC 3339 time for the created label (default: now, UTC)
set -euo pipefail

LIB_SHA256=950110ac204e4179d79fb98b0c806cacea27c3568a8403e78dfa83c5e5ac5ab3
SRC_SHA256=da54e9c11d808c75683b3bcf8aa48ff7cbe7cbcac6899ce2505db613c992a8e0

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lib="${1:?usage: build.sh LIB [VERSION]}"
version="${2:-$(date +%Y%m%d)}"
engine="${CONTAINER_ENGINE:-podman}"
image="${IMAGE_NAME:-colliderml/sim}:${version}"
revision="${REVISION:-$(git -C "$here" rev-parse HEAD)}"
created="${CREATED:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
src="$here/../vertex_track_links/VertexTrackLinkWriter.cpp"

echo "$LIB_SHA256  $lib" | sha256sum --check --quiet --strict
echo "$SRC_SHA256  $src" | sha256sum --check --quiet --strict

context="$(mktemp -d "${TMPDIR:-/tmp}/sim-image-context.XXXXXX")"
trap 'rm -rf "$context"' EXIT
mkdir "$context/lib"
install -m 755 "$lib" "$context/lib/colliderml_vertex_links.cpython-313-x86_64-linux-gnu.so"
install -m 660 "$src" "$context/VertexTrackLinkWriter.cpp"

"$engine" build \
  --file "$here/Containerfile" \
  --tag "$image" \
  --build-arg SIM_VERSION="$version" \
  --build-arg CREATED="$created" \
  --build-arg REVISION="$revision" \
  "$context"

echo "built $image"
"$engine" image inspect --format 'image id: {{.Id}}' "$image"
