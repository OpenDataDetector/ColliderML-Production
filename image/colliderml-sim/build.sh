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
# The builder stage recompiles the ACTS EDM4hep plugin library with acts_edm4hep/acts_edm4hep_covariance_order.patch.
# It needs the ACTS source of the base image's ACTS (murnanedaniel/acts 5c4c1b58) and the spack compiler wrapper
# 1.1.0; both are downloaded here and checked by sha256. The rebuilt library must have PLUGIN_SHA256.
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
PATCH_SHA256=6b20fba139b96c65f6456dda9d502e0da1d58b897ccb077d2e9dbb1130d711c2
PLUGIN_SHA256=4955986d6b53c4e5a48d76469ab1d42da59eb0a1af9b7e15859a0b40cb9bc3e8
ACTS_COMMIT=5c4c1b583ed6e7bf6f7e734a2001fde673ae8b48
ACTS_URL=https://github.com/murnanedaniel/acts/archive/${ACTS_COMMIT}.tar.gz
ACTS_TGZ_SHA256=f62ce1d9e2057673dbeeb93cfc6bac1bf3baf8fe9030d1b9b2c30c98413a0cdb
CW_URL=https://github.com/spack/compiler-wrapper/releases/download/v1.1.0/compiler-wrapper-1.1.0.tar.gz
CW_SHA256=a07b35081d14b0729090bc1e5790a5dda2d5b997e064c62da39a1224ee249b2a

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
echo "$PATCH_SHA256  $here/acts_edm4hep/acts_edm4hep_covariance_order.patch" | sha256sum --check --quiet --strict

context="$(mktemp -d "${TMPDIR:-/tmp}/sim-image-context.XXXXXX")"
trap 'rm -rf "$context"' EXIT
mkdir "$context/lib"
install -m 755 "$lib" "$context/lib/colliderml_vertex_links.cpython-313-x86_64-linux-gnu.so"
install -m 660 "$src" "$context/VertexTrackLinkWriter.cpp"
mkdir "$context/acts_edm4hep"
install -m 644 "$here/acts_edm4hep/build_plugin.sh" "$here/acts_edm4hep/acts_edm4hep_covariance_order.patch" "$context/acts_edm4hep/"
curl -fsSL -o "$context/acts_edm4hep/acts-${ACTS_COMMIT}.tar.gz" "$ACTS_URL"
curl -fsSL -o "$context/acts_edm4hep/compiler-wrapper-1.1.0.tar.gz" "$CW_URL"
echo "$ACTS_TGZ_SHA256  $context/acts_edm4hep/acts-${ACTS_COMMIT}.tar.gz" | sha256sum --check --quiet --strict
echo "$CW_SHA256  $context/acts_edm4hep/compiler-wrapper-1.1.0.tar.gz" | sha256sum --check --quiet --strict

"$engine" build \
  --network none \
  --file "$here/Containerfile" \
  --tag "$image" \
  --build-arg SIM_VERSION="$version" \
  --build-arg CREATED="$created" \
  --build-arg REVISION="$revision" \
  "$context"

echo "built $image"
got="$("$engine" run --rm --entrypoint /usr/bin/sha256sum "$image" \
  /spack/opt/spack/linux-x86_64/acts-44.99.99-colliderml-arrow-lnywcfu62aua4tljvjsnhvlqfdard7od/lib/libActsPluginEDM4hep.so | cut -d' ' -f1)"
[ "$got" = "$PLUGIN_SHA256" ] || { echo "libActsPluginEDM4hep.so sha256 $got, expected $PLUGIN_SHA256"; exit 1; }
"$engine" image inspect --format 'image id: {{.Id}}' "$image"
