#!/bin/bash
# Build the Gaudi plugin TracksFromFile inside the reco image, against its own k4FWCore, EDM4hep and podio:
#   build_k4_plugin.sh <install prefix>
set -eo pipefail
OUT=${1:?install prefix}
SRC=$(cd "$(dirname "$0")" && pwd)/ColliderMLEventIO
source /opt/key4hep-shim.sh; source /opt/pandora-stack/install/setup_stack.sh
B=$(mktemp -d)
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$OUT"
cmake --build "$B" -j 4 && cmake --install "$B"
