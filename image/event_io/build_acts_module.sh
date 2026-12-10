#!/bin/bash
# Build colliderml_event_tracks (the ACTS sequencer writer) inside the sim image, against its own ACTS and podio:
#   build_acts_module.sh <outdir>
set -euo pipefail
OUT=${1:?output dir}; mkdir -p "$OUT"
SRC=$(cd "$(dirname "$0")" && pwd)/EventTracksWriter.cpp
SP=/spack/opt/spack/linux-x86_64
A=$(ls -d $SP/acts-44.99.99-colliderml-arrow-*)
P=$(ls -d $SP/podio-1.4.1-*)
PL=$P/lib; [ -e "$P/lib64/libpodio.so" ] && PL=$P/lib64
INC=""
for d in $SP/*/include; do INC="$INC -isystem $d"; done
INC="$INC -isystem $(ls -d $SP/root-6.38.00-*)/include/root"
g++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -I$A/include -I$P/include \
    -I$(ls -d $SP/py-pybind11-3.0.0-*)/include -I$(ls -d $SP/python-3.13.13-*)/include/python3.13 \
    -isystem $(ls -d $SP/eigen-3.4.0-*)/include/eigen3 -isystem $(ls -d $SP/boost-1.88.0-*)/include $INC \
    "$SRC" -o "$OUT/colliderml_event_tracks.cpython-313-x86_64-linux-gnu.so" \
    -L$A/lib64 -L$A/lib -lActsExamplesFramework -lActsCore -L$PL -lpodio -lpodioRootIO \
    -Wl,-rpath,$A/lib64 -Wl,-rpath,$A/lib -Wl,-rpath,$PL
echo "built $OUT/colliderml_event_tracks.cpython-313-x86_64-linux-gnu.so"
