#!/bin/bash

set -e

. /opt/intel/oneapi/setvars.sh --force >/dev/null || true

export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}

[ -f build/CMakeCache.txt ] || cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release

set -x
cmake --build build && ./build/gnn
