#!/bin/sh

set -xe

. /opt/intel/oneapi/setvars.sh >/dev/null

[ -d build ] || cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release

cmake --build build && ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build/gnn_sycl
