#!/bin/bash

set -e

. /opt/intel/oneapi/setvars.sh >/dev/null

[ -d build ] || cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release

set -x
cmake --build build && ./build/gnn
