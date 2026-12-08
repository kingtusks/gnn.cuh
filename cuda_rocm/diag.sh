#!/bin/sh

set -e

cmake --build build
nsys profile -o report1 --force-overwrite true ./build/gnn

nsys stats --report cuda_gpu_kern_sum report1.nsys-rep | head -30
nsys stats --report cuda_api_sum report1.nsys-rep | head -20
