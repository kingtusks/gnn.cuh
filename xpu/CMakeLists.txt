cmake_minimum_required(VERSION 3.24)
project(gnn_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(gnn_sycl
    src/gtensor.cpp
    src/gtensor.h
    src/gnn.cpp
    src/gnn.h
    src/main.cpp
    ../datasets/mnist/mnist.cpp
    ../datasets/mnist/mnist.h
    ../datasets/cifar_x/cifar_x.cpp
    ../datasets/cifar_x/cifar_x.h
)

target_compile_options(gnn_sycl PRIVATE -fsycl -Wall)
target_link_options(gnn_sycl PRIVATE -fsycl)

target_compile_options(gnn_sycl PRIVATE -ffast-math)

target_compile_options(gnn_sycl PRIVATE -qmkl)
target_link_options(gnn_sycl PRIVATE -qmkl)
