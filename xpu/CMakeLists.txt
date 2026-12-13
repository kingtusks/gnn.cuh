cmake_minimum_required(VERSION 3.24)
project(gnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MKL CONFIG REQUIRED)

add_executable(gnn
    src/gtensor.cpp
    src/gtensor.h
    src/gnn.cpp
    src/gnn.h
    src/main.cpp
    src/tests/tests.cu
    src/tests/tests.cuh
    ../datasets/mnist/mnist.cpp
    ../datasets/mnist/mnist.h
    ../datasets/cifar_x/cifar_x.cpp
    ../datasets/cifar_x/cifar_x.h
)

target_compile_options(gnn PRIVATE -fsycl -Wall)
target_link_options(gnn PRIVATE -fsycl)
target_link_libraries(gnn PRIVATE MKL::MKL_SYCL)
