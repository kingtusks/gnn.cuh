cmake_minimum_required(VERSION 3.24)
project(gnn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(gnn_lib STATIC
    src/gnn/gtensor.cu
    src/gnn/gtensor.cuh
    src/gnn/gnn.cu
    src/gnn/gnn.cuh
    src/gnn/helpers/gerror.h
)
add_library(gnn::gnn ALIAS gnn_lib)

set_target_properties(gnn_lib PROPERTIES
    OUTPUT_NAME gnn
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_include_directories(gnn_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(gnn_lib PUBLIC CUDA::cublas)
target_compile_options(gnn_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xcompiler -Wall>
)

add_executable(gnn
    src/main.cu
    src/tests/tests.cu
    src/tests/tests.cuh
    ../datasets/mnist/mnist.cpp
    ../datasets/mnist/mnist.h
    ../datasets/cifar_x/cifar_x.cpp
    ../datasets/cifar_x/cifar_x.h
)
target_link_libraries(gnn PRIVATE gnn::gnn)
set_target_properties(gnn PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(gnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xcompiler -Wall>
)

enable_testing()

add_executable(gnn_checks src/tests/checks.cu src/tests/blocks.cuh)
target_link_libraries(gnn_checks PRIVATE gnn::gnn)
set_target_properties(gnn_checks PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME gnn_checks COMMAND gnn_checks)
