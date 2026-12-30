cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gnn VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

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
    EXPORT_NAME gnn
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_include_directories(gnn_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(gnn_lib PUBLIC CUDA::cublas)
target_compile_options(gnn_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xcompiler -Wall>
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS gnn_lib EXPORT gnnTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY src/gnn/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gnn
    FILES_MATCHING PATTERN "*.cuh" PATTERN "*.h")
install(EXPORT gnnTargets NAMESPACE gnn:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gnn)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/gnnConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
install(FILES cmake/gnnConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/gnnConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gnn)

if(PROJECT_IS_TOP_LEVEL)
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
endif()
