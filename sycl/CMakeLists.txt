cmake_minimum_required(VERSION 3.24)
project(gnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MKL CONFIG REQUIRED)

add_library(gnn_lib STATIC
    src/gnn/gtensor.cpp
    src/gnn/gtensor.h
    src/gnn/gnn.cpp
    src/gnn/gnn.h
    src/gnn/helpers/gerror.h
)
add_library(gnn::gnn ALIAS gnn_lib)

set_target_properties(gnn_lib PROPERTIES OUTPUT_NAME gnn)
target_include_directories(gnn_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(gnn_lib PUBLIC -fsycl)
target_compile_options(gnn_lib PRIVATE -Wall)
target_link_options(gnn_lib PUBLIC -fsycl)
target_link_libraries(gnn_lib PUBLIC MKL::MKL_SYCL)

if(PROJECT_IS_TOP_LEVEL)
    add_executable(gnn
        src/main.cpp
        src/tests/tests.cpp
        src/tests/tests.h
        ../datasets/mnist/mnist.cpp
        ../datasets/mnist/mnist.h
        ../datasets/cifar_x/cifar_x.cpp
        ../datasets/cifar_x/cifar_x.h
    )
    target_compile_options(gnn PRIVATE -Wall)
    target_link_libraries(gnn PRIVATE gnn::gnn)

    enable_testing()
    add_executable(gnn_checks src/tests/checks.cpp src/tests/blocks.h)
    target_link_libraries(gnn_checks PRIVATE gnn::gnn)
    add_test(NAME gnn_checks COMMAND gnn_checks)
    set_tests_properties(gnn_checks PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:gpu")
endif()
