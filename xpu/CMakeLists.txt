cmake_minimum_required(VERSION 3.24)
project(gnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(gnn
    src/gtensor.cpp
    src/gtensor.h
    src/gnn.cpp
    src/gnn.h
    src/main.cpp
)

target_compile_options(gnn PRIVATE -fsycl -Wall)
target_link_options(gnn PRIVATE -fsycl)
