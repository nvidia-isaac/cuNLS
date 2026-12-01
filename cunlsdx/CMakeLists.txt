# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# cuNLSDx: header-only device functions for nonlinear least squares (Dx style).
#
# Standalone:   cmake -S cunlsdx -B build && cmake --build build && ctest --test-dir build
# Subproject:   add_subdirectory(cunlsdx)            -> target cunlsdx::cunlsdx
# Installed:    find_package(cunlsdx REQUIRED)       -> target cunlsdx::cunlsdx

cmake_minimum_required(VERSION 3.22)

# /usr/local/cuda/bin is often not on PATH (the same rule as cuNLS).
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()

project(cunlsdx VERSION 0.1.0 LANGUAGES CXX)

# Top level: also build the tests and examples (they need CUDA); as a subproject: only the
# target, unless the parent asks.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(_cunlsdx_top_level ON)
else()
  set(_cunlsdx_top_level OFF)
endif()
option(CUNLSDX_BUILD_TESTS "Build the cuNLSDx tests" ${_cunlsdx_top_level})
option(CUNLSDX_BUILD_EXAMPLES "Build the cuNLSDx examples" ${_cunlsdx_top_level})
option(CUNLSDX_BUILD_BENCHMARKS "Build the cuNLSDx benchmarks" ${_cunlsdx_top_level})
option(CUNLSDX_INSTALL "Install the cuNLSDx headers and CMake package" ON)

find_package(CUDAToolkit REQUIRED)

add_library(cunlsdx INTERFACE)
add_library(cunlsdx::cunlsdx ALIAS cunlsdx)
target_include_directories(cunlsdx INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(cunlsdx INTERFACE cxx_std_17 cuda_std_17)
target_link_libraries(cunlsdx INTERFACE CUDA::cudart)

if(CUNLSDX_BUILD_TESTS OR CUNLSDX_BUILD_EXAMPLES OR CUNLSDX_BUILD_BENCHMARKS)
  enable_language(CUDA)
  # A caller's choice wins; CMake's own default (52) is too old for the kernels.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      # `native` needs CMake 3.24: every architecture all supported toolkits know (PTX of each
      # runs on newer GPUs).
      set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
    endif()
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(CUNLSDX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(CUNLSDX_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(CUNLSDX_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(CUNLSDX_INSTALL)
  include(CMakePackageConfigHelpers)
  install(DIRECTORY include/cunlsdx DESTINATION include)
  install(TARGETS cunlsdx EXPORT cunlsdxTargets)
  install(EXPORT cunlsdxTargets
    FILE cunlsdxTargets.cmake
    NAMESPACE cunlsdx::
    DESTINATION lib/cmake/cunlsdx
  )
  configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/cunlsdxConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/cunlsdxConfig.cmake"
    INSTALL_DESTINATION lib/cmake/cunlsdx
  )
  write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/cunlsdxConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion
  )
  install(FILES
    "${PROJECT_BINARY_DIR}/cunlsdxConfig.cmake"
    "${PROJECT_BINARY_DIR}/cunlsdxConfigVersion.cmake"
    DESTINATION lib/cmake/cunlsdx
  )
endif()
