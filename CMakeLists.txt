cmake_minimum_required(VERSION 3.22)

# DOWNLOAD_EXTRACT_TIMESTAMP was added in CMake 3.24. Keep FetchContent declarations
# compatible with 3.22 and select the preferred extraction-time behavior when the policy exists.
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# /usr/local/cuda/bin is often not on PATH, and distro packages such as Ubuntu's
# nvidia-cuda-toolkit install an older nvcc in /usr/bin that PATH lookup would find
# first. Prefer the standard toolkit location unless the caller chose a compiler.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
# Native code for every GPU generation the toolkit supports (no PTX JIT at load time).
include(cmake/CudaArchitectures.cmake)

project(cunls VERSION 0.4.5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(BUILD_TESTING "Build the GoogleTest suite (nls_tests)" OFF)
option(BUILD_SHARED_LIBS "Build shared library (OFF for static)" ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
include(cmake/AddSpdlog.cmake)
include(cmake/AddCUDSS.cmake)
include(cmake/BundleStaticDeps.cmake)

add_spdlog()

# With CUNLS_ENABLE_CUDSS=OFF the cuDSS archive is not downloaded, the cuDSS
# backend is not compiled, and SparseLinearSolverType::cuDSS throws at solver
# creation. The other solvers are unaffected.
option(CUNLS_ENABLE_CUDSS "Build the cuDSS sparse direct solver backend" ON)

if(CUNLS_ENABLE_CUDSS)
  # cuDSS is fetched as a prebuilt archive purely for its headers; cunls loads
  # libcudss.so at runtime via dlopen() (see cunls/common/cudss_dynamic.h), so
  # cuDSS is an OPTIONAL runtime dependency and its binaries are never linked
  # into or bundled with cunls. Default to 0.8.0.10; 0.7.1.4 is still supported
  # via -DCUDSS_VERSION=0.7.1.4. CUDSS_LIB_DIR (set by add_cudss) points at the
  # downloaded libcudss.so/.a for packaging cuDSS as a standalone artifact.
  set(CUDSS_VERSION "0.8.0.10" CACHE STRING "cuDSS version to download")
  set(CUDSS_PLATFORM "auto" CACHE STRING "cuDSS redistribution platform")
  set_property(CACHE CUDSS_PLATFORM PROPERTY STRINGS auto linux-x86_64 linux-aarch64 linux-sbsa)
  add_cudss(VERSION "${CUDSS_VERSION}" PLATFORM "${CUDSS_PLATFORM}")
endif()

set(CUNLS_LIBS spdlog::spdlog CUDA::cusparse CUDA::cublas CUDA::cusolver ${CMAKE_DL_LIBS})

option(ENABLE_PROFILING "Enable profiling" OFF)
if(ENABLE_PROFILING)
  FetchContent_Declare(
    nvtx
    URL https://github.com/NVIDIA/NVTX/archive/refs/tags/v3.3.0.zip
  )
  FetchContent_MakeAvailable(nvtx)

  set(CUNLS_LIBS ${CUNLS_LIBS} nvtx3-cpp)
endif()

include_directories(
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/cccl
  ${PROJECT_SOURCE_DIR})

# cuNLSDx: the device functions cuNLS's kernels are built on (header-only, device code only; its
# own CMake project, which also builds standalone). Every cuNLS target can include its headers
# (the kernels do; no public cuNLS header does). Installed next to cuNLS unless only the Python
# wheel is built. The installed cunlsConfig.cmake finds cuNLSDx next to it, so the C++ install
# always includes it.
if(BUILD_PYTHON_BINDINGS)
  set(CUNLSDX_INSTALL OFF)
else()
  set(CUNLSDX_INSTALL ON)
endif()
add_subdirectory(cunlsdx)
link_libraries(cunlsdx::cunlsdx)
# Every pointer cuNLS hands to cuNLSDx is global memory: read-only loads skip the address-space
# test (see LoadReadOnly in cunlsdx/core/memory.cuh).
add_compile_definitions(CUNLSDX_INPUTS_IN_GLOBAL_MEMORY)

# Add submodules
add_subdirectory(cunls)

# Build library from object libraries (SHARED or STATIC per BUILD_SHARED_LIBS)
add_library(cunls
  $<TARGET_OBJECTS:cunls_common>
  $<TARGET_OBJECTS:cunls_factor>
  $<TARGET_OBJECTS:cunls_linear_solver>
  $<TARGET_OBJECTS:cunls_math>
  $<TARGET_OBJECTS:cunls_minimizer>
  $<TARGET_OBJECTS:cunls_state>
  $<TARGET_OBJECTS:cunls_robustifier>
)

target_include_directories(cunls
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

# Public cuNLS headers include CCCL/libcudacxx headers such as <cuda/std/array>.
# Some CUDA Toolkit layouts place them under a nested cccl include directory,
# so propagate that path to build-tree consumers when it exists.
foreach(_cunls_cuda_include_dir IN LISTS CUDAToolkit_INCLUDE_DIRS)
  if(EXISTS "${_cunls_cuda_include_dir}/cccl")
    target_include_directories(cunls
      PUBLIC $<BUILD_INTERFACE:${_cunls_cuda_include_dir}/cccl>
    )
  endif()
endforeach()

add_library(cunls::cunls ALIAS cunls)

target_link_libraries(cunls
  PUBLIC CUDA::cudart cunlsdx::cunlsdx
  PRIVATE ${CUNLS_LIBS}
)

# Static archives bundle spdlog (see bundle_static_dependencies below). cuDSS
# is never bundled or linked — it is loaded at runtime via dlopen(), so it
# carries no compile-time or link-time footprint in libcunls at all.
# CMake would otherwise propagate PRIVATE deps like spdlog on
# INTERFACE_LINK_LIBRARIES, forcing consumers to find that target and link it
# again — duplicate symbols and unnecessary dependencies. Only CUDA toolkit
# libs (and CMAKE_DL_LIBS, needed by cunls's own dlopen() calls) stay external.
if(NOT BUILD_SHARED_LIBS)
  if(ENABLE_PROFILING)
    set_property(TARGET cunls PROPERTY INTERFACE_LINK_LIBRARIES
      CUDA::cudart
      cunlsdx::cunlsdx
      $<LINK_ONLY:CUDA::cusparse>
      $<LINK_ONLY:CUDA::cublas>
      $<LINK_ONLY:CUDA::cusolver>
      $<LINK_ONLY:nvtx3-cpp>
      $<LINK_ONLY:${CMAKE_DL_LIBS}>
    )
  else()
    set_property(TARGET cunls PROPERTY INTERFACE_LINK_LIBRARIES
      CUDA::cudart
      cunlsdx::cunlsdx
      $<LINK_ONLY:CUDA::cusparse>
      $<LINK_ONLY:CUDA::cublas>
      $<LINK_ONLY:CUDA::cusolver>
      $<LINK_ONLY:${CMAKE_DL_LIBS}>
    )
  endif()
endif()

if(BUILD_SHARED_LIBS)
  # Before 1.0 any release may change the ABI: the SONAME carries the full
  # version, so a program built against another release does not load this one.
  set_target_properties(cunls PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      VERSION ${PROJECT_VERSION}
      SOVERSION ${PROJECT_VERSION})
else()
  set_target_properties(cunls PROPERTIES
      ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  bundle_static_dependencies(cunls spdlog::spdlog)
endif()

# C++ library install targets (skipped when only building Python wheel)
if(NOT BUILD_PYTHON_BINDINGS)
  install(DIRECTORY cunls/
    DESTINATION include/cunls
    FILES_MATCHING PATTERN "*.h"
  )
  install(TARGETS cunls
    EXPORT cunlsTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    INCLUDES DESTINATION include
  )

  install(EXPORT cunlsTargets
    FILE cunlsTargets.cmake
    NAMESPACE cunls::
    DESTINATION lib/cmake/cunls
  )

  configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/cunlsConfig.cmake.in"
    "${CMAKE_BINARY_DIR}/cunlsConfig.cmake"
    @ONLY
  )
  install(FILES "${CMAKE_BINARY_DIR}/cunlsConfig.cmake"
    DESTINATION lib/cmake/cunls
  )
endif()

option(CUNLS_BUILD_NUMERIC_DIFF_E2E_PERF_TEST
  "Build the numeric-diff end-to-end Minimize() perf sweep (slow: up to 1M-pose/point problems, several minutes)"
  OFF)

if(BUILD_TESTING)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()

  add_executable(
    nls_tests
    tests/utils.cpp
    tests/bsr_expansion.cu
    tests/factor_batch_test.cpp
    tests/problem_test.cpp
    tests/termination_test.cpp
    tests/prior_vector_prior_factor_test.cpp
    tests/residual_batch_test.cpp
    tests/loss_function_test.cpp
    tests/state_batch_ops_test.cpp
    tests/sparse_matrix_test.cpp
    tests/block_hessian_assembler_test.cpp
    tests/sparse_linear_solver_test.cpp
    tests/block_sparse_pcg_solver_test.cpp
    tests/motion_factor_batch_test.cpp
    tests/motion_prior_information_test.cpp
    tests/motion_prior_perf_test.cpp
    tests/factor_manifold_facade_test.cpp
    tests/dense_linear_solver_test.cpp
    tests/block_sparse_cholesky_solver_test.cpp
    tests/sparse_cholesky_test.cu
    tests/factor_benchmark_test.cpp
    tests/factor_benchmark_a_test.cpp
    tests/factor_benchmark_b_test.cpp
    tests/factor_benchmark_c_test.cpp
    tests/gauss_newton_test.cpp
    tests/manifold_test.cpp
    tests/lie_math_test.cu
    tests/lie_between_factors_smoke_test.cpp
    tests/registration_factor_batch_test.cpp
    tests/reprojection_factor_batch_test.cpp
    tests/pnp_factor_batch_test.cpp
    tests/decreasing_scale_minimizer_test.cpp
    tests/synthetic_pgo_test.cpp
    tests/synthetic_sba_test.cpp
    tests/schur_system_test.cpp
    tests/stereo_loop_ba_test.cpp
    tests/triple_smooth_factor_batch.cu
    tests/device_vector_test.cpp
    tests/sba_minimizer_test.cpp
    tests/pgo_minimizer_test.cpp
    tests/weighted_factor_batch_test.cpp
    tests/numeric_diff_jacobian_test.cpp
    tests/numeric_diff_minimizer_test.cpp
    tests/numeric_diff_perf_test.cpp
    tests/ransac_test_support.cu
    tests/ransac_minimizer_test.cpp
    tests/ransac_benchmark_test.cpp
    tests/evaluate_items_test.cpp
    tests/evaluate_items_prior_between_test.cpp
    tests/evaluate_items_motion_test.cpp
    tests/evaluate_items_registration_test.cpp
    tests/capacity_test.cpp
    tests/dynamic_problem_test.cpp
    tests/size_check_test.cpp
    tests/lie_jacobian_accuracy_test.cpp
    tests/lie_map_accuracy_test.cpp
    tests/problem_partition_test.cpp
    tests/augmented_lagrangian_minimizer_test.cpp
    tests/projected_bounds_test.cpp
    tests/structure_reuse_test.cpp
    tests/block_tridiagonal_solver_test.cpp
    tests/real_time_test.cpp
    tests/minimizer_benchmark_test.cpp
    tests/dynamics_factor_batch_test.cpp
    tests/se3_dynamics_factor_batch_test.cpp
    tests/lie_kinematics_factor_batch_test.cpp
    tests/quadrotor_factor_batch_test.cpp
    tests/quadruped_factor_batch_test.cpp
    tests/imu_factor_batch_test.cpp
    tests/imu_device_test.cu
    tests/clearance_factor_batch_test.cpp
    tests/articulation_test.cpp
    tests/pose_prior_factor_batch_test.cpp
    tests/reprojection_reference_test.cpp
    tests/augmented_lagrangian_nonlinear_test.cu
  )

  if(CUNLS_BUILD_NUMERIC_DIFF_E2E_PERF_TEST)
    target_compile_definitions(nls_tests PRIVATE CUNLS_NUMERIC_DIFF_E2E_PERF_TEST)
  endif()

  set_target_properties(nls_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )

  target_compile_definitions(nls_tests PRIVATE
    "CUNLS_TEST_DATA_DIR=\"${CMAKE_SOURCE_DIR}/tests/data\"")

  set(TEST_LIBS cunls GTest::gtest_main
    CUDA::cublas CUDA::cusparse CUDA::cusolver CUDA::cudart)
  if(ENABLE_PROFILING)
    set(TEST_LIBS ${TEST_LIBS} nvtx3-cpp)
  endif()
  target_link_libraries(nls_tests PRIVATE ${TEST_LIBS})

  include(GoogleTest)
  if(CUNLS_ENABLE_CUDSS)
    # Tests exercise SparseLinearSolverType::cuDSS, which dlopen()s libcudss.so
    # at runtime; point LD_LIBRARY_PATH at the copy FetchContent downloaded for
    # this build so the tests find it without a system-wide cuDSS install.
    target_compile_definitions(nls_tests PRIVATE CUNLS_ENABLE_CUDSS)
    gtest_discover_tests(nls_tests
      PROPERTIES ENVIRONMENT "LD_LIBRARY_PATH=${CUDSS_LIB_DIR}:$ENV{LD_LIBRARY_PATH}"
    )
  else()
    gtest_discover_tests(nls_tests)
  endif()

endif()

if(ENABLE_PROFILING)
  if(BUILD_TESTING)
    target_compile_definitions(nls_tests PRIVATE ENABLE_PROFILING)
  endif()
endif(ENABLE_PROFILING)

option(BUILD_PYTHON_BINDINGS "Build Python bindings via nanobind" OFF)
if(BUILD_PYTHON_BINDINGS)
  # pycunls ships CUDA 13 builds only; the C++ library alone also builds with CUDA 12.
  if(CUDAToolkit_VERSION_MAJOR LESS 13)
    message(FATAL_ERROR "BUILD_PYTHON_BINDINGS: the Python bindings need CUDA 13 (got CUDA "
      "${CUDAToolkit_VERSION}, expected 13.x). Fix: configure with a CUDA 13 toolkit "
      "(-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.x/bin/nvcc), or -DBUILD_PYTHON_BINDINGS=OFF for "
      "the C++ library.")
  endif()
  add_subdirectory(python)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Coverage")
  if(NOT BUILD_TESTING)
    message(FATAL_ERROR "CMAKE_BUILD_TYPE=Coverage measures the test suite, but BUILD_TESTING is OFF. "
                        "Fix: configure with -DBUILD_TESTING=ON (scripts/build_cunls.sh does).")
  endif()
  # The report options below (lcov --ignore-errors mismatch, genhtml --include /
  # --exclude) need lcov 2.x; Ubuntu 22.04 ships 1.15.
  find_program(CUNLS_LCOV lcov)
  if(NOT CUNLS_LCOV)
    message(FATAL_ERROR "CMAKE_BUILD_TYPE=Coverage needs lcov (not found). "
                        "Fix: install lcov 2.x (the Ubuntu 24.04 package).")
  endif()
  execute_process(COMMAND ${CUNLS_LCOV} --version OUTPUT_VARIABLE _cunls_lcov_version)
  string(REGEX MATCH "([0-9]+)\\.[0-9]+" _cunls_lcov_version "${_cunls_lcov_version}")
  if(_cunls_lcov_version VERSION_LESS 2.0)
    message(FATAL_ERROR "CMAKE_BUILD_TYPE=Coverage needs lcov >= 2.0 (got ${_cunls_lcov_version}). "
                        "Fix: build in the Ubuntu 24.04 image (UBUNTU_VERSION=24.04) or install lcov 2.x.")
  endif()
  target_compile_options(cunls PRIVATE -fprofile-arcs -ftest-coverage)
  target_compile_options(nls_tests PRIVATE -fprofile-arcs -ftest-coverage)
  target_link_libraries(nls_tests PRIVATE gcov)
  target_link_libraries(cunls PRIVATE gcov)
  set(REPORT_DIR ${CMAKE_BINARY_DIR}/bin/coverage_report)
  set(COVERAGE_FILE ${CMAKE_BINARY_DIR}/bin/coverage.info)
  add_custom_target(coverage
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${REPORT_DIR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${REPORT_DIR}
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    COMMAND lcov -c -d . --base-directory ${CMAKE_SOURCE_DIR} --ignore-errors mismatch --ignore-errors source --output-file ${COVERAGE_FILE}
    COMMAND genhtml ${COVERAGE_FILE} -k --include=cunls --exclude=_deps --output-directory ${REPORT_DIR}
    DEPENDS nls_tests
    COMMENT "Generating code coverage report"
  )
endif()
