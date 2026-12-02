# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

# The device part compiles with NVRTC (run-time compilation, as JIT systems such as Warp use).
add_executable(cunlsdx_device_nvrtc_test device_nvrtc_test.cpp)
target_link_libraries(cunlsdx_device_nvrtc_test PRIVATE CUDA::nvrtc)
target_compile_features(cunlsdx_device_nvrtc_test PRIVATE cxx_std_17)
list(GET CUDAToolkit_INCLUDE_DIRS 0 _cunlsdx_cuda_include)
target_compile_definitions(cunlsdx_device_nvrtc_test PRIVATE
  CUNLSDX_INCLUDE_DIR="${PROJECT_SOURCE_DIR}/include"
  CUDA_INCLUDE_DIR="${_cunlsdx_cuda_include}"
)
add_test(NAME cunlsdx_device_nvrtc_test COMMAND cunlsdx_device_nvrtc_test)

add_executable(cunlsdx_normal_equations_test normal_equations_test.cu)
target_link_libraries(cunlsdx_normal_equations_test PRIVATE cunlsdx::cunlsdx)
add_test(NAME cunlsdx_normal_equations_test COMMAND cunlsdx_normal_equations_test)

add_executable(cunlsdx_al_test al_test.cu)
target_link_libraries(cunlsdx_al_test PRIVATE cunlsdx::cunlsdx)
add_test(NAME cunlsdx_al_test COMMAND cunlsdx_al_test)

add_executable(cunlsdx_control_test control_test.cu)
target_link_libraries(cunlsdx_control_test PRIVATE cunlsdx::cunlsdx)
add_test(NAME cunlsdx_control_test COMMAND cunlsdx_control_test)

add_executable(cunlsdx_api_test api_test.cu)
target_link_libraries(cunlsdx_api_test PRIVATE cunlsdx::cunlsdx)
add_test(NAME cunlsdx_api_test COMMAND cunlsdx_api_test)
