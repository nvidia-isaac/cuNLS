# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

# Performance benchmarks: each prints BENCH lines (time, throughput, % of the GPU's copy
# bandwidth). Not run by ctest; run them on an idle GPU.
foreach(_bench normal_bench primitives_bench)
  add_executable(cunlsdx_${_bench} ${_bench}.cu)
  target_link_libraries(cunlsdx_${_bench} PRIVATE cunlsdx::cunlsdx)
  target_compile_options(cunlsdx_${_bench} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endforeach()
