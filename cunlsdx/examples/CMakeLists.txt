# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

# The example's linear solve (batched_pose_graph_lm/utils/linear_solver.cuh): a small Cholesky (no
# dependency), and, with -DCUNLSDX_MATHDX_DIR=<MathDx install, the directory holding
# lib/cmake/mathdx>, cuSolverDx's posv (cuSolverDx links a device library: separable compilation
# and link-time optimization).
set(CUNLSDX_MATHDX_DIR "" CACHE PATH "MathDx install for the cuSolverDx example (optional)")

add_executable(cunlsdx_batched_pose_graph_lm batched_pose_graph_lm/main.cu)
target_link_libraries(cunlsdx_batched_pose_graph_lm PRIVATE cunlsdx::cunlsdx)
if(CUNLSDX_BUILD_TESTS)
  # The example checks its own result.
  add_test(NAME cunlsdx_batched_pose_graph_lm COMMAND cunlsdx_batched_pose_graph_lm)
endif()

if(CUNLSDX_MATHDX_DIR)
  find_package(mathdx REQUIRED COMPONENTS cusolverdx CONFIG PATHS "${CUNLSDX_MATHDX_DIR}"
               NO_DEFAULT_PATH)
  add_executable(cunlsdx_batched_pose_graph_lm_cusolverdx batched_pose_graph_lm/main.cu)
  target_compile_definitions(cunlsdx_batched_pose_graph_lm_cusolverdx PRIVATE
                             CUNLSDX_EXAMPLE_CUSOLVERDX)
  target_link_libraries(cunlsdx_batched_pose_graph_lm_cusolverdx PRIVATE cunlsdx::cunlsdx
                        mathdx::cusolverdx_fatbin)
  set_target_properties(cunlsdx_batched_pose_graph_lm_cusolverdx PROPERTIES
                        CUDA_SEPARABLE_COMPILATION ON INTERPROCEDURAL_OPTIMIZATION ON)
  if(CUNLSDX_BUILD_TESTS)
    add_test(NAME cunlsdx_batched_pose_graph_lm_cusolverdx
             COMMAND cunlsdx_batched_pose_graph_lm_cusolverdx)
  endif()
endif()
