# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_executable(cunlsdx_batched_pose_graph_lm batched_pose_graph_lm.cu)
target_link_libraries(cunlsdx_batched_pose_graph_lm PRIVATE cunlsdx::cunlsdx)
if(CUNLSDX_BUILD_TESTS)
  # The example checks its own result.
  add_test(NAME cunlsdx_batched_pose_graph_lm COMMAND cunlsdx_batched_pose_graph_lm)
endif()
