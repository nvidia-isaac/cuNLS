/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cunls/common/helper.h"
#include "cunls/minimizer/gauss_newton_minimizer.h"
#include "cunls/minimizer/step_control_kernels.cuh"

namespace cunls {

GaussNewtonMinimizer::GaussNewtonMinimizer(const MinimizerOptions &options) : Minimizer(options) {}

void GaussNewtonMinimizer::ClassifySteps(cudaStream_t stream, const LinearSystem &,
                                         const dvector<float> &, ProblemPartition &partition) {
  const size_t n = partition.NumProblems();
  THROW_ON_KERNEL_ERROR(cunls::kernels::step::GnClassify(
      n, partition.Cost(), partition.NewCost(), partition.StepSquared(), partition.Active(),
      Options().state_tolerance, Options().cost_tolerance, partition.Reject(),
      partition.Converged(), stream));
}

}  // namespace cunls
