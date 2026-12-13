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

#include <stdexcept>

#include "cunls/minimizer/linear_system/linear_system.h"

namespace cunls {

void LinearSystem::AssembleConstraintTerm(cudaStream_t, const float *, const std::vector<bool> &) {
  throw std::logic_error(
      "LinearSystem::AssembleConstraintTerm: this linear system has no assembled Hessian (got "
      "SchurComplement, expected Assembled). Fix: use LinearSystemType::Assembled.");
}

}  // namespace cunls
