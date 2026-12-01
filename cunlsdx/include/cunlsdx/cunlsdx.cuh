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

/**
 * @file cunlsdx.cuh
 * @brief Every cuNLSDx module. Device code only: compiles with NVRTC.
 *
 *   core      FactorItems (the residual and Jacobian layout), memory helpers
 *   lie       SO(3), SE(2), SE(3), Sim(2/3), SL(4), quaternions, rigid-body step defects
 *   manifold  x ⊞ δ of vectors (with box bounds) and every group
 *   factor    residuals and analytic Jacobians of every factor family
 *   loss      robust losses and the Triggs correction
 *   normal    normal equations into dense, CSR and BSR storage; pattern lookup; curvature
 *   step      Gauss-Newton and Levenberg-Marquardt step control
 *   al        augmented Lagrangian: constraint residuals, multipliers, penalties, bounds
 */

#pragma once

#include "cunlsdx/al/multipliers.cuh"
#include "cunlsdx/al/penalty.cuh"
#include "cunlsdx/al/residual.cuh"
#include "cunlsdx/core/items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/factor/articulation.h"
#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/factor/bound.cuh"
#include "cunlsdx/factor/clearance.cuh"
#include "cunlsdx/factor/dynamics.cuh"
#include "cunlsdx/factor/imu.cuh"
#include "cunlsdx/factor/information.cuh"
#include "cunlsdx/factor/joint_axis.cuh"
#include "cunlsdx/factor/kinematics.cuh"
#include "cunlsdx/factor/motion.cuh"
#include "cunlsdx/factor/prior.cuh"
#include "cunlsdx/factor/registration.cuh"
#include "cunlsdx/factor/reprojection.cuh"
#include "cunlsdx/lie/lie.cuh"
#include "cunlsdx/lie/quaternion.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/sim.cuh"
#include "cunlsdx/lie/sl4.cuh"
#include "cunlsdx/lie/so3.cuh"
#include "cunlsdx/lie/step_defect.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/normal/assembly.cuh"
#include "cunlsdx/normal/curvature.cuh"
#include "cunlsdx/normal/pattern.cuh"
#include "cunlsdx/step/lm_gn.cuh"
