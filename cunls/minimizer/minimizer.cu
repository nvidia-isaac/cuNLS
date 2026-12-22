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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/minimizer/device_reduction.h"
#include "cunls/minimizer/linear_system/normal_equations.h"
#include "cunls/minimizer/linear_system/schur_system.h"
#include "cunls/minimizer/linear_system/sparse_matrix.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/residual_batch.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {
namespace {

using internal::MinimizerScratch;
using internal::MinimizerSystem;

/** Sizes the residual vector for the problem's active factors. */
void InitializeResiduals(const Problem &problem, dvector<float> &residuals) {
  size_t residuals_size = 0;
  for (const auto &rb : problem.GetResidualBatches()) {
    const auto &factor_batch = rb.GetFactorBatch();
    residuals_size += factor_batch->NumActiveFactors() * factor_batch->ResidualsSize();
  }
  if (residuals.size() != residuals_size) residuals.resize(residuals_size);
}

/**
 * Enqueues the per-factor costs at `state` (left at the start of
 * scratch.buffer, in residual-batch order) and, unless `d_total` is null,
 * their sum into `d_total`.
 */
void ComputeCostAsync(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                      MinimizerScratch &scratch, float *d_total) {
  const auto &state_pointers = state.GetStatePointers();
  const size_t num_costs = EvaluateFactorCosts(
      stream, problem.GetResidualBatches(), [&](size_t i) { return state_pointers[i].data(); },
      scratch.buffer);
  if (d_total == nullptr) return;
  const size_t partials_needed = ReducePartialCount(num_costs);
  if (scratch.d_partials.size() < partials_needed) scratch.d_partials.resize(partials_needed);
  ReduceSumToDevice(stream, scratch.buffer.data(), num_costs, d_total, scratch.d_partials.data());
}

/** The total cost at `state`, read back (synchronizes the stream). */
float ComputeCost(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                  MinimizerScratch &scratch) {
  if (scratch.d_scalars.size() < 1) scratch.d_scalars.resize(1);
  if (scratch.h_scalars.size() < 1) scratch.h_scalars.resize(1);
  ComputeCostAsync(stream, problem, state, scratch, scratch.d_scalars.data());
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(scratch.h_scalars.data(), scratch.d_scalars.data(),
                                      sizeof(float), cudaMemcpyDeviceToHost, stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  return scratch.h_scalars[0];
}

/** dst[t * B + b] = src[order[t] * B + b]: the state pointers of the items of `order`. */
__global__ void GatherStatePointersKernel(size_t num_items, int num_slots, const int *order,
                                          float *const *src, float **dst) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_items * num_slots) return;
  const size_t t = i / num_slots;
  dst[i] = src[static_cast<size_t>(order[t]) * num_slots + (i - t * num_slots)];
}

/**
 * The state pointers of residual batch items evaluated in `order` (item t
 * evaluates factor order[t]), gathered into `buffer`.
 */
float const *const *GatherItemStatePointers(cudaStream_t stream, const int *order,
                                            float *const *state_pointers, size_t num_factors,
                                            int num_slots, dvector<float *> &buffer) {
  constexpr int kThreads = 256;
  const size_t count = num_factors * num_slots;
  if (buffer.size() < count) buffer.resize(count);
  GatherStatePointersKernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0,
                              stream>>>(num_factors, num_slots, order, state_pointers,
                                        buffer.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  return buffer.data();
}

/**
 * Residuals and per-factor Jacobian blocks at `state`. Per residual batch,
 * either the FactorBatch's analytic Jacobian (ResidualBatch::Evaluate, which
 * also applies any loss function), or a finite-difference Jacobian of the raw
 * residuals with the loss applied afterwards (ResidualBatch::ApplyLoss), so
 * both paths see identical loss handling.
 */
void ComputeResidualAndJacobian(cudaStream_t stream, const Problem &problem,
                                const MinimizerState &state, const MinimizerOptions &options,
                                MinimizerSystem &system, MinimizerScratch &scratch,
                                const std::vector<bool> *batches) {
  const auto &state_pointers = state.GetStatePointers();
  const auto &residual_batches = problem.GetResidualBatches();
  size_t max_n = 0;
  for (const auto &rb : residual_batches) {
    max_n = std::max(max_n, rb.GetFactorBatch()->NumActiveFactors());
  }
  const size_t ws_floats = ResidualBatchWorkspaceNumFloats(max_n);
  if (scratch.buffer.size() < ws_floats) scratch.buffer.resize(ws_floats);
  float *workspace_ptr = scratch.buffer.data();
  float *residuals_ptr = system.residuals.data();
  float *jacobian_ptr = system.factor_jacobians.data();

  for (size_t i = 0; i < residual_batches.size(); i++) {
    const auto &rb = residual_batches[i];
    auto ptrs = state_pointers[i].data();
    const auto &factor_batch = rb.GetFactorBatch();
    if (batches != nullptr && !(*batches)[i]) {
      // Not evaluated: its slots keep their contents.
    } else if (problem.JacobianModeFor(i, options.jacobian_mode) == JacobianMode::kAnalytic) {
      // Items in the linear system's order (residuals and Jacobians alike);
      // the state pointers are per item (FactorBatch::Evaluate).
      const int *order = system.linear_system->Layout().evaluation_order[i];
      const size_t num_factors = factor_batch->NumActiveFactors();
      float const *const *item_ptrs = ptrs;
      if (order != nullptr && num_factors > 0) {
        item_ptrs = GatherItemStatePointers(stream, order, ptrs, num_factors,
                                            static_cast<int>(factor_batch->StateSizes().size()),
                                            scratch.item_state_pointers);
      }
      CheckEvaluate(rb.Evaluate(stream, workspace_ptr, residuals_ptr, item_ptrs, nullptr,
                                jacobian_ptr, order, order != nullptr ? num_factors : 0),
                    i);
    } else {
      CheckEvaluate(factor_batch->Evaluate(residuals_ptr, nullptr, ptrs, stream), i);
      system.numeric_diff.Compute(stream, problem, i, state, residuals_ptr, jacobian_ptr,
                                  options.numeric_diff_options);
      if (rb.GetLossFunction() != nullptr) {
        rb.ApplyLoss(stream, workspace_ptr, residuals_ptr, nullptr, jacobian_ptr);
      }
    }
    size_t num_residuals = factor_batch->NumActiveFactors() * factor_batch->ResidualsSize();
    residuals_ptr += num_residuals;
    auto block_sizes = factor_batch->StateSizes();
    size_t params = std::accumulate(block_sizes.begin(), block_sizes.end(), 0);
    jacobian_ptr += num_residuals * params;
  }
}

/**
 * Solves the system into system.step (again after each further restriction
 * the caller asks for, see InnerSolve::restrict_system), mapped back from the
 * column scaling (dx = S z).
 */
void SolveStep(cudaStream_t stream, const MinimizerOptions &options, const MinimizerState &state,
               const internal::InnerSolve &inner, bool reject_failed_solve,
               MinimizerSystem &system) {
  // A failed solve either throws or, when the minimizer can recover (by more
  // damping), still gives a step whose entries for the failed subproblems are
  // non-finite (LinearSystem::Solve): their trial costs are non-finite, so step
  // control rejects those steps only; the other subproblems keep theirs.
  auto solve = [&]() {
    const bool factored = system.linear_system->Factorize(stream, system.modifications);
    if (system.linear_system->Solve(stream, system.rhs, system.step) && factored) {
      return true;
    }
    if (!reject_failed_solve) {
      std::string str =
          "GaussNewtonMinimizer: failed to solve the linear system (the normal equations are "
          "singular or not positive definite). Usual causes: a gauge freedom no constant state "
          "fixes, or a state no factor constrains. Fix: make a state constant or add a prior "
          "(in Python, pycunls.diagnose(problem) finds both), or use "
          "LevenbergMarquardtMinimizer, whose damping handles singular systems.";
      LogError(str);
      throw std::runtime_error(str);
    }
    LogWarning(
        "Failed to solve the linear system (singular or indefinite) for some subproblems; their "
        "steps are rejected and their damping grows");
    return false;
  };
  // A failed solve ends the caller's refinements (its step is used as it is).
  if (solve()) {
    while (inner.restrict_system &&
           inner.restrict_system(stream, state, system.modifications, system.rhs, &system.step)) {
      if (!solve()) {
        break;
      }
    }
  }
  if (options.column_scaling != ColumnScaling::None && !system.step.empty()) {
    ElementwiseMultiplyInPlace(stream, system.step.data(), system.column_scale.data(),
                               system.step.size());
  }
}

}  // namespace

namespace internal {

void UpdateStates(cudaStream_t stream, StateBatchOps &state_ops, const MinimizerState &current,
                  const dvector<float> &step, MinimizerState &updated) {
  std::vector<const float *> current_ptrs;
  for (const auto &params : current.GetStates()) {
    current_ptrs.push_back(params.data());
  }
  std::vector<float *> updated_ptrs;
  for (auto &params : updated.GetStates()) {
    updated_ptrs.push_back(params.data());
  }
  state_ops.Plus(stream, current_ptrs, step, updated_ptrs);
}

std::vector<size_t> StructureSignature(const Problem &problem) {
  std::vector<size_t> signature{problem.NumProblems()};
  for (const StateBatch *batch : problem.GetStateBatches()) {
    // Bounds added or removed (or other bounded components) change the
    // constrained minimizers' bound rows; new values in the same arrays do not.
    const auto *bounded =
        HasBoxBounds(batch) ? dynamic_cast<const BoxBoundedStates *>(batch) : nullptr;
    signature.insert(signature.end(),
                     {reinterpret_cast<size_t>(batch), batch->NumActiveStates(),
                      batch->NumConstStates(), bounded != nullptr ? size_t{1} : size_t{0},
                      reinterpret_cast<size_t>(
                          bounded != nullptr ? bounded->BoundedComponentOffsets() : nullptr)});
  }
  const auto &residual_batches = problem.GetResidualBatches();
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *batch = residual_batches[i].GetFactorBatch();
    signature.insert(signature.end(), {reinterpret_cast<size_t>(batch), batch->NumActiveFactors(),
                                       problem.NumStatePointers(i)});
  }
  return signature;
}

bool StreamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
    // The legacy default stream while another stream captures in global mode:
    // not a capture of this stream (work on it fails that capture anyway).
    (void)cudaGetLastError();
    return false;
  }
  return status != cudaStreamCaptureStatusNone;
}

bool CheckCapture(cudaStream_t stream, const std::string &caller, bool real_time,
                  bool safety_checks, bool set_up) {
  if (!StreamIsCapturing(stream)) {
    return false;
  }
  const std::string capturing = caller + ": the stream is being captured into a CUDA graph, but ";
  std::string msg;
  if (!real_time) {
    msg = capturing +
          "a converging solve reads its progress back every iteration (got real_time=false, "
          "expected true). Fix: set MinimizerOptions::real_time, or solve outside the capture.";
  } else if (safety_checks) {
    msg = capturing +
          "the solver safety checks read failures back after every solve (got "
          "disable_safety_checks=false, expected true). Fix: set "
          "MinimizerOptions::disable_safety_checks, or solve outside the capture.";
  } else if (!set_up) {
    msg = capturing +
          "this call sets up the problem's structure, which synchronizes (got a problem that is "
          "not set up, a call without reuse_structure or changed sizes; expected a structure set "
          "up before). Fix: set MinimizerOptions::reuse_structure and call Initialize(stream, "
          "problem) before the capture.";
  }
  if (!msg.empty()) {
    LogError(msg);
    throw std::invalid_argument(msg);
  }
  return true;
}

void SetUpStructure(cudaStream_t stream, const Problem &problem, const MinimizerOptions &options,
                    StateBatchOps &state_ops, MinimizerSystem &system) {
  // Cheap host-only guard (no device work): sizes within capacities,
  // connectivity covering the active factors, at least one active factor.
  problem.CheckSizes();
  problem.PrepareStatePointers(stream);
  for (size_t i = 0; i < problem.GetResidualBatches().size(); ++i) {
    if (problem.JacobianModeFor(i, options.jacobian_mode) == JacobianMode::kNumeric) {
      system.numeric_diff.Refresh(problem, i);
    }
  }
  InitializeResiduals(problem, system.residuals);
  state_ops.Preprocess(stream, problem.GetStateBatches());
  // The Hessian pattern comes straight from the factor graph; no global
  // Jacobian is involved.
  std::vector<bool> analytic(problem.GetResidualBatches().size());
  for (size_t i = 0; i < analytic.size(); i++) {
    analytic[i] = problem.JacobianModeFor(i, options.jacobian_mode) == JacobianMode::kAnalytic;
  }
  system.linear_system->Initialize(stream, problem, static_cast<int>(state_ops.NumReducedStates()),
                                   analytic);
  const size_t jacobian_floats = system.linear_system->Layout().num_values;
  if (system.factor_jacobians.size() != jacobian_floats) {
    system.factor_jacobians.resize(jacobian_floats);
  }
}

std::unique_ptr<LinearSystem> CreateLinearSystem(const MinimizerOptions &options) {
  const auto create_solver = [&](SparseLinearSolverType type) {
    SparseLinearSolverConfig config = options.sparse_linear_solver_config;
    config.safety_checks = !options.disable_safety_checks;
    return CreateSparseLinearSolver(type, config);
  };
  switch (options.linear_system) {
    case LinearSystemType::Assembled:
      return std::make_unique<NormalEquations>(create_solver(options.sparse_linear_solver_type));
    case LinearSystemType::SchurComplement:
      // The reduced system has a sparse block pattern (dense covisibility
      // blocks, banded for visual-inertial chains) and must be solved exactly.
      if (options.sparse_linear_solver_type != SparseLinearSolverType::BlockSparseCholesky) {
        LogWarning(
            "LinearSystemType::SchurComplement solves the reduced system with "
            "BlockSparseCholesky; MinimizerOptions::sparse_linear_solver_type is not used");
      }
      return std::make_unique<SchurSystem>(
          create_solver(SparseLinearSolverType::BlockSparseCholesky),
          !options.disable_safety_checks);
  }
  throw std::invalid_argument("MinimizerOptions::linear_system: unknown LinearSystemType");
}

void BuildSystem(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const MinimizerOptions &options, MinimizerSystem &system,
                 MinimizerScratch &scratch, const std::vector<bool> *batches) {
  ComputeResidualAndJacobian(stream, problem, state, options, system, scratch, batches);
  LinearSystem &linear_system = *system.linear_system;
  linear_system.Assemble(stream, problem, system.factor_jacobians.data(), system.residuals.data(),
                         system.rhs, batches);
  system.modifications = SystemModifications{};
  if (options.column_scaling != ColumnScaling::None) {
    // H_jj = ||J_{:,j}||^2: scaling by the Hessian diagonal is scaling by the
    // Jacobian column norms.
    linear_system.HessianDiagonal(stream, system.column_scale);
    InvertSqrtWithFloorInPlace(stream, system.column_scale);
    system.modifications.column_scale = &system.column_scale;
    ElementwiseMultiplyInPlace(stream, system.rhs.data(), system.column_scale.data(),
                               system.rhs.size());
  }
}

}  // namespace internal

namespace {

/** Relative cost decrease of the last iteration, or NaN without one. */
float LastRelativeDecrease(const MinimizerSummary &summary) {
  if (summary.iteration_costs.empty()) return std::numeric_limits<float>::quiet_NaN();
  const float before = summary.iteration_costs.back();
  return (before - summary.final_cost) / std::max(std::abs(before), 1e-30f);
}

/**
 * The sentence of MinimizerSummary::message for one reason. `iteration_cap` is
 * the call's cap: options.max_num_iterations for Minimize(), the inner cap of
 * an AugmentedLagrangianMinimizer inner solve.
 */
std::string DescribeReason(TerminationReason reason, const MinimizerSummary &summary,
                           const MinimizerOptions &options, size_t iteration_cap) {
  std::ostringstream out;
  out.precision(4);
  const auto costs = [&]() {
    std::ostringstream c;
    c.precision(4);
    c << "cost " << summary.initial_cost << " -> " << summary.final_cost << " in "
      << summary.num_iterations << " iterations";
    return c.str();
  };
  switch (reason) {
    case TerminationReason::NotDetermined:
      out << "Real-time solve (fixed iterations): convergence was not checked.";
      break;
    case TerminationReason::NoFreeStates:
      out << "Nothing to optimize: every state is constant. Fix: make fewer states constant.";
      break;
    case TerminationReason::CostTolerance:
      out << "Converged: the cost fell below cost_tolerance (" << options.cost_tolerance << "); "
          << costs() << ".";
      break;
    case TerminationReason::StateTolerance:
      out << "Converged: the squared step norm fell below state_tolerance ("
          << options.state_tolerance << "); " << costs() << ".";
      break;
    case TerminationReason::RelativeReductionTolerance:
      out << "Converged: the predicted relative cost reduction fell below "
             "relative_reduction_tolerance; "
          << costs() << ".";
      break;
    case TerminationReason::NoCostDecrease:
      out << "Converged: a Gauss-Newton step no longer lowered the cost; " << costs()
          << ". Normal at a minimum; if the final cost is still high, check the Jacobian and "
             "the initial guess, or use LevenbergMarquardtMinimizer.";
      break;
    case TerminationReason::MaxIterations:
      if (iteration_cap == options.max_num_iterations) {
        out << "Not converged: reached max_num_iterations (" << iteration_cap << "); " << costs()
            << ", last relative decrease " << LastRelativeDecrease(summary)
            << ". Fix: raise max_num_iterations, or improve the initial guess.";
      } else {
        out << "Not converged: reached this inner solve's iteration cap (" << iteration_cap << "); "
            << costs() << ", last relative decrease " << LastRelativeDecrease(summary) << ".";
      }
      break;
    case TerminationReason::MaxRejectedSteps:
      out << "Stopped: " << options.max_consecutive_rejected_steps
          << " steps in a row were rejected; " << costs()
          << ". At a minimum this is float32 round-off (the cost cannot decrease further); if "
             "the final cost is still high, check the Jacobian (pycunls.check_jacobians), fix "
             "gauge freedoms (make a state constant), or improve the initial guess.";
      break;
    case TerminationReason::Infeasible:
      out << "Stopped: the constraints are violated and the violation no longer decreases; "
          << costs() << ".";
      break;
    case TerminationReason::NonFiniteStep:
      out << "Stopped: the last trial steps were not finite; " << costs()
          << ". The linear solve failed (a singular system: a gauge freedom no constant state "
             "fixes, or a state no factor constrains) or a factor returned NaN at the trial "
             "states. Fix: check Problem.validate() and the factor's domain.";
      break;
    case TerminationReason::NonFiniteCost:
      out << "Not started: the initial cost is not finite (NaN or Inf). A factor returns NaN "
             "or Inf at the initial states. Fix: check that measurements and states are "
             "finite float32 in the layout the factor expects (pycunls.evaluate shows the "
             "cost per factor batch).";
      break;
  }
  return out.str();
}

/** MinimizerSummary::message from the reason counts. */
std::string DescribeTermination(const MinimizerSummary &summary, const MinimizerOptions &options,
                                size_t iteration_cap) {
  size_t total = 0;
  for (size_t c : summary.num_problems_by_reason) total += c;
  std::string text = DescribeReason(summary.termination_reason, summary, options, iteration_cap);
  if (total <= 1) return text;
  std::ostringstream out;
  out.precision(4);
  std::ostringstream counts;
  const char *separator = "";
  size_t converged = 0;
  for (int r = 0; r < kNumTerminationReasons; ++r) {
    const size_t count = summary.num_problems_by_reason[r];
    if (count == 0) continue;
    const auto reason = static_cast<TerminationReason>(r);
    if (IsConvergence(reason) || reason == TerminationReason::NoFreeStates) converged += count;
    counts << separator << count << " " << ToString(reason);
    separator = ", ";
  }
  if (converged == total) {
    out << "All " << total << " subproblems converged (" << counts.str() << "); total cost "
        << summary.initial_cost << " -> " << summary.final_cost << " in " << summary.num_iterations
        << " iterations.";
  } else {
    out << (total - converged) << " of " << total << " subproblems did not converge ("
        << counts.str() << "). Most severe: " << text;
  }
  return out.str();
}

}  // namespace

const char *ToString(TerminationReason reason) {
  switch (reason) {
    case TerminationReason::NotDetermined:
      return "NotDetermined";
    case TerminationReason::NoFreeStates:
      return "NoFreeStates";
    case TerminationReason::CostTolerance:
      return "CostTolerance";
    case TerminationReason::StateTolerance:
      return "StateTolerance";
    case TerminationReason::RelativeReductionTolerance:
      return "RelativeReductionTolerance";
    case TerminationReason::NoCostDecrease:
      return "NoCostDecrease";
    case TerminationReason::MaxIterations:
      return "MaxIterations";
    case TerminationReason::MaxRejectedSteps:
      return "MaxRejectedSteps";
    case TerminationReason::Infeasible:
      return "Infeasible";
    case TerminationReason::NonFiniteStep:
      return "NonFiniteStep";
    case TerminationReason::NonFiniteCost:
      return "NonFiniteCost";
  }
  return "Unknown";
}

bool IsConvergence(TerminationReason reason) {
  return reason >= TerminationReason::CostTolerance && reason <= TerminationReason::NoCostDecrease;
}

namespace {

__global__ void count_reasons_kernel(const int *reasons, size_t n, unsigned int *counts) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= n) {
    return;
  }
  const int r = reasons[p];
  if (r >= 0 && r < kNumTerminationReasons) {
    atomicAdd(counts + r, 1u);
  }
}

}  // namespace

void internal::CountTerminationReasons(cudaStream_t stream, const int *reasons, size_t n,
                                       unsigned int *d_counts) {
  THROW_ON_CUDA_ERROR(
      cudaMemsetAsync(d_counts, 0, kNumTerminationReasons * sizeof(unsigned int), stream));
  if (n == 0) {
    return;
  }
  count_reasons_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(reasons, n,
                                                                                   d_counts);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void internal::SetTermination(const unsigned int *counts, MinimizerSummary &summary) {
  summary.num_problems_by_reason.assign(kNumTerminationReasons, 0);
  for (int r = 0; r < kNumTerminationReasons; ++r) {
    summary.num_problems_by_reason[r] = counts[r];
    if (counts[r] != 0) {
      summary.termination_reason = static_cast<TerminationReason>(r);
    }
  }
}

bool MinimizerSummary::Converged() const {
  return termination_reason == TerminationReason::NoFreeStates || IsConvergence(termination_reason);
}

size_t MinimizerSummary::NumProblems(TerminationReason reason) const {
  const auto r = static_cast<size_t>(reason);
  return r < num_problems_by_reason.size() ? num_problems_by_reason[r] : 0;
}

internal::UnconstrainedMinimizer::UnconstrainedMinimizer(std::string name,
                                                         const MinimizerOptions &options)
    : name_(std::move(name)), options_(options) {
  system_.linear_system = internal::CreateLinearSystem(options_);
}

namespace {

/**
 * @brief GN / LM solve problems without constraint batches or box bounds (the
 * constrained minimizers'); `caller` names the method in the error.
 */
void RejectConstrained(const Problem &problem, const std::string &caller) {
  for (const auto &rb : problem.GetResidualBatches()) {
    if (dynamic_cast<const ConstraintFactorBatchBase *>(rb.GetFactorBatch()) != nullptr) {
      const std::string msg =
          caller +
          ": the problem has constraint factor batches (got a ConstraintFactorBatchBase, "
          "expected none). Fix: solve it with SequentialQuadraticMinimizer or "
          "AugmentedLagrangianMinimizer.";
      LogError(msg);
      throw std::invalid_argument(msg);
    }
  }
  if (problem.HasBoxBounds()) {
    const std::string msg =
        caller +
        ": the problem has box-bounded states (VectorStateBatch::SetBounds; got bounds, "
        "expected none). Fix: solve it with SequentialQuadraticMinimizer or "
        "AugmentedLagrangianMinimizer.";
    LogError(msg);
    throw std::invalid_argument(msg);
  }
}

}  // namespace

void internal::UnconstrainedMinimizer::Initialize(cudaStream_t stream, const Problem &problem) {
  if (internal::StreamIsCapturing(stream)) {
    throw std::invalid_argument(
        name_ +
        "::Initialize: the stream is being captured into a CUDA graph (got a capturing "
        "stream, expected none), but the setup synchronizes. Fix: call Initialize() before the "
        "capture.");
  }
  problem.CheckDevice((name_ + "::Initialize").c_str(), stream, &device_);
  structure_ = {};  // invalid until the setup below completes
  {
    auto range = profiler_domain_.CreateDomainRange("SetUpStructure");
    internal::SetUpStructure(stream, problem, options_, state_ops_, system_);
  }
  // The state snapshots of every call (also when nothing is free).
  for (StateBatch *batch : problem.GetStateBatches()) RefreshDerivedStateData(batch, stream);
  current_state_.Recreate(stream, problem);
  updated_state_.Recreate(stream, problem);
  const size_t num_free = state_ops_.NumReducedStates();
  if (num_free == 0) {
    // Nothing to solve: Minimize() only reports NoFreeStates per subproblem (sizes that array).
    partition_.TerminateAll(stream, problem.NumProblems(),
                            static_cast<int>(TerminationReason::NoFreeStates));
  } else {
    // The subproblem maps, then the linear solver's analysis of the system at
    // the current states (some solvers read its values, not only its pattern).
    partition_.Build(stream, problem, current_state_, num_free);
    if (partition_.NumProblems() > 1) system_.row_active.resize(partition_.NumRows());
    // The read-back slots: the partition's (total cost, active count, and with
    // one subproblem whether its step was taken), and the subproblems per
    // TerminationReason.
    scratch_.d_scalars.resize(3);
    scratch_.h_scalars.resize(3);
    scratch_.d_termination_counts.resize(kNumTerminationReasons);
    scratch_.h_termination_counts.resize(kNumTerminationReasons);
    // The per-factor costs and their per-subproblem sums (sizes their buffers).
    ComputeCostAsync(stream, problem, current_state_, scratch_, nullptr);
    partition_.SumFactorCosts(stream, scratch_.buffer.data(), partition_.Cost());
    internal::BuildSystem(stream, problem, current_state_, options_, system_, scratch_);
    UpdateSystem(stream, 0, *system_.linear_system, system_.modifications, partition_);
    system_.step.resize(system_.rhs.size());
  }
  // Set up only once the setup's work has completed.
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  structure_.problem = &problem;
  structure_.signature = StructureSignature(problem);
}

MinimizerSummary internal::UnconstrainedMinimizer::Minimize(cudaStream_t stream, Problem &problem) {
  internal::InnerSolve settings;
  settings.max_num_iterations = options_.max_num_iterations;
  settings.max_line_search_steps = options_.max_line_search_steps;
  settings.reuse_structure = options_.reuse_structure;
  settings.fixed_iterations = options_.real_time;
  return internal::InnerMinimize(*this, stream, problem, settings);
}

/**
 * The iteration of Minimizer (see the class comment), with every decision
 * taken per subproblem on the device: each subproblem takes or rejects its own
 * step (its states are copied from the trial states only when taken) and
 * leaves the iteration at its own convergence. The linear system is solved for
 * all subproblems together. One 2-float read-back per iteration (total cost,
 * active subproblems), none with fixed_iterations.
 */
MinimizerSummary internal::InnerMinimize(internal::UnconstrainedMinimizer &m, cudaStream_t stream,
                                         Problem &problem, const InnerSolve &inner) {
  const std::string caller = m.name_ + "::Minimize";
  if (!inner.constraints_managed) {
    RejectConstrained(problem, caller);
  }
  // Structure setup is skipped when the caller vouches for an unchanged
  // structure and the sizes agree.
  const internal::MinimizerStructure &structure = m.structure_;
  const bool set_up = inner.reuse_structure && structure.problem == &problem &&
                      StructureSignature(problem) == structure.signature;
  // A call captured into a CUDA graph must not synchronize or allocate. Checked
  // before any work, so the capture stays valid.
  internal::CheckCapture(stream, caller, inner.fixed_iterations, !m.options_.disable_safety_checks,
                         set_up);
  problem.CheckDevice(caller.c_str(), stream, &m.device_);
  auto range = m.profiler_domain_.CreateDomainRange("Minimize");
  const MinimizerOptions &options = m.options_;
  MinimizerSystem &system = m.system_;
  MinimizerScratch &scratch = m.scratch_;
  ProblemPartition &partition = m.partition_;
  MinimizerState &current = m.current_state_;
  MinimizerState &updated = m.updated_state_;
  const bool fixed = inner.fixed_iterations;
  const auto start = std::chrono::steady_clock::now();
  MinimizerSummary summary;
  // Every return: the message and the wall time.
  auto done = [&]() {
    summary.message = DescribeTermination(summary, options, inner.max_num_iterations);
    summary.solve_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!fixed) LogMessage("{}", summary.message);
    return summary;
  };
  if (inner.problem_at_cap != nullptr) {
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(inner.problem_at_cap, 0, problem.NumProblems() * sizeof(int), stream));
  }

  if (!set_up) m.Initialize(stream, problem);
  // Initialize() just evaluated the costs and built the system at these states;
  // reused unless the caller (the AL) changes states, penalties or masks in between.
  const bool initialized_here = !set_up && !inner.constraints_managed;

  // Derived state data (articulation link poses) must match the coordinates
  // the caller or the bound projection wrote, before the states are copied.
  for (StateBatch *batch : problem.GetStateBatches()) RefreshDerivedStateData(batch, stream);
  current.Recreate(stream, problem);
  updated.Recreate(stream, problem);

  summary.num_free_parameters = m.state_ops_.NumReducedStates();
  // No optimizable states (all constant): nothing to solve. The reason is known
  // on the host; a real-time call reads nothing back (no cost).
  if (m.state_ops_.NumReducedStates() == 0) {
    partition.TerminateAll(stream, problem.NumProblems(),
                           static_cast<int>(TerminationReason::NoFreeStates));
    summary.initial_cost = fixed ? std::numeric_limits<float>::quiet_NaN()
                                 : ComputeCost(stream, problem, current, scratch);
    summary.final_cost = summary.initial_cost;
    summary.termination_reason = TerminationReason::NoFreeStates;
    summary.num_problems_by_reason.assign(kNumTerminationReasons, 0);
    summary.num_problems_by_reason[static_cast<int>(TerminationReason::NoFreeStates)] =
        problem.NumProblems();  // every subproblem
    return done();
  }

  float *d_out = scratch.d_scalars.data();
  auto read_back = [&](size_t slots = 2) {
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(scratch.h_scalars.data(), d_out, slots * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    return std::make_pair(scratch.h_scalars[0], static_cast<size_t>(scratch.h_scalars[1]));
  };
  // Why each subproblem stopped: counts per reason, read back with the final
  // synchronization (none in real time).
  auto finish_termination = [&]() {
    if (fixed) return;
    partition.FinishTermination(stream, scratch.d_termination_counts.data());
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(
        scratch.h_termination_counts.data(), scratch.d_termination_counts.data(),
        kNumTerminationReasons * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
  };
  auto read_termination = [&]() {
    if (fixed) return;
    SetTermination(scratch.h_termination_counts.data(), summary);
  };
  // ComputeCostAsync leaves the per-factor costs at the start of the buffer.
  auto evaluate = [&](const MinimizerState &state, float *costs) {
    ComputeCostAsync(stream, problem, state, scratch, nullptr);
    partition.SumFactorCosts(stream, scratch.buffer.data(), costs);
  };

  if (!initialized_here) evaluate(current, partition.Cost());
  partition.InitStepControl(stream, options.cost_tolerance, inner.problem_frozen, d_out);
  float cost = std::numeric_limits<float>::quiet_NaN();
  size_t active = partition.NumProblems();
  if (!fixed) {
    std::tie(cost, active) = read_back();
    LogMessage("Initial cost = {}, {} of {} subproblems active", cost, active,
               partition.NumProblems());
  }
  summary.initial_cost = cost;
  summary.final_cost = cost;
  if (active == 0 && !fixed) {
    finish_termination();
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    read_termination();
    return done();
  }

  // The subclass's update (damping) and the caller's restriction, on the
  // system built at the current states.
  auto update = [&](size_t iteration) {
    m.UpdateSystem(stream, iteration, *system.linear_system, system.modifications, partition);
    if (inner.restrict_system) {
      inner.restrict_system(stream, current, system.modifications, system.rhs, nullptr);
    }
  };
  auto build = [&](size_t iteration) {
    auto build_range = m.profiler_domain_.CreateDomainRange("BuildSystem");
    BuildSystem(stream, problem, current, options, system, scratch);
    update(iteration);
  };
  if (!initialized_here) build(0);

  StepControlParams params;
  params.max_consecutive_rejected_steps = static_cast<int>(options.max_consecutive_rejected_steps);
  params.line_search = inner.max_line_search_steps > 0;
  params.iteration_cap = fixed ? nullptr : inner.problem_iteration_cap;
  for (summary.num_iterations = 0; summary.num_iterations < inner.max_num_iterations;) {
    auto it_range = m.profiler_domain_.CreateDomainRange("Iteration");
    summary.iteration_costs.push_back(summary.final_cost);
    // The rows of subproblems that stopped iterating need no step: the
    // solver may skip them (their steps are never taken).
    if (partition.NumProblems() > 1) {
      if (system.row_active.size() != partition.NumRows()) {
        system.row_active.resize(partition.NumRows());
      }
      partition.ActiveRows(stream, system.row_active.data());
      system.modifications.row_active = &system.row_active;
    } else {
      system.modifications.row_active = nullptr;
    }
    {
      auto solve_range = m.profiler_domain_.CreateDomainRange("LinearSolve");
      SolveStep(stream, options, current, inner, m.RejectsFailedSolves(), system);
    }
    internal::UpdateStates(stream, m.state_ops_, current, system.step, updated);
    if (params.line_search) partition.ResetLineSearch(stream);
    evaluate(updated, partition.NewCost());
    // Line search per subproblem: halve the steps that do not decrease their
    // subproblem's cost, re-evaluate, until none is left or the budget is
    // spent. Real time: every step of the budget, predicated on the device (a
    // subproblem that needs no shortening gets a scale of 1).
    for (size_t k = 0; k < inner.max_line_search_steps; ++k) {
      partition.MarkLineSearch(stream, d_out);
      if (!fixed) {
        float num_shortened = 0.f;
        THROW_ON_CUDA_ERROR(
            cudaMemcpyAsync(&num_shortened, d_out, sizeof(float), cudaMemcpyDeviceToHost, stream));
        THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
        if (num_shortened == 0.f) break;
      }
      partition.ScaleRows(stream, partition.StepScale(), system.step.data(), system.step.data());
      internal::UpdateStates(stream, m.state_ops_, current, system.step, updated);
      evaluate(updated, partition.NewCost());
    }
    partition.SumRows(stream, system.step.data(), nullptr, nullptr, partition.StepSquared());
    m.ClassifySteps(stream, *system.linear_system, system.step, partition);
    params.iterations_done = static_cast<int>(summary.num_iterations) + 1;
    partition.StepControl(stream, params, d_out);
    // One subproblem, with a read-back anyway: a taken step swaps the trial
    // states in instead of copying them.
    const bool swap_taken = !fixed && partition.NumProblems() == 1;
    if (!swap_taken) partition.CopyAccepted(stream, problem, updated, current);
    summary.num_iterations++;
    // A rejected step leaves the states, so the linearization stands: only
    // the update (new damping) is redone. Not with restrict_system, which
    // zeroed right-hand side entries in place: the system is rebuilt.
    bool relinearize = true;
    if (!fixed) {
      std::tie(cost, active) = read_back(swap_taken ? 3 : 2);
      const bool step_taken = swap_taken && scratch.h_scalars[2] != 0.f;
      if (step_taken) std::swap(current, updated);
      relinearize = !swap_taken || step_taken || inner.restrict_system;
      summary.final_cost = cost;
      LogMessage("Iteration {}: cost {}, relative decrease {}, {} of {} subproblems active",
                 summary.num_iterations, cost, LastRelativeDecrease(summary), active,
                 partition.NumProblems());
      if (active == 0) break;
    }
    if (summary.num_iterations < inner.max_num_iterations) {
      if (relinearize) {
        build(summary.num_iterations);
      } else {
        update(summary.num_iterations);
      }
    }
  }

  if (inner.problem_at_cap != nullptr) partition.AtCap(stream, inner.problem_at_cap);
  Copy(stream, current, problem);
  finish_termination();
  if (!fixed) THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  read_termination();
  return done();
}

internal::SolutionLinearization internal::LinearizeAtSolution(
    UnconstrainedMinimizer &m, cudaStream_t stream, const Problem &problem,
    const SystemRestriction &restriction) {
  if (m.structure_.problem != &problem || StructureSignature(problem) != m.structure_.signature) {
    throw std::invalid_argument(
        "SolutionGradient::Backward: the problem is not the one the minimizer solved last, or its "
        "sizes changed since (got another structure, expected that of the last Minimize call). "
        "Fix: call Minimize(stream, problem) first, and SolutionGradient::Initialize after a "
        "change of structure.");
  }
  SolutionLinearization at;
  at.real_time = m.options_.real_time;
  if (StreamIsCapturing(stream) && !at.real_time) {
    throw std::invalid_argument(
        "SolutionGradient::Backward: the stream is being captured into a CUDA graph, but the call "
        "reads its statuses back (got real_time=false, expected true). Fix: set "
        "MinimizerOptions::real_time, or call Backward outside the capture.");
  }
  if (m.state_ops_.NumReducedStates() == 0) {
    at.no_free_states = true;
    return at;
  }
  // The solution is the problem's states, as Minimize() left them.
  MinimizerSystem &system = m.system_;
  m.current_state_.Recreate(stream, problem);
  BuildSystem(stream, problem, m.current_state_, m.options_, system, m.scratch_);
  if (restriction) {
    restriction(stream, m.current_state_, system.modifications, system.rhs, nullptr);
  }
  at.system = system.linear_system.get();
  at.modifications = &system.modifications;
  at.rhs = &system.rhs;
  at.step = &system.step;
  at.jacobians = system.factor_jacobians.data();
  at.state = &m.current_state_;
  at.partition = &m.partition_;
  at.termination = m.partition_.Termination();
  return at;
}

}  // namespace cunls
