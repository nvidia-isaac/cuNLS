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

/** @file utils.h
 *  @brief Common test utilities shared across test fixtures.
 */

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "cunls/common/device_vector.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/linear_solver/sparse_linear_solver.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/unconstrained/gauss_newton_minimizer.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {
namespace test_utils {

// ============================================================================
// Compile-time size wrappers for typed tests
// ============================================================================

/**
 * @brief Compile-time integer wrapper for typed test parameterization.
 *
 * Used with ::testing::Types to parameterize tests across vector dimensions.
 * @tparam Value Compile-time integer value.
 */
template <int Value>
struct Size {
  static constexpr int size = Value;
};

/**
 * @brief Compile-time size_t wrapper for typed test parameterization.
 *
 * Used for matrix dimensions and other size_t-valued compile-time parameters.
 * @tparam Value Compile-time size_t value.
 */
template <size_t Value>
struct SizeT {
  static constexpr size_t value = Value;
};

// ============================================================================
// Sparse matrix utilities
// ============================================================================

/**
 * @brief Converts host CSR data into a device-side CSRSparseMatrix object.
 *
 * Copies row offsets, column indices, and values from host vectors into
 * device-compatible vectors for GPU operations.
 *
 * @param row_ptr Row offset array (size = num_rows + 1).
 * @param col_idx Column index array for non-zero elements.
 * @param values Value array for non-zero elements.
 * @param matrix Output CSRSparseMatrix to populate with the data.
 */
void CreateCSRSparseMatrix(const std::vector<int> &row_ptr, const std::vector<int> &col_idx,
                           const std::vector<float> &values, CSRSparseMatrix &matrix);

/**
 * @brief Generates a random vector with values in [0.1, 1.0] using a fixed
 * seed.
 *
 * @param size Number of elements to generate.
 * @param values Output vector populated with random values.
 */
void GenerateRandomVector(size_t size, std::vector<float> &values);

// ============================================================================
// Loss function utilities
// ============================================================================

/**
 * @brief CPU reference implementation of the Huber loss function.
 *
 * Computes rho(s) = (rho[0], rho[1], rho[2]) for a given squared error
 * and delta threshold.
 *
 * @param sq_error Squared residual error.
 * @param delta Huber loss threshold.
 * @return float3 containing rho value, first derivative, and second derivative.
 */
float3 HuberLossCPU(float sq_error, float delta);

/**
 * @brief CPU reference for SoftLOne loss (rho, rho', rho'').
 */
float3 SoftLOneLossCPU(float s, float b, float c);

/**
 * @brief CPU reference for Cauchy loss (rho, rho', rho'').
 */
float3 CauchyLossCPU(float s, float b, float c);

/**
 * @brief CPU reference for Arctan loss (rho, rho', rho'').
 */
float3 ArctanLossCPU(float s, float a, float b);

/**
 * @brief CPU reference for Tolerant loss (rho, rho', rho''). c =
 * b*log(1+exp(-a/b)).
 */
float3 TolerantLossCPU(float s, float a, float b, float c);

/**
 * @brief CPU reference for Tukey loss (rho, rho', rho''). a_squared = a*a.
 */
float3 TukeyLossCPU(float s, float a_squared);

/**
 * @brief CPU reference for Scaled loss: multiplies inner rho triplet by scalar
 * a.
 */
float3 ScaledLossCPU(float a, const float3 &inner_rho);

/**
 * @brief Inverse of an SE(3) transform [R t; 0 1] -> [R^T -R^T t; 0 1].
 *
 * Pose states are world_from_rig; tests that generate camera_from_world
 * (or rig_from_world) poses store their inverse.
 */
inline SE3Transform InverseSE3(const SE3Transform &T) {
  SE3Transform out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) out[i * 4 + j] = T[j * 4 + i];
    out[i * 4 + 3] = -(T[0 * 4 + i] * T[3] + T[1 * 4 + i] * T[7] + T[2 * 4 + i] * T[11]);
  }
  out[15] = 1.0f;
  return out;
}

/** Element-wise InverseSE3. */
inline std::vector<SE3Transform> InverseSE3(const std::vector<SE3Transform> &poses) {
  std::vector<SE3Transform> out(poses.size());
  for (size_t i = 0; i < poses.size(); ++i) out[i] = InverseSE3(poses[i]);
  return out;
}

// ============================================================================
// Vector factory functions
// ============================================================================

/**
 * @brief Generates sequential host vectors where each vector is filled with its
 * index.
 *
 * Creates count vectors of dimension Dim, where vector[i] is filled with
 * float(i).
 *
 * @tparam Dim Dimension of each vector.
 * @param count Number of vectors to generate.
 * @return Vector of sequentially-filled vectors.
 */
template <int Dim>
std::vector<Vector<Dim>> MakeSequentialVectors(size_t count) {
  std::vector<Vector<Dim>> v(count);
  for (size_t i = 0; i < count; i++) {
    v[i].fill(static_cast<float>(i));
  }
  return v;
}

/**
 * @brief Generates zero-filled host vectors.
 *
 * @tparam Dim Dimension of each vector.
 * @param count Number of vectors to generate.
 * @return Vector of zero-filled vectors.
 */
template <int Dim>
std::vector<Vector<Dim>> MakeZeroVectors(size_t count) {
  std::vector<Vector<Dim>> v(count);
  for (size_t i = 0; i < count; i++) {
    v[i].fill(0);
  }
  return v;
}

/**
 * @brief Generates host vectors filled with a constant value.
 *
 * @tparam Dim Dimension of each vector.
 * @param count Number of vectors to generate.
 * @param value Constant fill value.
 * @return Vector of constant-filled vectors.
 */
template <int Dim>
std::vector<Vector<Dim>> MakeConstantVectors(size_t count, float value) {
  std::vector<Vector<Dim>> v(count);
  for (size_t i = 0; i < count; i++) {
    v[i].fill(value);
  }
  return v;
}

/**
 * @brief Generates a vector of sequential integer IDs [0, 1, ..., count-1].
 *
 * Useful for marking the first N states as constant.
 *
 * @param count Number of IDs to generate.
 * @return Vector of integer IDs.
 */
inline std::vector<int> MakeSequentialIds(size_t count) {
  std::vector<int> ids(count);
  for (size_t i = 0; i < count; i++) {
    ids[i] = static_cast<int>(i);
  }
  return ids;
}

// ============================================================================
// VectorStateBatch helpers
// ============================================================================

/**
 * @brief Manages device memory for a VectorStateBatch with optional constant
 * states.
 *
 * Bundles the device vector storage, constant state IDs, and the
 * VectorStateBatch instance together to ensure proper lifetime management.
 *
 * @tparam Dim Dimension of each vector state.
 */
template <int Dim>
struct VectorStateData {
  DeviceVector<Vector<Dim>> vectors;
  DeviceVector<int> const_ids;
  std::unique_ptr<VectorStateBatch<Dim>> batch;
  size_t num_vectors;

  /**
   * @brief Constructs from explicit host vectors and optional constant state
   * IDs.
   *
   * @param host_vectors Host-side state vectors to copy to device.
   * @param const_state_ids IDs of states to mark as constant (default:
   * none).
   */
  VectorStateData(const std::vector<Vector<Dim>> &host_vectors,
                  const std::vector<int> &const_state_ids = {})
      : num_vectors(host_vectors.size()) {
    vectors = DeviceVector<Vector<Dim>>(host_vectors);
    const_ids = DeviceVector<int>(const_state_ids);
    const float *data_ptr = reinterpret_cast<const float *>(vectors.data());
    const int *const_ids_ptr = const_ids.empty() ? nullptr : const_ids.data();
    batch = std::make_unique<VectorStateBatch<Dim>>(data_ptr, num_vectors, const_ids_ptr,
                                                    const_ids.size());
    batch->SetNumActiveStates(num_vectors, const_ids.size());
  }

  /** @brief Returns a reference to the managed VectorStateBatch. */
  VectorStateBatch<Dim> &get() { return *batch; }

  /** @brief Returns a pointer to the managed VectorStateBatch. */
  VectorStateBatch<Dim> *ptr() { return batch.get(); }
};

// ============================================================================
// PriorVectorFactorBatch helpers
// ============================================================================

/**
 * @brief Manages device observations and a PriorVectorFactorBatch together.
 *
 * Bundles the device observation storage and factor batch instance for
 * proper lifetime management.
 *
 * @tparam Dim Dimension of each observation vector.
 */
template <int Dim>
struct PriorFactorData {
  DeviceVector<Vector<Dim>> observations_device;
  std::unique_ptr<PriorVectorFactorBatch<Dim>> factor_batch;

  /**
   * @brief Constructs from explicit host observations.
   *
   * @param observations Host-side observation vectors to copy to device.
   */
  PriorFactorData(const std::vector<Vector<Dim>> &observations) {
    observations_device = DeviceVector<Vector<Dim>>(observations);
    factor_batch = std::make_unique<PriorVectorFactorBatch<Dim>>(observations_device.data(),
                                                                 observations.size());
    factor_batch->SetNumActiveFactors(observations.size());
  }

  /** @brief Returns a reference to the managed factor batch. */
  PriorVectorFactorBatch<Dim> &get() { return *factor_batch; }
};

// ============================================================================
// State pointer utilities
// ============================================================================

/**
 * @brief Collects per-state device pointers from a state batch into a host
 * vector.
 *
 * @tparam StateBatchType State batch type (e.g. VectorStateBatch<Dim>).
 * @param state_batch State batch to extract pointers from.
 * @return Host vector of device pointers to each state.
 */
template <typename StateBatchType>
std::vector<float *> CollectStatePointers(StateBatchType &state_batch) {
  std::vector<float *> ptrs;
  ptrs.reserve(state_batch.NumActiveStates());
  for (size_t i = 0; i < state_batch.NumActiveStates(); i++) {
    ptrs.push_back(state_batch.StateDevicePtr(i));
  }
  return ptrs;
}

/**
 * @brief Collects per-state device pointers into a DeviceVector.
 *
 * @tparam StateBatchType State batch type (e.g. VectorStateBatch<Dim>).
 * @param state_batch State batch to extract pointers from.
 * @return DeviceVector of device pointers to each state.
 */
template <typename StateBatchType>
DeviceVector<float *> CollectStatePointersDevice(StateBatchType &state_batch) {
  return DeviceVector<float *>(CollectStatePointers(state_batch));
}

// ============================================================================
// Copy helpers
// ============================================================================

/**
 * @brief Copies a VectorStateBatch's data from device to a host std::vector.
 *
 * @tparam Dim Dimension of each vector state.
 * @param state_batch The state batch to copy from device.
 * @return Host vector of state values.
 */
template <int Dim>
std::vector<Vector<Dim>> CopyStateToHost(const VectorStateBatch<Dim> &state_batch) {
  auto ptr = state_batch.StateDevicePtr(0);
  size_t num_blocks = state_batch.NumActiveStates();
  auto vec_ptr = reinterpret_cast<const Vector<Dim> *>(ptr);
  std::vector<Vector<Dim>> out(num_blocks);
  THROW_ON_CUDA_ERROR(
      cudaMemcpy(out.data(), vec_ptr, num_blocks * sizeof(Vector<Dim>), cudaMemcpyDeviceToHost));
  return out;
}

/** @brief Host copy of a device vector. */
template <typename T>
std::vector<T> ToHost(const dvector<T> &d) {
  std::vector<T> h(d.size());
  if (!h.empty()) d.CopyToHost(h.data(), h.size());
  return h;
}

/** @brief Device copy of a host vector. */
template <typename T>
dvector<T> ToDevice(const std::vector<T> &h) {
  dvector<T> d(h.size());
  if (!h.empty()) d.CopyFromHost(h.data(), h.size());
  return d;
}

// ============================================================================
// Minimizers
// ============================================================================

/** @brief The two minimizers, for tests that run with either. */
enum class MinimizerKind { kGaussNewton, kLevenbergMarquardt };

/**
 * @brief A LevenbergMarquardtMinimizer with `options` and
 *        `relative_reduction_tolerance` (the inner minimizer of
 *        AugmentedLagrangianMinimizer).
 */
inline std::unique_ptr<LevenbergMarquardtMinimizer> MakeLevenbergMarquardt(
    const MinimizerOptions &options, float relative_reduction_tolerance = 1e-6f) {
  LevenbergMarquardtMinimizerOptions lm;
  lm.base_options = options;
  lm.relative_reduction_tolerance = relative_reduction_tolerance;
  return std::make_unique<LevenbergMarquardtMinimizer>(lm);
}

/**
 * @brief AugmentedLagrangianMinimizerOptions whose inner solver has the settings
 *        of `lm` (damping, linear solver, tolerances); the budget fields
 *        (base_options.max_num_iterations, max_line_search_steps, real_time,
 *        reuse_structure) keep the augmented Lagrangian defaults.
 */
inline AugmentedLagrangianMinimizerOptions WithInnerSettings(
    const LevenbergMarquardtMinimizerOptions &lm) {
  AugmentedLagrangianMinimizerOptions options;
  const MinimizerOptions budget = options.base_options;
  static_cast<LevenbergMarquardtMinimizerOptions &>(options) = lm;
  options.base_options.max_num_iterations = budget.max_num_iterations;
  options.base_options.max_line_search_steps = budget.max_line_search_steps;
  options.base_options.real_time = budget.real_time;
  options.base_options.reuse_structure = budget.reuse_structure;
  return options;
}

/**
 * @brief A GaussNewtonMinimizer or LevenbergMarquardtMinimizer with `options`;
 *        Levenberg-Marquardt also with `relative_reduction_tolerance`.
 */
inline std::unique_ptr<Minimizer> MakeMinimizer(MinimizerKind kind, const MinimizerOptions &options,
                                                float relative_reduction_tolerance = 1e-6f) {
  if (kind == MinimizerKind::kGaussNewton) return std::make_unique<GaussNewtonMinimizer>(options);
  return MakeLevenbergMarquardt(options, relative_reduction_tolerance);
}

/**
 * @brief Options that run small problems to convergence: DenseLDLT, 50
 *        iterations, state and cost tolerances 1e-12.
 */
inline MinimizerOptions ConvergedSolveOptions() {
  MinimizerOptions options;
  options.max_num_iterations = 50;
  options.state_tolerance = 1e-12f;
  options.cost_tolerance = 1e-12f;
  options.sparse_linear_solver_type = SparseLinearSolverType::DenseLDLT;
  return options;
}

// ============================================================================
// Solver-selection helpers (driven by CUNLS_SOLVER env var)
// ============================================================================

/**
 * @brief Reads CUNLS_SOLVER from the environment and returns the matching
 *        solver type.  Defaults to BlockSparseCholesky, the library default
 *        (MinimizerOptions::sparse_linear_solver_type).
 *        Recognised values: "BlockSparseCholesky", "BlockSparsePCG", "cuDSS".
 */
inline SparseLinearSolverType SolverTypeFromEnv() {
  const char *s = std::getenv("CUNLS_SOLVER");
  if (s != nullptr && std::strcmp(s, "cuDSS") == 0) {
    return SparseLinearSolverType::cuDSS;
  }
  if (s != nullptr && std::strcmp(s, "BlockSparsePCG") == 0) {
    return SparseLinearSolverType::BlockSparsePCG;
  }
  return SparseLinearSolverType::BlockSparseCholesky;
}

/**
 * @brief Applies CUNLS_LINEAR_SYSTEM: with "SchurComplement", sets the Schur
 *        complement linear system (reduced system solved by
 *        BlockSparseCholesky); the
 *        caller then declares the landmarks
 *        (Problem::SetEliminatedStateBatches). Otherwise leaves `options`.
 * @return Whether the Schur complement is used.
 */
inline bool UseSchurComplementFromEnv(MinimizerOptions &options) {
  const char *s = std::getenv("CUNLS_LINEAR_SYSTEM");
  if (s == nullptr || std::strcmp(s, "SchurComplement") != 0) return false;
  options.linear_system = LinearSystemType::SchurComplement;
  return true;
}

/** @brief True when cunls was built with CUNLS_ENABLE_CUDSS=ON. */
#ifdef CUNLS_ENABLE_CUDSS
inline constexpr bool kCuDSSEnabled = true;
#else
inline constexpr bool kCuDSSEnabled = false;
#endif

/**
 * @brief Removes solver types this build cannot create (cuDSS when
 *        CUNLS_ENABLE_CUDSS=OFF) from a test parameter list.
 */
inline std::vector<SparseLinearSolverType> AvailableSolverTypes(
    std::vector<SparseLinearSolverType> types) {
  if (!kCuDSSEnabled) {
    types.erase(std::remove(types.begin(), types.end(), SparseLinearSolverType::cuDSS),
                types.end());
  }
  return types;
}

/**
 * @brief Solver ids of the typed minimizer tests.
 *
 * Id 0 is the cuDSS backend;
 * kBlockSparsePCGSolverId and kBlockSparseCholeskySolverId select
 * BlockSparsePCG and BlockSparseCholesky, which need no cuDSS.
 */
inline constexpr int kBlockSparsePCGSolverId = 2;
inline constexpr int kBlockSparseCholeskySolverId = 3;

/** @brief Solver id for tests that need a working sparse solver of any kind (the default). */
inline constexpr int kDefaultTestSolverId = kBlockSparseCholeskySolverId;

/** @brief Points @p options at the solver selected by @p solver_id. */
inline void ConfigureTestSolver(int solver_id, MinimizerOptions &options) {
  if (solver_id == kBlockSparsePCGSolverId) {
    options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparsePCG;
    return;
  }
  if (solver_id == kBlockSparseCholeskySolverId) {
    options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
    return;
  }
  options.sparse_linear_solver_type = SparseLinearSolverType::cuDSS;
  options.sparse_linear_solver_config.cudss_solver_options = {
      .nthreads = 1,
      .threading_lib_path = "",
  };
}

/** Reads CUNLS_PCG_BLOCK_SIZE; defaults to ``fallback`` if unset/invalid. */
inline int PCGBlockSizeFromEnv(int fallback) {
  const char *s = std::getenv("CUNLS_PCG_BLOCK_SIZE");
  if (s == nullptr) {
    return fallback;
  }
  int v = std::atoi(s);
  return (v >= 1 && v <= 16) ? v : fallback;
}

/** Reads CUNLS_PCG_MAX_ITER; defaults to ``fallback`` if unset/invalid. */
inline int PCGMaxIterFromEnv(int fallback) {
  const char *s = std::getenv("CUNLS_PCG_MAX_ITER");
  if (s == nullptr) {
    return fallback;
  }
  int v = std::atoi(s);
  return (v > 0) ? v : fallback;
}

/** Reads CUNLS_PCG_TOL; defaults to ``fallback`` if unset/invalid. */
inline float PCGTolFromEnv(float fallback) {
  const char *s = std::getenv("CUNLS_PCG_TOL");
  if (s == nullptr) {
    return fallback;
  }
  float v = static_cast<float>(std::atof(s));
  return (v > 0.f) ? v : fallback;
}

/** @brief Subproblems of `summary` that stopped for `reason` (0 when not determined). */
inline size_t NumStopped(const MinimizerSummary &summary, TerminationReason reason) {
  const auto r = static_cast<size_t>(reason);
  return r < summary.num_problems_by_reason.size() ? summary.num_problems_by_reason[r] : 0;
}

/** @brief Subproblems of `summary` that converged (IsConvergence) or had nothing to optimize. */
inline size_t NumConverged(const MinimizerSummary &summary) {
  size_t n = NumStopped(summary, TerminationReason::NoFreeStates);
  for (int r = 0; r < kNumTerminationReasons; ++r) {
    if (IsConvergence(static_cast<TerminationReason>(r))) {
      n += NumStopped(summary, static_cast<TerminationReason>(r));
    }
  }
  return n;
}

/** @brief Subproblems of `summary` that stopped on a non-finite cost or step. */
inline size_t NumNonFinite(const MinimizerSummary &summary) {
  return NumStopped(summary, TerminationReason::NonFiniteCost) +
         NumStopped(summary, TerminationReason::NonFiniteStep);
}

/** @brief Subproblems counted in `summary` (0 after a real-time call). */
inline size_t NumCounted(const MinimizerSummary &summary) {
  size_t n = 0;
  for (size_t c : summary.num_problems_by_reason) n += c;
  return n;
}

}  // namespace test_utils
}  // namespace cunls
