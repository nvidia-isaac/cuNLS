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
 * @file block_hessian_assembler_test.cpp
 * @brief Correctness and performance tests for Hessian assembly and storage.
 *
 * Two suites:
 *  - BlockHessianAssemblerTest checks the GPU-derived sparsity pattern and the
 *    assembled H and rhs, in both storage layouts, against a CPU oracle that
 *    contracts the same per-factor Jacobians,
 *  - HessianStorageTest checks the operations on scalar CSR and block BSR
 *    (diagonal, damping, SpMV, solvers) against each other.
 *
 * The oracles share no code with the GPU paths they validate, which matters:
 * both storage layouts run through one assembler, so comparing them against
 * each other cannot catch an error common to both.
 */

#include "cunls/minimizer/linear_system/block_hessian_assembler.h"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/cusparse_helper.h"
#include "cunls/common/device_vector.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/between/se3_between_factor_batch.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/reprojection_factor_batch.h"
#include "cunls/linear_solver/dense_cholesky_solver.h"
#include "cunls/linear_solver/dense_linear_solver.h"
#include "cunls/linear_solver/sparse_linear_solver.h"
#include "cunls/math/so_se_lie_math.h"
#include "cunls/minimizer/device_reduction.h"
#include "cunls/minimizer/linear_system/bsr_matrix.h"
#include "cunls/minimizer/linear_system/normal_equations.h"
#include "cunls/minimizer/linear_system/sparse_matrix.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/robustifier/huber_loss_function_batch.h"
#include "cunls/state/se3_state_batch.h"
#include "cunls/state/vector_state_batch.h"
#include "tests/bsr_expansion.h"
#include "tests/solver_matrix.h"
#include "tests/utils.h"

namespace cunls {
namespace {

// ============================================================================
// Harness
// ============================================================================

/** @brief dst = src on the device (dst resized). */
template <typename T>
void CopyDevice(cudaStream_t stream, const dvector<T> &src, dvector<T> &dst) {
  dst.resize(src.size());
  if (src.empty()) return;
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(T),
                                      cudaMemcpyDeviceToDevice, stream));
}

/**
 * @brief Backend that never solves and keeps the working matrix in H's own
 * layout.
 *
 * Analyze() copies the pattern it receives (CSR, or BSR when block patterns
 * are accepted) and exposes its values as MatrixStorage() with the identity
 * entry map, so NormalEquations::Factorize() -- the production path -- leaves
 * the scaled, damped and masked working matrix readable as a matrix.
 * Declining block patterns is what puts assembly on the scalar CSR path;
 * cuDSS is the only real backend that declines them and is absent when cunls
 * is built with CUNLS_ENABLE_CUDSS=OFF, so the comparisons use this instead.
 */
class CaptureSolver : public SparseLinearSolver {
 public:
  /** @param block_pattern Whether to accept block patterns (AcceptsBlockPattern()). */
  explicit CaptureSolver(bool block_pattern) : block_pattern_(block_pattern) {}

  bool AcceptsBlockPattern() const override { return block_pattern_; }
  bool Analyze(cudaStream_t stream, const Problem &, const SparsityPattern &pattern) override {
    if (pattern.csr != nullptr) {
      CopyDevice(stream, pattern.csr->row_offsets, csr_.row_offsets);
      CopyDevice(stream, pattern.csr->col_ids, csr_.col_ids);
      csr_.values.resize(pattern.csr->values.size());
      values_ = &csr_.values;
      return true;
    }
    const BSRSparseMatrix &matrix = *pattern.bsr;
    CopyDevice(stream, matrix.row_offsets, bsr_.row_offsets);
    CopyDevice(stream, matrix.col_ids, bsr_.col_ids);
    bsr_.values.resize(matrix.values.size());
    bsr_.block_size = matrix.block_size;
    bsr_.num_block_rows = matrix.num_block_rows;
    bsr_.max_tiles_per_row = matrix.max_tiles_per_row;
    values_ = &bsr_.values;
    return true;
  }
  SolverMatrixStorage MatrixStorage(cudaStream_t stream) override {
    if (values_ == nullptr) {
      return {};
    }
    if (!values_->empty()) {
      THROW_ON_CUDA_ERROR(
          cudaMemsetAsync(values_->data(), 0, values_->size() * sizeof(float), stream));
    }
    return {values_->data(), nullptr, nullptr};
  }
  bool Factorize(cudaStream_t, const int *) override { return true; }
  bool Solve(cudaStream_t, const dvector<float> &, dvector<float> &) override { return false; }

  /** @brief The working matrix in scalar storage (after Factorize()). */
  const CSRSparseMatrix &Csr() const { return csr_; }
  /** @brief The working matrix in block storage (after Factorize()). */
  const BSRSparseMatrix &Bsr() const { return bsr_; }

 private:
  bool block_pattern_;
  CSRSparseMatrix csr_;
  BSRSparseMatrix bsr_;
  dvector<float> *values_ = nullptr;  ///< The values of the layout Analyze() received.
};

/**
 * @brief One system assembly of Minimizer (internal::SetUpStructure +
 * internal::BuildSystem) and its outputs, so the assembly paths can be
 * compared on identical input.
 */
class SystemBuilder {
 public:
  /** @brief Builds with block storage (the default for a block-capable solver). */
  SystemBuilder() : SystemBuilder(MinimizerOptions(), true) {}

  /**
   * @brief Builds with the storage the solver of `options` selects: the
   * working LHS is captured in that layout (the real solver is only asked
   * whether it accepts block storage).
   */
  explicit SystemBuilder(const MinimizerOptions &options)
      : SystemBuilder(options, CreateSparseLinearSolver(options.sparse_linear_solver_type,
                                                        options.sparse_linear_solver_config)
                                   ->AcceptsBlockPattern()) {}

  /**
   * @brief Builds with scalar CSR storage.
   *
   * There is no switch for this: storage is chosen from the problem's tangent
   * dimensions and the solver's capability.  A CSR-only backend is how a
   * caller actually ends up on the scalar path, so that is what the
   * comparisons here exercise.
   */
  static SystemBuilder Scalar(const MinimizerOptions &options = MinimizerOptions()) {
    return SystemBuilder(options, false);
  }

  /** @brief Runs the structure setup + one system build (and the solver setup) and syncs. */
  void Build(cudaStream_t stream, Problem &problem) {
    internal::SetUpStructure(stream, problem, options_, state_ops_, system_);
    state_.Recreate(stream, problem);
    internal::BuildSystem(stream, problem, state_, options_, system_, scratch_);
    system_.step.resize(system_.rhs.size());
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  }

  /** @brief The working left-hand side (scaled, damped as declared) in block storage. */
  const BSRSparseMatrix &LhsBSR(cudaStream_t stream) {
    Equations().Factorize(stream, system_.modifications);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    return capture_->Bsr();
  }

  /** @brief The working left-hand side (scaled, damped as declared), as CSR. */
  const CSRSparseMatrix &HessianAsCSR(cudaStream_t stream) {
    Equations().Factorize(stream, system_.modifications);
    if (!Equations().UsesBlockStorage()) {
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      return capture_->Csr();
    }
    test_utils::ExpandBSRToCSR(stream, capture_->Bsr(), csr_mirror_, expand_scratch_);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    return csr_mirror_;
  }

  const dvector<float> &Rhs() const { return system_.rhs; }
  const dvector<float> &Residuals() const { return system_.residuals; }
  const PerFactorJacobians &FactorJacobians() const { return system_.factor_jacobians; }
  /**
   * @brief step^T H step against the undamped Hessian, the term
   * Levenberg-Marquardt's predicted reduction uses (H step on the device, the
   * dot product on the host).
   */
  float WeightedSquaredStep(cudaStream_t stream, const dvector<float> &step) {
    dvector<float> h_step;
    Equations().MultiplyHessian(stream, step, h_step);
    std::vector<float> a(step.size()), b(step.size());
    step.CopyToHost(a.data(), a.size());
    h_step.CopyToHost(b.data(), b.size());
    double out = 0.0;
    for (size_t i = 0; i < a.size(); ++i) out += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(out);
  }
  /** @brief The modifications the working matrix is written with (damping, mask, scale). */
  SystemModifications &Modifications() { return system_.modifications; }
  NormalEquations &Equations() { return static_cast<NormalEquations &>(*system_.linear_system); }
  bool UsesBlockStorage() const {
    return static_cast<const NormalEquations &>(*system_.linear_system).UsesBlockStorage();
  }

 private:
  SystemBuilder(const MinimizerOptions &options, bool block_storage) : options_(options) {
    auto capture = std::make_unique<CaptureSolver>(block_storage);
    capture_ = capture.get();
    system_.linear_system = std::make_unique<NormalEquations>(std::move(capture));
  }

  MinimizerOptions options_;
  CaptureSolver *capture_ = nullptr;  ///< Owned by the NormalEquations of system_.
  StateBatchOps state_ops_;
  internal::MinimizerSystem system_;
  internal::MinimizerScratch scratch_;
  MinimizerState state_;
  CSRSparseMatrix csr_mirror_;
  dvector<int> expand_scratch_;
};

/** @brief Host-side snapshot of an assembled system. */
struct SystemSnapshot {
  std::vector<int> row_offsets;
  std::vector<int> col_ids;
  std::vector<float> values;
  std::vector<float> rhs;
};

SystemSnapshot Snapshot(SystemBuilder &builder, cudaStream_t stream) {
  const CSRSparseMatrix &h = builder.HessianAsCSR(stream);
  SystemSnapshot out;
  out.row_offsets.resize(h.row_offsets.size());
  out.col_ids.resize(h.col_ids.size());
  out.values.resize(h.values.size());
  out.rhs.resize(builder.Rhs().size());
  h.row_offsets.CopyToHost(out.row_offsets.data(), out.row_offsets.size());
  h.col_ids.CopyToHost(out.col_ids.data(), out.col_ids.size());
  h.values.CopyToHost(out.values.data(), out.values.size());
  builder.Rhs().CopyToHost(out.rhs.data(), out.rhs.size());
  return out;
}

/** @brief Largest magnitude in a vector, used to set a relative tolerance. */
float MaxAbs(const std::vector<float> &v) {
  float m = 0.f;
  for (float x : v) {
    m = std::max(m, std::fabs(x));
  }
  return m;
}

// ============================================================================
// Problem builders
// ============================================================================

/** @brief Owns the device data behind a Problem for the lifetime of a test. */
struct VectorChainProblem {
  static constexpr int kDim = 4;

  std::vector<float> host_states;
  std::vector<Vector<kDim>> host_priors;
  dvector<float> states;
  dvector<Vector<kDim>> deltas;
  dvector<Vector<kDim>> priors;
  dvector<int> const_ids;
  std::unique_ptr<VectorStateBatch<kDim>> state_batch;
  std::unique_ptr<VectorBetweenFactorBatch<kDim>> between_batch;
  std::unique_ptr<PriorVectorFactorBatch<kDim>> prior_batch;
  std::vector<float *> between_pointers;
  std::vector<float *> prior_pointers;
  Problem problem;
};

/**
 * @brief Chain of `num_blocks` vector states with between + prior factors.
 *
 * @param num_blocks Number of states.
 * @param constant_indices States held constant (may be empty).
 * @param repeat_block When true, every between factor references the same
 *        state on both sides, exercising the accumulate-twice path.
 * @param stride Gap between the two blocks a between factor joins; larger
 *        values keep the block and factor counts but change the connectivity.
 */
std::unique_ptr<VectorChainProblem> MakeVectorChain(int num_blocks,
                                                    const std::vector<int> &constant_indices,
                                                    bool repeat_block = false, int stride = 1) {
  constexpr int kDim = VectorChainProblem::kDim;
  auto data = std::make_unique<VectorChainProblem>();
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  std::vector<float> &host_states = data->host_states;
  host_states.resize(num_blocks * kDim);
  for (float &x : host_states) {
    x = dist(rng);
  }
  data->states.resize(host_states.size());
  data->states.CopyFromHost(host_states.data(), host_states.size());

  const int num_between = num_blocks - 1;
  std::vector<Vector<kDim>> host_deltas(num_between);
  for (auto &d : host_deltas) {
    for (int k = 0; k < kDim; k++) {
      d[k] = dist(rng);
    }
  }
  data->deltas.resize(host_deltas.size());
  data->deltas.CopyFromHost(host_deltas.data(), host_deltas.size());

  std::vector<Vector<kDim>> &host_priors = data->host_priors;
  host_priors.resize(num_blocks);
  for (auto &p : host_priors) {
    for (int k = 0; k < kDim; k++) {
      p[k] = dist(rng);
    }
  }
  data->priors.resize(host_priors.size());
  data->priors.CopyFromHost(host_priors.data(), host_priors.size());

  if (constant_indices.empty()) {
    data->state_batch = std::make_unique<VectorStateBatch<kDim>>(data->states.data(), num_blocks);
    data->state_batch->SetNumActiveStates(data->state_batch->Capacity(),
                                          data->state_batch->ConstCapacity());
  } else {
    data->const_ids.resize(constant_indices.size());
    data->const_ids.CopyFromHost(constant_indices.data(), constant_indices.size());
    data->state_batch = std::make_unique<VectorStateBatch<kDim>>(
        data->states.data(), num_blocks, data->const_ids.data(), constant_indices.size());
    data->state_batch->SetNumActiveStates(data->state_batch->Capacity(),
                                          data->state_batch->ConstCapacity());
  }

  data->between_batch =
      std::make_unique<VectorBetweenFactorBatch<kDim>>(data->deltas.data(), num_between);
  data->between_batch->SetNumActiveFactors(data->between_batch->Capacity());
  data->prior_batch =
      std::make_unique<PriorVectorFactorBatch<kDim>>(data->priors.data(), num_blocks);
  data->prior_batch->SetNumActiveFactors(data->prior_batch->Capacity());

  for (int i = 0; i < num_between; i++) {
    float *left = data->states.data() + static_cast<size_t>(i) * kDim;
    const int right_index = repeat_block ? i : (i + stride) % num_blocks;
    float *right = data->states.data() + static_cast<size_t>(right_index) * kDim;
    data->between_pointers.push_back(left);
    data->between_pointers.push_back(right);
  }
  for (int i = 0; i < num_blocks; i++) {
    data->prior_pointers.push_back(data->states.data() + static_cast<size_t>(i) * kDim);
  }

  data->problem.AddStateBatch(data->state_batch.get());
  data->problem.AddFactorBatch(data->between_batch.get(), data->between_pointers);
  data->problem.AddFactorBatch(data->prior_batch.get(), data->prior_pointers);
  return data;
}

/** @brief Owns the device data behind a mixed-tangent-dimension Problem. */
struct MixedDimProblem {
  dvector<float> states_a;
  dvector<float> states_b;
  dvector<Vector<3>> priors_a;
  dvector<Vector<6>> priors_b;
  std::unique_ptr<VectorStateBatch<3>> batch_a;
  std::unique_ptr<VectorStateBatch<6>> batch_b;
  std::unique_ptr<PriorVectorFactorBatch<3>> prior_a;
  std::unique_ptr<PriorVectorFactorBatch<6>> prior_b;
  std::vector<float *> pointers_a;
  std::vector<float *> pointers_b;
  Problem problem;
};

/** @brief Two state batches with different tangent dims in one problem. */
std::unique_ptr<MixedDimProblem> MakeMixedDim(int count) {
  auto data = std::make_unique<MixedDimProblem>();
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  std::vector<float> host_a(count * 3);
  std::vector<float> host_b(count * 6);
  for (float &x : host_a) {
    x = dist(rng);
  }
  for (float &x : host_b) {
    x = dist(rng);
  }
  data->states_a.resize(host_a.size());
  data->states_a.CopyFromHost(host_a.data(), host_a.size());
  data->states_b.resize(host_b.size());
  data->states_b.CopyFromHost(host_b.data(), host_b.size());

  std::vector<Vector<3>> pa(count);
  std::vector<Vector<6>> pb(count);
  for (int i = 0; i < count; i++) {
    for (int k = 0; k < 3; k++) {
      pa[i][k] = dist(rng);
    }
    for (int k = 0; k < 6; k++) {
      pb[i][k] = dist(rng);
    }
  }
  data->priors_a.resize(pa.size());
  data->priors_a.CopyFromHost(pa.data(), pa.size());
  data->priors_b.resize(pb.size());
  data->priors_b.CopyFromHost(pb.data(), pb.size());

  data->batch_a = std::make_unique<VectorStateBatch<3>>(data->states_a.data(), count);
  data->batch_a->SetNumActiveStates(data->batch_a->Capacity(), data->batch_a->ConstCapacity());
  data->batch_b = std::make_unique<VectorStateBatch<6>>(data->states_b.data(), count);
  data->batch_b->SetNumActiveStates(data->batch_b->Capacity(), data->batch_b->ConstCapacity());
  data->prior_a = std::make_unique<PriorVectorFactorBatch<3>>(data->priors_a.data(), count);
  data->prior_a->SetNumActiveFactors(data->prior_a->Capacity());
  data->prior_b = std::make_unique<PriorVectorFactorBatch<6>>(data->priors_b.data(), count);
  data->prior_b->SetNumActiveFactors(data->prior_b->Capacity());

  for (int i = 0; i < count; i++) {
    data->pointers_a.push_back(data->states_a.data() + static_cast<size_t>(i) * 3);
    data->pointers_b.push_back(data->states_b.data() + static_cast<size_t>(i) * 6);
  }

  data->problem.AddStateBatch(data->batch_a.get());
  data->problem.AddStateBatch(data->batch_b.get());
  data->problem.AddFactorBatch(data->prior_a.get(), data->pointers_a);
  data->problem.AddFactorBatch(data->prior_b.get(), data->pointers_b);
  return data;
}

/** @brief Owns the device data behind an SE3 pose-graph Problem. */
struct PoseGraphProblem {
  dvector<SE3Transform> poses;
  dvector<SE3Transform> deltas;
  dvector<int> const_ids;
  std::unique_ptr<SE3StateBatch> pose_batch;
  std::unique_ptr<SE3BetweenFactorBatch> between_batch;
  std::vector<float *> pointers;
  Problem problem;
};

/** @brief Random SE3 poses joined by consecutive between factors. */
std::unique_ptr<PoseGraphProblem> MakePoseGraph(int num_poses, bool fix_first_pose) {
  auto data = std::make_unique<PoseGraphProblem>();
  CudaStream stream;
  std::mt19937 rng(23);
  std::uniform_real_distribution<float> rot(-0.4f, 0.4f);
  std::uniform_real_distribution<float> trans(-2.f, 2.f);

  auto random_transforms = [&](int count, dvector<SE3Transform> &out) {
    std::vector<Vector<6>> twists(count);
    for (auto &t : twists) {
      for (int k = 0; k < 3; k++) {
        t[k] = rot(rng);
      }
      for (int k = 3; k < 6; k++) {
        t[k] = trans(rng);
      }
    }
    dvector<Vector<6>> twists_device(count);
    twists_device.CopyFromHost(twists.data(), twists.size());
    out.resize(count);
    ComputeExpSE3(stream.GetStream(), reinterpret_cast<const float *>(twists_device.data()), 6, 4,
                  16, count, reinterpret_cast<float *>(out.data()));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  };

  random_transforms(num_poses, data->poses);
  random_transforms(num_poses - 1, data->deltas);

  if (fix_first_pose) {
    std::vector<int> ids{0};
    data->const_ids.resize(1);
    data->const_ids.CopyFromHost(ids.data(), 1);
    data->pose_batch = std::make_unique<SE3StateBatch>(
        reinterpret_cast<const float *>(data->poses.data()), num_poses, data->const_ids.data(), 1);
    data->pose_batch->SetNumActiveStates(data->pose_batch->Capacity(),
                                         data->pose_batch->ConstCapacity());
  } else {
    data->pose_batch = std::make_unique<SE3StateBatch>(
        reinterpret_cast<const float *>(data->poses.data()), num_poses);
    data->pose_batch->SetNumActiveStates(data->pose_batch->Capacity(),
                                         data->pose_batch->ConstCapacity());
  }

  data->between_batch = std::make_unique<SE3BetweenFactorBatch>(data->deltas.data(), num_poses - 1);
  data->between_batch->SetNumActiveFactors(data->between_batch->Capacity());

  auto *base = reinterpret_cast<float *>(data->poses.data());
  for (int i = 0; i + 1 < num_poses; i++) {
    data->pointers.push_back(base + static_cast<size_t>(i) * 16);
    data->pointers.push_back(base + static_cast<size_t>(i + 1) * 16);
  }

  data->problem.AddStateBatch(data->pose_batch.get());
  data->problem.AddFactorBatch(data->between_batch.get(), data->pointers);
  return data;
}

/** @brief Owns the device data behind a small bundle-adjustment Problem. */
struct BundleProblem {
  dvector<SE3Transform> poses;
  dvector<float> points;
  dvector<Vector<2>> observations;
  std::unique_ptr<SE3StateBatch> pose_batch;
  std::unique_ptr<VectorStateBatch<3>> point_batch;
  std::unique_ptr<ReprojectionFactorBatch> reprojection_batch;
  std::unique_ptr<HuberLossFunctionBatch> huber;
  std::vector<float *> pointers;
  Problem problem;
};

/**
 * @brief Reprojection factors over 6-dof poses and 3-dof points.
 *
 * Mixes tangent dims *inside* a single factor (6 + 3), which the vector
 * problems above cannot exercise.
 */
std::unique_ptr<BundleProblem> MakeBundle(int num_poses, int num_points, bool robust_loss) {
  auto data = std::make_unique<BundleProblem>();
  CudaStream stream;
  std::mt19937 rng(31);
  std::uniform_real_distribution<float> small(-0.15f, 0.15f);
  std::uniform_real_distribution<float> obs_noise(-0.02f, 0.02f);

  std::vector<Vector<6>> twists(num_poses);
  for (auto &t : twists) {
    for (int k = 0; k < 6; k++) {
      t[k] = small(rng);
    }
  }
  dvector<Vector<6>> twists_device(num_poses);
  twists_device.CopyFromHost(twists.data(), twists.size());
  data->poses.resize(num_poses);
  ComputeExpSE3(stream.GetStream(), reinterpret_cast<const float *>(twists_device.data()), 6, 4, 16,
                num_poses, reinterpret_cast<float *>(data->poses.data()));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));

  // Points sit well in front of the cameras so every projection is valid.
  std::vector<float> host_points(num_points * 3);
  std::uniform_real_distribution<float> lateral(-1.f, 1.f);
  std::uniform_real_distribution<float> depth(4.f, 8.f);
  for (int i = 0; i < num_points; i++) {
    host_points[i * 3 + 0] = lateral(rng);
    host_points[i * 3 + 1] = lateral(rng);
    host_points[i * 3 + 2] = depth(rng);
  }
  data->points.resize(host_points.size());
  data->points.CopyFromHost(host_points.data(), host_points.size());

  std::vector<Vector<2>> host_obs;
  auto *pose_base = reinterpret_cast<float *>(data->poses.data());
  for (int p = 0; p < num_points; p++) {
    for (int c = 0; c < num_poses; c++) {
      float x = host_points[p * 3 + 0];
      float y = host_points[p * 3 + 1];
      float z = host_points[p * 3 + 2];
      host_obs.push_back({x / z + obs_noise(rng), y / z + obs_noise(rng)});
      data->pointers.push_back(pose_base + static_cast<size_t>(c) * 16);
      data->pointers.push_back(data->points.data() + static_cast<size_t>(p) * 3);
    }
  }
  data->observations.resize(host_obs.size());
  data->observations.CopyFromHost(host_obs.data(), host_obs.size());

  data->pose_batch = std::make_unique<SE3StateBatch>(
      reinterpret_cast<const float *>(data->poses.data()), num_poses);
  data->pose_batch->SetNumActiveStates(data->pose_batch->Capacity(),
                                       data->pose_batch->ConstCapacity());
  data->point_batch = std::make_unique<VectorStateBatch<3>>(data->points.data(), num_points);
  data->point_batch->SetNumActiveStates(data->point_batch->Capacity(),
                                        data->point_batch->ConstCapacity());
  data->reprojection_batch =
      std::make_unique<ReprojectionFactorBatch>(data->observations.data(), host_obs.size());
  data->reprojection_batch->SetNumActiveFactors(data->reprojection_batch->Capacity());

  data->problem.AddStateBatch(data->pose_batch.get());
  data->problem.AddStateBatch(data->point_batch.get());
  if (robust_loss) {
    data->huber = std::make_unique<HuberLossFunctionBatch>(0.02f);
    data->problem.AddFactorBatch(data->reprojection_batch.get(), data->huber.get(), data->pointers);
  } else {
    data->problem.AddFactorBatch(data->reprojection_batch.get(), data->pointers);
  }
  return data;
}

// ============================================================================
// Structure oracle
// ============================================================================

/** @brief Host-computed CSR sparsity pattern. */
struct ReferenceStructure {
  std::vector<int> row_offsets;
  std::vector<int> col_ids;
  /// Per residual batch: the global column of each (factor, block) slot, -1
  /// when the block is a constant state.
  std::vector<std::vector<int>> factor_columns;
  int num_cols = 0;
};

/**
 * @brief Independent CPU reference for the Hessian sparsity pattern.
 *
 * Both assembly paths now share HessianStructureBuilder, so comparing them
 * against each other can no longer catch a structure bug.  This is a
 * deliberately naive transcription of the definition — resolve every factor's
 * state pointers to global columns, collect the distinct block pairs in an
 * ordered set, expand each tile — so it shares no code with the GPU sort and
 * segmentation it validates.
 */
ReferenceStructure BuildReferenceStructure(const Problem &problem) {
  struct BatchDesc {
    const float *base = nullptr;
    int ambient = 0;
    int tangent = 0;
    int num_blocks = 0;
    std::vector<int> col_of_block;
  };

  std::vector<BatchDesc> descs;
  int last_col = 0;
  for (const auto *state_batch : problem.GetStateBatches()) {
    BatchDesc d;
    d.base = state_batch->StateDevicePtr(0);
    d.ambient = static_cast<int>(state_batch->AmbientSize());
    d.tangent = static_cast<int>(state_batch->TangentSize());
    d.num_blocks = static_cast<int>(state_batch->NumActiveStates());

    std::vector<int> const_ids(state_batch->NumConstStates());
    if (!const_ids.empty()) {
      THROW_ON_CUDA_ERROR(cudaMemcpy(const_ids.data(), state_batch->ConstStateIds(),
                                     const_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    }
    std::vector<bool> is_const(d.num_blocks, false);
    for (int id : const_ids) {
      if (id >= 0 && id < d.num_blocks) {
        is_const[id] = true;
      }
    }

    d.col_of_block.assign(d.num_blocks, -1);
    for (int j = 0; j < d.num_blocks; j++) {
      if (!is_const[j]) {
        d.col_of_block[j] = last_col;
        last_col += d.tangent;
      }
    }
    descs.push_back(std::move(d));
  }

  ReferenceStructure out;
  out.num_cols = last_col;

  std::vector<int> tangent_at_col(last_col, 0);
  for (const BatchDesc &d : descs) {
    for (int j = 0; j < d.num_blocks; j++) {
      if (d.col_of_block[j] >= 0) {
        for (int k = 0; k < d.tangent; k++) {
          tangent_at_col[d.col_of_block[j] + k] = d.tangent;
        }
      }
    }
  }

  // Mirrors the tangent-dim guard the resolve kernel applies.
  auto resolve = [&](const float *ptr, int declared_tangent) -> int {
    for (const BatchDesc &d : descs) {
      ptrdiff_t diff = ptr - d.base;
      if (diff >= 0 && diff < static_cast<ptrdiff_t>(d.num_blocks) * d.ambient) {
        if (d.tangent != declared_tangent) {
          return -1;
        }
        return d.col_of_block[diff / d.ambient];
      }
    }
    return -1;
  };

  std::set<std::pair<int, int>> pairs;
  const auto &residual_batches = problem.GetResidualBatches();
  out.factor_columns.resize(residual_batches.size());
  for (size_t i = 0; i < residual_batches.size(); i++) {
    const std::vector<float *> &state_pointers = problem.HostStatePointers(i);
    const auto *factor_batch = residual_batches[i].GetFactorBatch();
    auto block_sizes = factor_batch->StateSizes();
    const size_t nb = block_sizes.size();
    for (size_t f = 0; f < factor_batch->NumActiveFactors(); f++) {
      std::vector<int> cols;
      for (size_t b = 0; b < nb; b++) {
        int col = resolve(state_pointers[f * nb + b], static_cast<int>(block_sizes[b]));
        out.factor_columns[i].push_back(col);
        if (col >= 0) {
          cols.push_back(col);
        }
      }
      for (int a : cols) {
        for (int b : cols) {
          pairs.emplace(a, b);
        }
      }
    }
  }

  // Expand: within a block row the tiles sit side by side in column order.
  std::vector<int> row_counts(last_col, 0);
  std::vector<int> write_offsets;
  write_offsets.reserve(pairs.size());
  int prev_row = -1;
  int cursor = 0;
  for (const auto &p : pairs) {
    if (p.first != prev_row) {
      cursor = 0;
      prev_row = p.first;
    }
    write_offsets.push_back(cursor);
    cursor += tangent_at_col[p.second];
    for (int i = 0; i < tangent_at_col[p.first]; i++) {
      row_counts[p.first + i] += tangent_at_col[p.second];
    }
  }

  out.row_offsets.assign(last_col + 1, 0);
  for (int r = 0; r < last_col; r++) {
    out.row_offsets[r + 1] = out.row_offsets[r] + row_counts[r];
  }
  out.col_ids.assign(out.row_offsets.back(), -1);

  size_t k = 0;
  for (const auto &p : pairs) {
    const int height = tangent_at_col[p.first];
    const int width = tangent_at_col[p.second];
    for (int i = 0; i < height; i++) {
      for (int j = 0; j < width; j++) {
        out.col_ids[out.row_offsets[p.first + i] + write_offsets[k] + j] = p.second + j;
      }
    }
    k++;
  }
  return out;
}

/**
 * @brief Host reference for the assembled normal equations.
 *
 * Contracts the very same per-factor Jacobian blocks the GPU kernel reads, but
 * with plain nested loops into a dense-per-row map, so it shares no addressing
 * or accumulation logic with the code it checks.  Constant states are
 * dropped exactly as the kernel drops them.
 *
 * @param problem The optimization problem.
 * @param jacobians Per-factor dense Jacobian blocks, read back from the device.
 * @param residuals Residual vector, read back from the device.
 * @param structure Sparsity pattern the values must be laid out against.
 * @param[out] values CSR values of H.
 * @param[out] rhs Right-hand side -J^T r.
 */
void ComputeReferenceSystem(const Problem &problem, const std::vector<float> &jacobians,
                            const std::vector<float> &residuals,
                            const ReferenceStructure &structure, std::vector<float> &values,
                            std::vector<float> &rhs) {
  values.assign(structure.col_ids.size(), 0.f);
  rhs.assign(structure.num_cols, 0.f);

  // (row, col) -> index into values, built once from the reference pattern.
  std::map<std::pair<int, int>, size_t> slot;
  for (int row = 0; row + 1 < static_cast<int>(structure.row_offsets.size()); row++) {
    for (int k = structure.row_offsets[row]; k < structure.row_offsets[row + 1]; k++) {
      slot[{row, structure.col_ids[k]}] = static_cast<size_t>(k);
    }
  }

  size_t jacobian_cursor = 0;
  size_t residual_cursor = 0;
  const auto &residual_batches = problem.GetResidualBatches();
  for (size_t i = 0; i < residual_batches.size(); i++) {
    const auto *factor_batch = residual_batches[i].GetFactorBatch();
    const auto block_sizes = factor_batch->StateSizes();
    const size_t num_blocks = block_sizes.size();
    const size_t residual_dim = factor_batch->ResidualsSize();
    const size_t tangent_dim = std::accumulate(block_sizes.begin(), block_sizes.end(), size_t(0));

    const std::vector<int> &columns = structure.factor_columns[i];
    for (size_t f = 0; f < factor_batch->NumActiveFactors(); f++) {
      const float *J = jacobians.data() + jacobian_cursor + f * residual_dim * tangent_dim;
      const float *r = residuals.data() + residual_cursor + f * residual_dim;

      // Local tangent index -> global column, or -1 for a constant state.
      std::vector<int> global(tangent_dim, -1);
      size_t cursor = 0;
      for (size_t b = 0; b < num_blocks; b++) {
        const int base = columns[f * num_blocks + b];
        for (size_t k = 0; k < block_sizes[b]; k++, cursor++) {
          global[cursor] = base < 0 ? -1 : base + static_cast<int>(k);
        }
      }

      for (size_t p = 0; p < tangent_dim; p++) {
        if (global[p] < 0) {
          continue;
        }
        double b_acc = 0.0;
        for (size_t k = 0; k < residual_dim; k++) {
          b_acc += static_cast<double>(J[k * tangent_dim + p]) * r[k];
        }
        rhs[global[p]] -= static_cast<float>(b_acc);

        for (size_t q = 0; q < tangent_dim; q++) {
          if (global[q] < 0) {
            continue;
          }
          double h_acc = 0.0;
          for (size_t k = 0; k < residual_dim; k++) {
            h_acc += static_cast<double>(J[k * tangent_dim + p]) * J[k * tangent_dim + q];
          }
          values[slot.at({global[p], global[q]})] += static_cast<float>(h_acc);
        }
      }
    }
    jacobian_cursor += factor_batch->NumActiveFactors() * residual_dim * tangent_dim;
    residual_cursor += factor_batch->NumActiveFactors() * residual_dim;
  }
}

/**
 * @brief Asserts the assembled H and rhs match the CPU oracle.
 *
 * Structure is compared exactly; values to `rel_tol` relative to the largest
 * entry, which is the right scale here because both sides sum the same products
 * in a different order, so the error is bounded by the largest partial sum
 * rather than by each entry's own magnitude.
 */
void ExpectMatchesReference(Problem &problem, float rel_tol = 1e-5f) {
  ReferenceStructure structure = BuildReferenceStructure(problem);
  // Both layouts against the oracle: scalar CSR (a CSR-only backend) and block
  // storage when the problem qualifies for it, expanded to CSR.
  for (const bool block_layout : {false, true}) {
    SCOPED_TRACE(block_layout ? "block layout" : "scalar layout");
    CudaStream stream;
    SystemBuilder builder = block_layout ? SystemBuilder() : SystemBuilder::Scalar();
    builder.Build(stream.GetStream(), problem);
    SystemSnapshot actual = Snapshot(builder, stream.GetStream());

    std::vector<float> jacobians(builder.FactorJacobians().size());
    std::vector<float> residuals(builder.Residuals().size());
    builder.FactorJacobians().CopyToHost(jacobians.data(), jacobians.size());
    builder.Residuals().CopyToHost(residuals.data(), residuals.size());
    std::vector<float> expected_values;
    std::vector<float> expected_rhs;
    ComputeReferenceSystem(problem, jacobians, residuals, structure, expected_values, expected_rhs);

    ASSERT_EQ(structure.row_offsets, actual.row_offsets);
    ASSERT_EQ(structure.col_ids, actual.col_ids);
    ASSERT_EQ(expected_values.size(), actual.values.size());
    ASSERT_EQ(expected_rhs.size(), actual.rhs.size());

    const float h_tol = rel_tol * std::max(MaxAbs(expected_values), 1e-6f);
    for (size_t i = 0; i < expected_values.size(); i++) {
      ASSERT_NEAR(expected_values[i], actual.values[i], h_tol) << "Hessian mismatch at nnz " << i;
    }
    const float b_tol = rel_tol * std::max(MaxAbs(expected_rhs), 1e-6f);
    for (size_t i = 0; i < expected_rhs.size(); i++) {
      ASSERT_NEAR(expected_rhs[i], actual.rhs[i], b_tol) << "RHS mismatch at " << i;
    }
  }
}

// ============================================================================
// Storage-layout tests
// ============================================================================

/**
 * @brief Checks the BSR diagonal operations against their CSR counterparts.
 *
 * These two are what Levenberg-Marquardt applies to the LHS on every
 * iteration, and the assembly-equivalence tests above never damp, so nothing
 * else covers them.
 */
TEST(HessianStorageTest, BlockDiagonalOpsMatchScalar) {
  auto data = MakeBundle(8, 200, /*robust_loss=*/false);
  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder scalar = SystemBuilder::Scalar();
  scalar.Build(s, data->problem);
  SystemBuilder block;
  block.Build(s, data->problem);
  ASSERT_TRUE(block.UsesBlockStorage());

  // 1. Diagonal extraction.
  dvector<float> csr_diag;
  dvector<float> bsr_diag;
  scalar.Equations().HessianDiagonal(s, csr_diag);
  block.Equations().HessianDiagonal(s, bsr_diag);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  std::vector<float> expected_diag(csr_diag.size());
  std::vector<float> actual_diag(bsr_diag.size());
  csr_diag.CopyToHost(expected_diag.data(), expected_diag.size());
  bsr_diag.CopyToHost(actual_diag.data(), actual_diag.size());
  ASSERT_EQ(expected_diag.size(), actual_diag.size());
  const float diag_tol = 1e-5f * std::max(MaxAbs(expected_diag), 1e-6f);
  for (size_t i = 0; i < expected_diag.size(); i++) {
    ASSERT_NEAR(expected_diag[i], actual_diag[i], diag_tol) << "diagonal mismatch at " << i;
  }

  // 2. Damped system, exactly as LM declares it.
  constexpr float kLambda = 0.017f;
  for (float &v : expected_diag) v *= kLambda;
  dvector<float> damping(expected_diag.size());
  damping.CopyFromHost(expected_diag.data(), expected_diag.size());
  scalar.Modifications().damping = &damping;
  block.Modifications().damping = &damping;

  SystemSnapshot expected = Snapshot(scalar, s);
  SystemSnapshot actual = Snapshot(block, s);
  ASSERT_EQ(expected.values.size(), actual.values.size());
  const float tol = 1e-5f * std::max(MaxAbs(expected.values), 1e-6f);
  for (size_t i = 0; i < expected.values.size(); i++) {
    ASSERT_NEAR(expected.values[i], actual.values[i], tol) << "damped LHS mismatch at nnz " << i;
  }
}

/**
 * @brief The PCG solver must behave identically on the two storage layouts.
 *
 * Same matrix, same right-hand side, same preconditioner -- so the solution and
 * the iteration count should match.  A divergence here points at the block
 * SpMV or the block-Jacobi tile gather rather than at assembly.
 *
 * The tolerance is one this preconditioner actually reaches on a pose graph.
 * Asking for more only drives both solvers into the iteration cap, where the
 * counts match trivially and the comparison stops testing anything.
 */
TEST(HessianStorageTest, PcgAgreesBetweenStorages) {
  auto data = MakePoseGraph(2048, /*fix_first_pose=*/true);
  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder block;
  block.Build(s, data->problem);
  ASSERT_TRUE(block.UsesBlockStorage());

  CSRSparseMatrix csr;
  dvector<int> expand_scratch;
  test_utils::ExpandBSRToCSR(s, block.LhsBSR(s), csr, expand_scratch);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  const size_t n = block.Rhs().size();
  dvector<float> rhs(n);
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(rhs.data(), block.Rhs().data(), n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));

  BlockSparsePCGOptions pcg_options;
  pcg_options.block_size = 6;
  pcg_options.max_iterations = 500;
  pcg_options.relative_tolerance = 1e-3f;

  dvector<float> x_csr(n);
  dvector<float> x_bsr(n);

  BlockSparsePCGSolver csr_solver(pcg_options);
  ASSERT_TRUE(test_utils::Analyze(s, csr_solver, data->problem, csr));
  ASSERT_TRUE(test_utils::SolveMatrix(s, csr_solver, csr, rhs, x_csr));

  BlockSparsePCGSolver bsr_solver(pcg_options);
  ASSERT_TRUE(test_utils::Analyze(s, bsr_solver, data->problem, block.LhsBSR(s)));
  ASSERT_TRUE(test_utils::SolveMatrix(s, bsr_solver, block.LhsBSR(s), rhs, x_bsr));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  std::vector<float> a(n);
  std::vector<float> b(n);
  x_csr.CopyToHost(a.data(), n);
  x_bsr.CopyToHost(b.data(), n);

  // Both must stop on the residual test, not on the cap -- otherwise the counts
  // agree only because they were clamped to the same number.
  ASSERT_LT(csr_solver.LastIterations(), pcg_options.max_iterations);
  ASSERT_LT(bsr_solver.LastIterations(), pcg_options.max_iterations);

  // Near-equal iteration counts mean the two are tracking the same recurrence.
  // Not exactly equal: the block SpMV sums each row in a different order, so the
  // residual differs in its last bits and can cross the threshold an iteration
  // early or late.  A real fault in the SpMV or the tile gather changes the
  // count by far more than this, or stops it converging at all.
  EXPECT_NEAR(csr_solver.LastIterations(), bsr_solver.LastIterations(), 2);

  // The solutions themselves only agree to the level PCG was asked for: it stops
  // on a relative residual, so the reordered block SpMV moves x within that ball.
  const float tol = 1e-3f * std::max(MaxAbs(a), 1e-6f);
  for (size_t i = 0; i < n; i++) {
    ASSERT_NEAR(a[i], b[i], tol) << "solution mismatch at " << i;
  }
}

/**
 * @brief One PCG iteration must be bit-comparable across storage layouts.
 *
 * After a single iteration the iterate depends only on the preconditioner and
 * one SpMV, so this separates a bad block-Jacobi tile gather (which would show
 * up here) from ordinary float divergence accumulating over many iterations.
 */
TEST(HessianStorageTest, FirstPcgIterationAgreesBetweenStorages) {
  auto data = MakePoseGraph(1024, /*fix_first_pose=*/true);
  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder block;
  block.Build(s, data->problem);
  ASSERT_TRUE(block.UsesBlockStorage());

  // Feed both solvers the *same* matrix, so only the reader differs.
  CSRSparseMatrix csr;
  dvector<int> expand_scratch;
  test_utils::ExpandBSRToCSR(s, block.LhsBSR(s), csr, expand_scratch);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  const size_t n = block.Rhs().size();
  dvector<float> rhs(n);
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(rhs.data(), block.Rhs().data(), n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));

  BlockSparsePCGOptions pcg_options;
  pcg_options.block_size = 6;
  pcg_options.max_iterations = 1;
  pcg_options.check_period = 1;

  dvector<float> x_csr(n);
  dvector<float> x_bsr(n);
  BlockSparsePCGSolver csr_solver(pcg_options);
  ASSERT_TRUE(test_utils::Analyze(s, csr_solver, data->problem, csr));
  ASSERT_TRUE(test_utils::SolveMatrix(s, csr_solver, csr, rhs, x_csr));

  BlockSparsePCGSolver bsr_solver(pcg_options);
  ASSERT_TRUE(test_utils::Analyze(s, bsr_solver, data->problem, block.LhsBSR(s)));
  ASSERT_TRUE(test_utils::SolveMatrix(s, bsr_solver, block.LhsBSR(s), rhs, x_bsr));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  std::vector<float> a(n);
  std::vector<float> b(n);
  x_csr.CopyToHost(a.data(), n);
  x_bsr.CopyToHost(b.data(), n);

  const float tol = 1e-6f * std::max(MaxAbs(a), 1e-6f);
  for (size_t i = 0; i < n; i++) {
    ASSERT_NEAR(a[i], b[i], tol) << "first iterate mismatch at " << i;
  }
}

/**
 * @brief `step^T H step` must agree across storage layouts.
 *
 * Levenberg-Marquardt divides by this to form rho, so an error here does not
 * corrupt the solution directly -- it corrupts the accept/reject decision, and
 * the minimizer walks off to a worse answer while every matrix-level test still
 * passes.
 */
TEST(HessianStorageTest, WeightedSquaredStepAgreesBetweenStorages) {
  auto data = MakeBundle(8, 300, /*robust_loss=*/false);
  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder scalar = SystemBuilder::Scalar();
  scalar.Build(s, data->problem);
  SystemBuilder block;
  block.Build(s, data->problem);
  ASSERT_TRUE(block.UsesBlockStorage());

  const size_t n = scalar.Rhs().size();
  std::vector<float> host_step(n);
  std::mt19937 rng(97);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (float &v : host_step) {
    v = dist(rng);
  }
  dvector<float> step(n);
  step.CopyFromHost(host_step.data(), n);

  const float expected = scalar.WeightedSquaredStep(s, step);
  const float actual = block.WeightedSquaredStep(s, step);
  EXPECT_NEAR(expected, actual, 1e-4f * std::max(std::fabs(expected), 1.f));
}

/**
 * @brief One builder reused across problems must not carry structure over.
 *
 * Regression test.  The BSR copy originally skipped the structure whenever the
 * destination's sizes already matched, so a second problem with the same block
 * and tile counts but different connectivity inherited the first one's column
 * indices.  Every matrix-level equivalence test still passed -- the damage only
 * showed up as Levenberg-Marquardt converging to worse costs on a dataset of
 * many similarly-sized problems.
 */
TEST(HessianStorageTest, ReusedBuilderRebuildsStructurePerProblem) {
  // Same block count and same factor count, different connectivity: a chain
  // versus a pairing that skips two.
  auto chain = MakeVectorChain(32, {});
  auto skipped = MakeVectorChain(32, {}, /*repeat_block=*/false, /*stride=*/3);
  ASSERT_TRUE(chain->problem.CheckConsistency());
  ASSERT_TRUE(skipped->problem.CheckConsistency());

  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder fresh;
  fresh.Build(s, skipped->problem);
  SystemSnapshot expected = Snapshot(fresh, s);

  SystemBuilder reused;
  reused.Build(s, chain->problem);
  reused.Build(s, skipped->problem);
  SystemSnapshot actual = Snapshot(reused, s);

  EXPECT_EQ(expected.row_offsets, actual.row_offsets);
  EXPECT_EQ(expected.col_ids, actual.col_ids);
  ASSERT_EQ(expected.values.size(), actual.values.size());
  const float tol = 1e-5f * std::max(MaxAbs(expected.values), 1e-6f);
  for (size_t i = 0; i < expected.values.size(); i++) {
    ASSERT_NEAR(expected.values[i], actual.values[i], tol) << "stale structure at nnz " << i;
  }
}

TEST(HessianStorageTest, BlockSizeIsTheTangentDimensionGcd) {
  auto pgo = MakePoseGraph(16, /*fix_first_pose=*/false);
  EXPECT_EQ(6, ChooseHessianBlockSize(pgo->problem));

  auto bundle = MakeBundle(4, 20, /*robust_loss=*/false);
  EXPECT_EQ(3, ChooseHessianBlockSize(bundle->problem));

  // 4-dimensional vector states alone tile at 4.
  auto chain = MakeVectorChain(8, {});
  EXPECT_EQ(4, ChooseHessianBlockSize(chain->problem));

  // gcd(3, 6) = 3 stays, but a coprime mix must fall back to scalar storage.
  auto mixed = MakeMixedDim(8);
  EXPECT_EQ(3, ChooseHessianBlockSize(mixed->problem));
}

TEST(HessianStorageTest, FallsBackToScalarWhenSolverNeedsCSR) {
  // A CSR-only backend (such as cuDSS) gets the Hessian assembled natively in
  // CSR. Assembling in BSR and expanding would be strictly worse: the block
  // layout's saving is the index array, which an expansion puts straight back,
  // plus a per-iteration value permutation on top.
  auto data = MakePoseGraph(64, /*fix_first_pose=*/true);

  CudaStream stream;
  SystemBuilder builder = SystemBuilder::Scalar();
  builder.Build(stream.GetStream(), data->problem);
  EXPECT_FALSE(builder.UsesBlockStorage());
}

/**
 * @brief The storage layout must follow the problem and the backend's declared
 * support, nothing else.
 *
 * A backend that densifies (or otherwise discards the sparse layout) has no
 * reason to force the whole assembly onto scalar CSR, because doing so costs
 * the block layout's smaller index array and the BuildSystem time with it.
 * The dense backends and BlockSparsePCG take the block path on a problem that
 * qualifies for it; cuDSS, BlockSparseCholesky and BlockTridiagonal read
 * scalar CSR only.
 *
 * This is the regression guard for that invariant: it is exactly the property
 * that silently degrades if a backend's block support changes.
 */
TEST(HessianStorageTest, BackendsDeclareTheirBlockStorage) {
  auto data = MakePoseGraph(64, /*fix_first_pose=*/true);
  ASSERT_EQ(6, ChooseHessianBlockSize(data->problem)) << "fixture must qualify for block storage";

  const std::vector<std::pair<SparseLinearSolverType, const char *>> kBackends = {
      {SparseLinearSolverType::cuDSS, "cuDSS"},
      {SparseLinearSolverType::DenseLDLT, "DenseLDLT"},
      {SparseLinearSolverType::DenseCholesky, "DenseCholesky"},
      {SparseLinearSolverType::DenseQR, "DenseQR"},
      {SparseLinearSolverType::BlockSparsePCG, "BlockSparsePCG"},
      {SparseLinearSolverType::BlockSparseCholesky, "BlockSparseCholesky"},
      {SparseLinearSolverType::BlockTridiagonal, "BlockTridiagonal"},
  };

  CudaStream stream;
  for (const auto &[type, name] : kBackends) {
    if (type == SparseLinearSolverType::cuDSS && !test_utils::kCuDSSEnabled) {
      continue;
    }
    MinimizerOptions options;
    options.sparse_linear_solver_type = type;
    SystemBuilder builder(options);
    builder.Build(stream.GetStream(), data->problem);

    const bool expect_block = type != SparseLinearSolverType::cuDSS &&
                              type != SparseLinearSolverType::BlockSparseCholesky &&
                              type != SparseLinearSolverType::BlockTridiagonal;
    EXPECT_EQ(expect_block, builder.UsesBlockStorage())
        << name << " selected the wrong Hessian storage layout";
  }
}

/**
 * @brief A dense backend must read BSR and CSR to the same answer.
 *
 * The dense solvers scatter into an `n x n` buffer and never look at the sparse
 * form again, so both layouts have to land identically in that buffer.  Solving
 * the same system twice — once from tiles, once from the expanded scalar copy —
 * compares the two scatter kernels through the factorization that consumes
 * them, which is the only place a mis-scattered entry would actually matter.
 * The scatter is DenseLinearSolverBase's, shared by every dense backend, so one
 * backend (DenseCholesky) covers it.
 */
void ExpectDenseBackendAgreesAcrossLayouts(SparseLinearSolver &solver, Problem &problem) {
  CudaStream stream;
  cudaStream_t s = stream.GetStream();

  SystemBuilder builder;
  builder.Build(s, problem);
  ASSERT_TRUE(builder.UsesBlockStorage()) << "fixture must qualify for block storage";

  const size_t n = builder.Rhs().size();

  // Damp before solving, exactly as Levenberg-Marquardt does.  An undamped
  // Gauss-Newton Hessian is only positive *semi*-definite whenever the problem
  // has gauge freedom — a bundle with no fixed pose has seven such directions —
  // and Cholesky rightly refuses it.  Damping is applied to the block LHS
  // before the scalar copy is expanded from it, so both layouts hold the same
  // matrix and the comparison stays about the scatter.
  dvector<float> damping(1e-2f, n);
  builder.Modifications().damping = &damping;

  const BSRSparseMatrix &bsr = builder.LhsBSR(s);
  CSRSparseMatrix csr;
  dvector<int> scratch;
  test_utils::ExpandBSRToCSR(s, bsr, csr, scratch);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  ASSERT_EQ(n, csr.NumRows());

  const dvector<float> &rhs = builder.Rhs();
  ASSERT_EQ(n, rhs.size());
  dvector<float> x_block(n);
  dvector<float> x_scalar(n);

  // Scalar first: it is the reference, and if the fixture's Hessian is not
  // solvable by this backend at all, the failure should point at the fixture
  // rather than at the block scatter under test.
  Problem empty;
  ASSERT_TRUE(test_utils::Analyze(s, solver, empty, csr));
  ASSERT_TRUE(test_utils::SolveMatrix(s, solver, csr, rhs, x_scalar))
      << "reference (scalar CSR) solve failed";
  ASSERT_TRUE(test_utils::Analyze(s, solver, empty, bsr));
  ASSERT_TRUE(test_utils::SolveMatrix(s, solver, bsr, rhs, x_block)) << "block (BSR) solve failed";
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));

  std::vector<float> block_host(n);
  std::vector<float> scalar_host(n);
  x_block.CopyToHost(block_host.data(), n);
  x_scalar.CopyToHost(scalar_host.data(), n);

  // The dense buffer is bit-identical either way; the factorization is the same
  // code on the same input, so this is a tight bound rather than a solve-quality
  // tolerance.
  const float tol = 1e-5f * std::max(MaxAbs(scalar_host), 1e-6f);
  for (size_t i = 0; i < block_host.size(); i++) {
    ASSERT_NEAR(scalar_host[i], block_host[i], tol) << "solution mismatch at " << i;
  }
}

/**
 * @brief The dense backends share one scatter (DenseLinearSolverBase), so one
 * of them covers it on a pose graph.
 */
TEST(HessianStorageTest, DenseLDLTAgreesAcrossLayouts) {
  auto data = MakePoseGraph(48, /*fix_first_pose=*/true);
  DenseLDLTSolver solver;
  ExpectDenseBackendAgreesAcrossLayouts(solver, data->problem);
}

/**
 * @brief Bundle-adjustment tiles are 3x3 and the block rows are skewed, which
 * the pose-graph fixtures above do not exercise.
 */
TEST(HessianStorageTest, DenseCholeskyAgreesAcrossLayoutsOnBundle) {
  auto data = MakeBundle(6, 120, /*robust_loss=*/false);
  DenseCholeskySolver solver;
  ExpectDenseBackendAgreesAcrossLayouts(solver, data->problem);
}

// ============================================================================
// Equivalence tests
// ============================================================================

TEST(BlockHessianAssemblerTest, MatchesReferenceOnVectorChain) {
  // Between and prior factors both emit the (i, i) block pair, so this covers
  // the duplicate-key segmentation that an exclusive scan gets wrong.
  auto data = MakeVectorChain(64, {});
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceWithConstantStates) {
  auto data = MakeVectorChain(64, {0, 7, 8, 63});
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, AccumulatesRepeatedState) {
  // Both slots of every between factor point at the same state, so all
  // four H_f sub-blocks land on the same CSR entries and must accumulate.
  //
  // Checked against the analytic answer directly.  The pre-rewrite path built a
  // triplet Jacobian and resolved duplicate (row, col) entries to a single CSR
  // slot, storing rather than accumulating into it, so it silently dropped one
  // of the two Jacobian blocks and got this case wrong.
  //
  // r_f = x_i - x_i - delta = -delta with J_f = [I | -I], so the four
  // sub-blocks sum to I - I - I + I = 0 and b_f = -(I - I)^T r_f = 0.  Only
  // the prior factor (residual x_i - p_i, Jacobian I) survives.
  constexpr int kBlocks = 32;
  constexpr int kDim = VectorChainProblem::kDim;
  auto data = MakeVectorChain(kBlocks, {}, /*repeat_block=*/true);
  ASSERT_TRUE(data->problem.CheckConsistency());

  CudaStream stream;
  SystemBuilder block;
  block.Build(stream.GetStream(), data->problem);
  SystemSnapshot snapshot = Snapshot(block, stream.GetStream());

  ASSERT_EQ(snapshot.row_offsets.size(), size_t(kBlocks * kDim + 1));
  for (int row = 0; row < kBlocks * kDim; row++) {
    for (int k = snapshot.row_offsets[row]; k < snapshot.row_offsets[row + 1]; k++) {
      float expected = snapshot.col_ids[k] == row ? 1.f : 0.f;
      EXPECT_NEAR(expected, snapshot.values[k], 1e-6f)
          << "row " << row << ", col " << snapshot.col_ids[k];
    }
  }

  ASSERT_EQ(snapshot.rhs.size(), size_t(kBlocks * kDim));
  for (int i = 0; i < kBlocks; i++) {
    for (int k = 0; k < kDim; k++) {
      float expected = data->host_priors[i][k] - data->host_states[i * kDim + k];
      EXPECT_NEAR(expected, snapshot.rhs[i * kDim + k], 1e-5f)
          << "block " << i << ", component " << k;
    }
  }
}

TEST(BlockHessianAssemblerTest, MatchesReferenceWithRepeatedState) {
  auto data = MakeVectorChain(32, {}, /*repeat_block=*/true);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceWithMixedTangentDims) {
  auto data = MakeMixedDim(48);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceOnPoseGraph) {
  auto data = MakePoseGraph(512, /*fix_first_pose=*/false);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceOnPoseGraphWithFixedPose) {
  auto data = MakePoseGraph(512, /*fix_first_pose=*/true);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceOnBundleAdjustment) {
  // Mixed 6-dof poses and 3-dof points: gcd 3, so a pose tile spans a 2x2 grid
  // of blocks while a point tile is a single block.
  auto data = MakeBundle(8, 200, /*robust_loss=*/false);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceWithRobustLoss) {
  auto data = MakeBundle(8, 200, /*robust_loss=*/true);
  ASSERT_TRUE(data->problem.CheckConsistency());
  ExpectMatchesReference(data->problem);
}

TEST(BlockHessianAssemblerTest, MatchesReferenceWithColumnScaling) {
  auto data = MakePoseGraph(256, /*fix_first_pose=*/true);
  ASSERT_TRUE(data->problem.CheckConsistency());

  CudaStream stream;
  MinimizerOptions block_options;
  block_options.column_scaling = ColumnScaling::HessianDiagonal;
  block_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparsePCG;  // BSR backend

  // Column scaling reads the Hessian diagonal and rescales the LHS in place, and
  // both of those are implemented once per layout.  The reference therefore has
  // to be the scalar path -- a CSR-only backend is how a caller gets there --
  // or the comparison is block storage against itself.
  SystemBuilder reference = SystemBuilder::Scalar(block_options);
  reference.Build(stream.GetStream(), data->problem);
  ASSERT_FALSE(reference.UsesBlockStorage());
  std::vector<float> expected = Snapshot(reference, stream.GetStream()).values;

  SystemBuilder block(block_options);
  block.Build(stream.GetStream(), data->problem);
  ASSERT_TRUE(block.UsesBlockStorage());
  std::vector<float> actual = Snapshot(block, stream.GetStream()).values;

  ASSERT_EQ(expected.size(), actual.size());
  const float tol = 1e-5f * std::max(MaxAbs(expected), 1e-6f);
  for (size_t i = 0; i < expected.size(); i++) {
    ASSERT_NEAR(expected[i], actual[i], tol) << "mismatch at " << i;
  }
}

TEST(BlockHessianAssemblerTest, EmptyFactorBatchIsSkipped) {
  // A zero-factor batch alongside a populated one must not crash or perturb
  // the assembled system.
  auto data = MakeVectorChain(16, {});
  dvector<Vector<VectorChainProblem::kDim>> empty_priors;
  PriorVectorFactorBatch<VectorChainProblem::kDim> empty_batch(empty_priors.data(), 0);
  empty_batch.SetNumActiveFactors(empty_batch.Capacity());
  std::vector<float *> no_pointers;
  data->problem.AddFactorBatch(&empty_batch, no_pointers);

  CudaStream stream;
  SystemBuilder block;
  ASSERT_NO_THROW(block.Build(stream.GetStream(), data->problem));
  EXPECT_GT(block.HessianAsCSR(stream.GetStream()).NumNonZeros(), 0u);
}

TEST(BlockHessianAssemblerTest, AllConstantStatesProduceZeroSystem) {
  std::vector<int> all_const(16);
  for (int i = 0; i < 16; i++) {
    all_const[i] = i;
  }
  auto data = MakeVectorChain(16, all_const);

  CudaStream stream;
  SystemBuilder block;
  ASSERT_NO_THROW(block.Build(stream.GetStream(), data->problem));

  SystemSnapshot snapshot = Snapshot(block, stream.GetStream());
  for (float v : snapshot.values) {
    EXPECT_EQ(v, 0.f);
  }
  for (float v : snapshot.rhs) {
    EXPECT_EQ(v, 0.f);
  }
}

/**
 * Wide factors whose staging exceeds the 48 KiB shared-memory arena fall back automatically to
 * AssembleDirectBlockHessianKernel (one thread block per factor, reading J_f and r_f from global
 * memory).  Exercises scalar CSR (prime dimension 163 -> block_size = 1), block BSR (dimension 96
 * prior + between chain -> tangent_dim = 192, block_size = 16), and AssembleValues() with
 * `residuals == nullptr` (used by SQP constraint Hessian terms).
 */
TEST(BlockHessianAssemblerTest, MatchesReferenceBeyondSharedMemoryLimit) {
  {
    constexpr int kDim = 163;
    constexpr int kStates = 3;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> host_x(kStates * kDim), host_prior(kStates * kDim),
        host_delta((kStates - 1) * kDim);
    for (float &v : host_x) v = dist(rng);
    for (float &v : host_prior) v = dist(rng);
    for (float &v : host_delta) v = dist(rng);

    dvector<float> x(host_x.size()), target(host_prior.size()), delta(host_delta.size());
    x.CopyFromHost(host_x.data(), host_x.size());
    target.CopyFromHost(host_prior.data(), host_prior.size());
    delta.CopyFromHost(host_delta.data(), host_delta.size());

    DynamicVectorStateBatch states(kDim, x.data(), kStates);
    states.SetNumActiveStates(kStates);
    DynamicPriorVectorFactorBatch prior(kDim, target.data(), kStates);
    prior.SetNumActiveFactors(kStates);
    DynamicVectorBetweenFactorBatch between(kDim, delta.data(), kStates - 1);
    between.SetNumActiveFactors(kStates - 1);

    std::vector<float *> prior_ptrs(kStates);
    for (int i = 0; i < kStates; i++) prior_ptrs[i] = states.StateDevicePtr(i);
    std::vector<float *> between_ptrs(2 * (kStates - 1));
    for (int i = 0; i < kStates - 1; i++) {
      between_ptrs[2 * i] = states.StateDevicePtr(i);
      between_ptrs[2 * i + 1] = states.StateDevicePtr(i + 1);
    }

    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, prior_ptrs);
    problem.AddFactorBatch(&between, between_ptrs);
    ASSERT_TRUE(problem.CheckConsistency());
    EXPECT_EQ(ChooseHessianBlockSize(problem), 1);
    ExpectMatchesReference(problem);

    // Verify AssembleValues() (residuals == nullptr, rhs == nullptr) on the >48 KiB CSR path.
    CudaStream stream;
    SystemBuilder scalar = SystemBuilder::Scalar();
    scalar.Build(stream.GetStream(), problem);
    CSRSparseMatrix hessian;
    BlockHessianAssembler assembler;
    assembler.Initialize(stream.GetStream(), problem, kStates * kDim, hessian);
    dvector<float> rhs;
    assembler.Assemble(stream.GetStream(), scalar.FactorJacobians().data(),
                       scalar.Residuals().data(), hessian, rhs);
    dvector<float> values_only(hessian.values.size());
    assembler.AssembleValues(stream.GetStream(), scalar.FactorJacobians().data(),
                             std::vector<bool>{true, true}, hessian.row_offsets.data(),
                             values_only.data(), values_only.size(), /*block_storage=*/false);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    std::vector<float> h_full(hessian.values.size()), h_only(values_only.size());
    hessian.values.CopyToHost(h_full.data(), h_full.size());
    values_only.CopyToHost(h_only.data(), h_only.size());
    const float tol = 1e-5f * std::max(MaxAbs(h_full), 1e-6f);
    for (size_t i = 0; i < h_full.size(); i++) {
      ASSERT_NEAR(h_full[i], h_only[i], tol) << "CSR AssembleValues mismatch at " << i;
    }
  }
  {
    constexpr int kDim = 96;
    constexpr int kStates = 4;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> host_x(kStates * kDim), host_prior(kStates * kDim),
        host_delta((kStates - 1) * kDim);
    for (float &v : host_x) v = dist(rng);
    for (float &v : host_prior) v = dist(rng);
    for (float &v : host_delta) v = dist(rng);

    dvector<float> x(host_x.size()), target(host_prior.size()), delta(host_delta.size());
    x.CopyFromHost(host_x.data(), host_x.size());
    target.CopyFromHost(host_prior.data(), host_prior.size());
    delta.CopyFromHost(host_delta.data(), host_delta.size());

    DynamicVectorStateBatch states(kDim, x.data(), kStates);
    states.SetNumActiveStates(kStates);
    DynamicPriorVectorFactorBatch prior(kDim, target.data(), kStates);
    prior.SetNumActiveFactors(kStates);
    DynamicVectorBetweenFactorBatch between(kDim, delta.data(), kStates - 1);
    between.SetNumActiveFactors(kStates - 1);

    std::vector<float *> prior_ptrs(kStates);
    for (int i = 0; i < kStates; i++) prior_ptrs[i] = states.StateDevicePtr(i);
    std::vector<float *> between_ptrs(2 * (kStates - 1));
    for (int i = 0; i < kStates - 1; i++) {
      between_ptrs[2 * i] = states.StateDevicePtr(i);
      between_ptrs[2 * i + 1] = states.StateDevicePtr(i + 1);
    }

    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, prior_ptrs);
    problem.AddFactorBatch(&between, between_ptrs);
    ASSERT_TRUE(problem.CheckConsistency());
    EXPECT_EQ(ChooseHessianBlockSize(problem), 16);
    ExpectMatchesReference(problem);

    // Verify AssembleValues() on the >48 KiB BSR path.
    CudaStream stream;
    SystemBuilder block;
    block.Build(stream.GetStream(), problem);
    ASSERT_TRUE(block.UsesBlockStorage());
    BSRSparseMatrix bsr;
    BlockHessianAssembler assembler;
    assembler.Initialize(stream.GetStream(), problem, kStates * kDim, 16, bsr);
    dvector<float> rhs;
    assembler.Assemble(stream.GetStream(), block.FactorJacobians().data(), block.Residuals().data(),
                       bsr, rhs);
    dvector<float> values_only(bsr.values.size());
    assembler.AssembleValues(stream.GetStream(), block.FactorJacobians().data(),
                             std::vector<bool>{true, true}, bsr.row_offsets.data(),
                             values_only.data(), values_only.size(), /*block_storage=*/true);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    std::vector<float> h_full(bsr.values.size()), h_only(values_only.size());
    bsr.values.CopyToHost(h_full.data(), h_full.size());
    values_only.CopyToHost(h_only.data(), h_only.size());
    const float tol = 1e-5f * std::max(MaxAbs(h_full), 1e-6f);
    for (size_t i = 0; i < h_full.size(); i++) {
      ASSERT_NEAR(h_full[i], h_only[i], tol) << "BSR AssembleValues mismatch at " << i;
    }
  }
  {
    // Mixed staged + direct residual batches in a single Problem (3-component staged priors
    // alongside 96-component direct priors and 192-tangent-dim direct between factors, gcd = 3).
    constexpr int kSmallDim = 3;
    constexpr int kWideDim = 96;
    constexpr int kStates = 4;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> host_small(kStates * kSmallDim), host_wide(kStates * kWideDim),
        host_wide_prior(kStates * kWideDim), host_wide_delta((kStates - 1) * kWideDim);
    std::vector<Vector<kSmallDim>> host_small_prior(kStates);
    for (float &v : host_small) v = dist(rng);
    for (float &v : host_wide) v = dist(rng);
    for (float &v : host_wide_prior) v = dist(rng);
    for (float &v : host_wide_delta) v = dist(rng);
    for (auto &p : host_small_prior) {
      for (int k = 0; k < kSmallDim; k++) p[k] = dist(rng);
    }

    dvector<float> x_small(host_small.size()), x_wide(host_wide.size()),
        target_wide(host_wide_prior.size()), delta_wide(host_wide_delta.size());
    dvector<Vector<kSmallDim>> target_small(host_small_prior.size());
    x_small.CopyFromHost(host_small.data(), host_small.size());
    x_wide.CopyFromHost(host_wide.data(), host_wide.size());
    target_wide.CopyFromHost(host_wide_prior.data(), host_wide_prior.size());
    delta_wide.CopyFromHost(host_wide_delta.data(), host_wide_delta.size());
    target_small.CopyFromHost(host_small_prior.data(), host_small_prior.size());

    VectorStateBatch<kSmallDim> small_states(x_small.data(), kStates);
    small_states.SetNumActiveStates(kStates);
    DynamicVectorStateBatch wide_states(kWideDim, x_wide.data(), kStates);
    wide_states.SetNumActiveStates(kStates);

    PriorVectorFactorBatch<kSmallDim> small_prior(target_small.data(), kStates);
    small_prior.SetNumActiveFactors(kStates);
    DynamicPriorVectorFactorBatch wide_prior(kWideDim, target_wide.data(), kStates);
    wide_prior.SetNumActiveFactors(kStates);
    DynamicVectorBetweenFactorBatch wide_between(kWideDim, delta_wide.data(), kStates - 1);
    wide_between.SetNumActiveFactors(kStates - 1);

    std::vector<float *> small_ptrs(kStates), wide_prior_ptrs(kStates),
        wide_between_ptrs(2 * (kStates - 1));
    for (int i = 0; i < kStates; i++) {
      small_ptrs[i] = small_states.StateDevicePtr(i);
      wide_prior_ptrs[i] = wide_states.StateDevicePtr(i);
    }
    for (int i = 0; i < kStates - 1; i++) {
      wide_between_ptrs[2 * i] = wide_states.StateDevicePtr(i);
      wide_between_ptrs[2 * i + 1] = wide_states.StateDevicePtr(i + 1);
    }

    Problem problem;
    problem.AddStateBatch(&small_states);
    problem.AddStateBatch(&wide_states);
    problem.AddFactorBatch(&small_prior, small_ptrs);
    problem.AddFactorBatch(&wide_prior, wide_prior_ptrs);
    problem.AddFactorBatch(&wide_between, wide_between_ptrs);
    ASSERT_TRUE(problem.CheckConsistency());
    EXPECT_EQ(ChooseHessianBlockSize(problem), 3);
    ExpectMatchesReference(problem);
  }
  {
    // Constant state on the direct >48 KiB path (exercises `col < 0` guards in both RHS and
    // upper-triangle Hessian loops of AssembleDirectBlockHessianKernel).
    constexpr int kDim = 96;
    constexpr int kStates = 4;
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> host_x(kStates * kDim), host_prior(kStates * kDim),
        host_delta((kStates - 1) * kDim);
    for (float &v : host_x) v = dist(rng);
    for (float &v : host_prior) v = dist(rng);
    for (float &v : host_delta) v = dist(rng);

    dvector<float> x(host_x.size()), target(host_prior.size()), delta(host_delta.size());
    x.CopyFromHost(host_x.data(), host_x.size());
    target.CopyFromHost(host_prior.data(), host_prior.size());
    delta.CopyFromHost(host_delta.data(), host_delta.size());
    const std::vector<int> host_const = {1};
    dvector<int> const_ids(host_const.size());
    const_ids.CopyFromHost(host_const.data(), host_const.size());

    DynamicVectorStateBatch states(kDim, x.data(), kStates, const_ids.data(), host_const.size());
    states.SetNumActiveStates(kStates, host_const.size());
    DynamicPriorVectorFactorBatch prior(kDim, target.data(), kStates);
    prior.SetNumActiveFactors(kStates);
    DynamicVectorBetweenFactorBatch between(kDim, delta.data(), kStates - 1);
    between.SetNumActiveFactors(kStates - 1);

    std::vector<float *> prior_ptrs(kStates);
    for (int i = 0; i < kStates; i++) prior_ptrs[i] = states.StateDevicePtr(i);
    std::vector<float *> between_ptrs(2 * (kStates - 1));
    for (int i = 0; i < kStates - 1; i++) {
      between_ptrs[2 * i] = states.StateDevicePtr(i);
      between_ptrs[2 * i + 1] = states.StateDevicePtr(i + 1);
    }

    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, prior_ptrs);
    problem.AddFactorBatch(&between, between_ptrs);
    ASSERT_TRUE(problem.CheckConsistency());
    EXPECT_EQ(ChooseHessianBlockSize(problem), 16);
    ExpectMatchesReference(problem);

    // Dense non-symmetric Jacobian blocks on the direct >48 KiB path: exercises off-diagonal
    // in-tile `(r, c)` vs `(c, r)` indexing in both CSR and 16x16 BSR layouts.
    ReferenceStructure structure = BuildReferenceStructure(problem);
    CudaStream stream;
    CSRSparseMatrix csr;
    BlockHessianAssembler csr_assembler;
    csr_assembler.Initialize(stream.GetStream(), problem, structure.num_cols, csr);

    std::vector<float> dense_jac(csr_assembler.JacobianValuesSize());
    for (float &v : dense_jac) v = dist(rng);
    const size_t res_size = prior.NumActiveFactors() * prior.ResidualsSize() +
                            between.NumActiveFactors() * between.ResidualsSize();
    std::vector<float> dense_res(res_size);
    for (float &v : dense_res) v = dist(rng);

    dvector<float> d_jac(dense_jac.size()), d_res(dense_res.size()), d_rhs;
    d_jac.CopyFromHost(dense_jac.data(), dense_jac.size());
    d_res.CopyFromHost(dense_res.data(), dense_res.size());

    std::vector<float> expected_values, expected_rhs;
    ComputeReferenceSystem(problem, dense_jac, dense_res, structure, expected_values, expected_rhs);
    const float h_tol = 1e-5f * std::max(MaxAbs(expected_values), 1e-6f);
    const float b_tol = 1e-5f * std::max(MaxAbs(expected_rhs), 1e-6f);

    csr_assembler.Assemble(stream.GetStream(), d_jac.data(), d_res.data(), csr, d_rhs);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    std::vector<float> csr_vals(csr.values.size()), csr_rhs(d_rhs.size());
    csr.values.CopyToHost(csr_vals.data(), csr_vals.size());
    d_rhs.CopyToHost(csr_rhs.data(), csr_rhs.size());
    ASSERT_EQ(expected_values.size(), csr_vals.size());
    for (size_t i = 0; i < expected_values.size(); i++) {
      ASSERT_NEAR(expected_values[i], csr_vals[i], h_tol) << "Dense CSR mismatch at nnz " << i;
    }
    for (size_t i = 0; i < expected_rhs.size(); i++) {
      ASSERT_NEAR(expected_rhs[i], csr_rhs[i], b_tol) << "Dense CSR RHS mismatch at " << i;
    }

    BSRSparseMatrix bsr;
    BlockHessianAssembler bsr_assembler;
    bsr_assembler.Initialize(stream.GetStream(), problem, structure.num_cols, 16, bsr);
    bsr_assembler.Assemble(stream.GetStream(), d_jac.data(), d_res.data(), bsr, d_rhs);
    CSRSparseMatrix bsr_expanded;
    dvector<int> expand_scratch;
    test_utils::ExpandBSRToCSR(stream.GetStream(), bsr, bsr_expanded, expand_scratch);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    std::vector<float> bsr_vals(bsr_expanded.values.size()), bsr_rhs(d_rhs.size());
    bsr_expanded.values.CopyToHost(bsr_vals.data(), bsr_vals.size());
    d_rhs.CopyToHost(bsr_rhs.data(), bsr_rhs.size());
    ASSERT_EQ(expected_values.size(), bsr_vals.size());
    for (size_t i = 0; i < expected_values.size(); i++) {
      ASSERT_NEAR(expected_values[i], bsr_vals[i], h_tol) << "Dense BSR mismatch at nnz " << i;
    }
    for (size_t i = 0; i < expected_rhs.size(); i++) {
      ASSERT_NEAR(expected_rhs[i], bsr_rhs[i], b_tol) << "Dense BSR RHS mismatch at " << i;
    }
  }
}

/**
 * Direct-fallback batches (`warps == 0`) skip constructing the O(n^2) `triangular_pairs` table,
 * so even a 65536-component wide factor batch initializes cleanly without O(n^2) host/device memory
 * or 16-bit pair-packing failure.
 */
TEST(HessianAssemblyLimits, VeryWideDirectBatchSkipsTriangularPairsAllocation) {
  class WideMockFactorBatch : public FactorBatch {
   public:
    size_t ResidualsSize() const override { return 1; }
    std::vector<size_t> StateSizes() const override { return {65536}; }
    size_t NumActiveFactors() const override { return 0; }
    size_t Capacity() const override { return 0; }
    void SetNumActiveFactors(size_t) override {}
    bool Evaluate(float *, float *, float const *const *, cudaStream_t, const int *,
                  size_t) const override {
      return true;
    }
  };

  constexpr int kDim = 65536;
  dvector<float> x(kDim);
  THROW_ON_CUDA_ERROR(cudaMemset(x.data(), 0, kDim * sizeof(float)));
  DynamicVectorStateBatch states(kDim, x.data(), 1);
  states.SetNumActiveStates(1);
  WideMockFactorBatch wide_factor;
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&wide_factor, std::vector<float *>{});
  CudaStream stream;
  CSRSparseMatrix hessian;
  BlockHessianAssembler assembler;
  ASSERT_NO_THROW(assembler.Initialize(stream.GetStream(), problem, kDim, hessian));
}

}  // namespace
}  // namespace cunls
