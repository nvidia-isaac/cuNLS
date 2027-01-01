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

// Bindings for utility types, enumerations, and option/summary structs.
//
// This translation unit also defines extract_device_ptr(), the central helper
// that converts Python-side GPU memory handles into raw C pointers.  Every
// other bind_*.cpp file relies on it for constructor arguments that accept
// Warp (or other __cuda_array_interface__) arrays or plain integer addresses.

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

#include "bindings.h"
#include "cunls/common/cuda_stream.h"
#include "cunls/common/log.h"
#include "cunls/linear_solver/sparse_linear_solver.h"
#include "cunls/minimizer/problem/jacobian_mode.h"
#include "cunls/minimizer/unconstrained/gauss_newton_minimizer.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"

// Python arrays to raw device pointers. inspect_device_array accepts a plain
// int (a device pointer, unchecked), an object with __cuda_array_interface__
// (dtype and C-contiguity checked, element count recorded) or with .data.ptr;
// it rejects host (NumPy) arrays. The extract_device_ptr overloads wrap it, the
// five-argument one also checks the element count.
namespace {

/** numpy-style dtype name of a __cuda_array_interface__ typestr ("<f4" -> "float32"). */
std::string DtypeName(const std::string &typestr) {
  if (typestr.size() < 3) return typestr;
  const char kind = typestr[1];
  const std::string bytes = typestr.substr(2);
  const int bits = 8 * std::atoi(bytes.c_str());
  if (kind == 'f') return "float" + std::to_string(bits);
  if (kind == 'i') return "int" + std::to_string(bits);
  if (kind == 'u') return "uint" + std::to_string(bits);
  if (kind == 'b') return "bool";
  return typestr;
}

}  // namespace

DeviceArray inspect_device_array(nb::handle obj, const char *dtype, const char *name) {
  DeviceArray out;
  if (PyBool_Check(obj.ptr())) {  // an int to Python, but never a pointer (e.g. a misplaced flag)
    throw nb::type_error((std::string(name) +
                          " must be a device array or a raw device pointer, got a bool. Fix: "
                          "pass the array, or pass the flag by keyword.")
                             .c_str());
  }
  if (nb::isinstance<nb::int_>(obj)) {  // a raw device pointer: nothing to check
    out.ptr = nb::cast<uintptr_t>(obj);
    return out;
  }
  if (nb::hasattr(obj, "__cuda_array_interface__")) {
    const nb::dict cai = nb::cast<nb::dict>(obj.attr("__cuda_array_interface__"));
    const std::string actual = DtypeName(nb::cast<std::string>(cai["typestr"]));
    if (dtype != nullptr && actual != dtype) {
      throw nb::type_error((std::string(name) + " must have dtype " + dtype + ", got " + actual +
                            ". Fix: convert it, e.g. wp.array(" + name + ", dtype=wp." + dtype +
                            ").")
                               .c_str());
    }
    const nb::tuple shape = nb::cast<nb::tuple>(cai["shape"]);
    size_t count = 1;
    for (nb::handle extent : shape) count *= nb::cast<size_t>(extent);
    if (cai.contains("strides") && !cai["strides"].is_none()) {
      const nb::tuple strides = nb::cast<nb::tuple>(cai["strides"]);
      const std::string typestr = nb::cast<std::string>(cai["typestr"]);
      size_t expected = static_cast<size_t>(std::atoi(typestr.substr(2).c_str()));
      for (size_t i = shape.size(); i-- > 0;) {
        const size_t extent = nb::cast<size_t>(shape[i]);
        if (extent > 1 && nb::cast<int64_t>(strides[i]) != static_cast<int64_t>(expected)) {
          throw nb::value_error(
              (std::string(name) +
               " must be C-contiguous (a row-major array without gaps); got "
               "a strided view. Fix: pass a contiguous copy, e.g. wp.clone(wp.array(" +
               name + ")).")
                  .c_str());
        }
        expected *= extent;
      }
    }
    out.ptr = nb::cast<uintptr_t>(nb::cast<nb::tuple>(cai["data"])[0]);
    out.num_elements = count;
    out.size_known = true;
    out.ndim = shape.size();
    if (out.ndim >= 2) out.last_extent = nb::cast<size_t>(shape[out.ndim - 1]);
    return out;
  }
  if (nb::hasattr(obj, "__array_interface__")) {
    throw nb::type_error((std::string(name) +
                          " is a host (NumPy) array, but cuNLS reads GPU memory. Fix: pass "
                          "wp.array(" +
                          name + (dtype ? std::string(", dtype=wp.") + dtype : "") +
                          ", device=\"cuda\") and keep it alive while it is used.")
                             .c_str());
  }
  if (nb::hasattr(obj, "data") && nb::hasattr(obj.attr("data"), "ptr")) {
    out.ptr = nb::cast<uintptr_t>(obj.attr("data").attr("ptr"));
    return out;
  }
  throw nb::type_error((std::string(name) +
                        " must be a GPU array (wp.array or any object "
                        "with __cuda_array_interface__) or an int device "
                        "pointer; got " +
                        nb::cast<std::string>(nb::str(obj.type())))
                           .c_str());
}

int vector_dim(nb::handle data, nb::handle dim, const char *cls, const char *name) {
  if (!dim.is_none()) {
    const int value = nb::cast<int>(dim);
    if (value < 1) {
      throw nb::value_error((std::string(cls) + ": dim=" + std::to_string(value) +
                             " is not a vector size (expected >= 1). Fix: pass the vector size.")
                                .c_str());
    }
    return value;
  }
  const DeviceArray array = inspect_device_array(data, nullptr, name);
  if (!array.size_known || array.ndim < 2) {
    throw nb::value_error((std::string(cls) + ": cannot tell the vector size from " + name +
                           " (a flat array or a pointer). Fix: pass dim=n, or " + name +
                           " shaped (N, n).")
                              .c_str());
  }
  return static_cast<int>(array.last_extent);
}

uintptr_t extract_device_ptr(nb::handle obj, const char *dtype, const char *name) {
  return inspect_device_array(obj, dtype, name).ptr;
}

uintptr_t extract_device_ptr(nb::handle obj, const char *dtype, const char *name,
                             size_t min_elements, const char *what) {
  const DeviceArray a = inspect_device_array(obj, dtype, name);
  if (a.size_known && a.num_elements < min_elements) {
    throw nb::value_error((std::string(name) + " has " + std::to_string(a.num_elements) + " " +
                           dtype + " values, but " + std::to_string(min_elements) +
                           " are needed (" + what +
                           "). Fix: pass a larger array or a smaller "
                           "capacity.")
                              .c_str());
  }
  return a.ptr;
}

namespace {

// The cudaStream_t of `other`: its integer `cuda_stream` attribute (wp.Stream), the handle of
// its CUDA stream protocol `__cuda_stream__()` (version, handle), or `other` itself if it is an
// integer.
uintptr_t ExternalStreamHandle(nb::handle other) {
  if (nb::hasattr(other, "cuda_stream")) return nb::cast<uintptr_t>(other.attr("cuda_stream"));
  if (nb::hasattr(other, "__cuda_stream__")) {
    nb::tuple protocol = nb::cast<nb::tuple>(other.attr("__cuda_stream__")());
    return nb::cast<uintptr_t>(protocol[1]);
  }
  if (PyLong_Check(other.ptr()) && !PyBool_Check(other.ptr())) return nb::cast<uintptr_t>(other);
  throw nb::type_error(
      "CudaStream: cannot wrap this object as a CUDA stream (expected a wp.Stream, an object "
      "with __cuda_stream__, or an integer cudaStream_t handle). Fix: pass one of those.");
}

}  // namespace

// Marker type for the implicit conversion to CudaStream (any stream= argument): its caster
// accepts the stream objects of other libraries (an integer `cuda_stream` attribute, e.g.
// wp.Stream, or `__cuda_stream__`); nanobind then calls CudaStream(other). Plain integers convert
// only explicitly, by CudaStream(handle).
struct ExternalCudaStream {};

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)
template <>
struct type_caster<ExternalCudaStream> {
  NB_TYPE_CASTER(ExternalCudaStream, const_name("ExternalCudaStream"))
  bool from_python(handle src, uint8_t, cleanup_list *) noexcept {
    return PyObject_HasAttrString(src.ptr(), "cuda_stream") ||
           PyObject_HasAttrString(src.ptr(), "__cuda_stream__");
  }
  static handle from_cpp(const ExternalCudaStream &, rv_policy, cleanup_list *) noexcept {
    return none().release();
  }
};
NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

void bind_types(nb::module_ &m) {
  // --- CUDA stream wrapper ---

  nb::class_<cunls::CudaStream>(
      m, "CudaStream",
      "A CUDA stream for cuNLS work. CudaStream() creates one (destroyed with the object; "
      "sync_on_destroy: synchronize before destroying). CudaStream(other) wraps a stream created "
      "elsewhere without owning it: other is a wp.Stream (any object with an integer "
      "cuda_stream attribute), an object with the CUDA stream protocol __cuda_stream__ "
      "(PyTorch, CuPy), or an integer cudaStream_t handle. Every stream= argument of pycunls "
      "also accepts such an object directly, so Warp work and cuNLS work can share one "
      "wp.Stream without wait_stream or ScopedStream juggling. CudaStream(other) keeps other "
      "alive. minimize() synchronizes the stream before returning, except on the real-time "
      "paths (MinimizerOptions.real_time, also in AugmentedLagrangianMinimizerOptions; an "
      "augmented "
      "Lagrangian call with constraint batches still reads its final status back), which read "
      "nothing back: read their results on the same stream, or synchronize it first.")
      .def(nb::init<bool>(), nb::arg("sync_on_destroy") = false)
      .def(
          "__init__",
          [](cunls::CudaStream *self, nb::handle other) {
            new (self)
                cunls::CudaStream(reinterpret_cast<cudaStream_t>(ExternalStreamHandle(other)));
          },
          // The wrapper keeps `other` alive: a Warp stream object destroys its stream when it is
          // collected. A raw integer handle stays the caller's to keep valid.
          nb::arg("other"), nb::keep_alive<1, 2>())
      .def(
          "get_stream",
          [](cunls::CudaStream &self) -> uintptr_t {
            return reinterpret_cast<uintptr_t>(self.GetStream());
          },
          "Returns the underlying cudaStream_t as an integer handle.")
      .def(
          "__cuda_stream__",
          [](cunls::CudaStream &self) {
            return nb::make_tuple(0, reinterpret_cast<uintptr_t>(self.GetStream()));
          },
          "CUDA stream protocol (version 0, handle): libraries that accept it (e.g. PyTorch, "
          "CuPy) can enqueue work on this stream.");
  nb::implicitly_convertible<ExternalCudaStream, cunls::CudaStream>();

  // --- Logging ---

  nb::enum_<cunls::Verbosity>(m, "Verbosity", nb::is_arithmetic(),
                              "Log levels, from least to most verbose.")
      .value("Silent", cunls::Verbosity::Silent, "Nothing is logged.")
      .value("Error", cunls::Verbosity::Error, "Errors only (they are also raised).")
      .value("Warning", cunls::Verbosity::Warning,
             "Errors and warnings (e.g. a failed linear solve that was rejected).")
      .value("Message", cunls::Verbosity::Message,
             "Also one line per minimizer iteration and the final termination message.")
      .value("Debug", cunls::Verbosity::Debug, "Everything, including internal details.");

  m.def(
      "set_log_verbosity", [](cunls::Verbosity verbosity) { cunls::SetLoggerOptions(verbosity); },
      nb::arg("verbosity"),
      "Sets the library log level. The default is Silent, or the level named by the "
      "environment variable CUNLS_LOG_LEVEL (silent, error, warning, message, debug). Message "
      "logs every minimizer iteration and why the solve stopped.");

  m.def(
      "_set_log_callback",
      [](nb::object callback) {
        if (callback.is_none()) {
          cunls::SetLogCallback(nullptr);
          return;
        }
        // Owned by the C++ callback; released when the callback is replaced.
        std::shared_ptr<nb::object> held(new nb::object(callback), [](nb::object *o) {
          if (!Py_IsInitialized()) return;  // interpreter gone: leak rather than crash
          nb::gil_scoped_acquire gil;
          delete o;
        });
        cunls::SetLogCallback([held](cunls::Verbosity verbosity, std::string_view msg) {
          if (!Py_IsInitialized()) return;
          nb::gil_scoped_acquire gil;
          try {
            (*held)(static_cast<int>(verbosity), nb::str(msg.data(), msg.size()));
          } catch (...) {
            // A logging failure must not break the solve.
          }
        });
      },
      nb::arg("callback").none(),
      "Internal: route log messages to callback(level: int, message: str) (None restores "
      "the console). Use pycunls.log_to_python() instead.");

  // --- Enumerations for solver/multiplier strategy selection ---

  nb::enum_<cunls::SparseLinearSolverType>(
      m, "SparseLinearSolverType",
      "Solver of the assembled system (MinimizerOptions.sparse_linear_solver_type; not used "
      "with LinearSystemType.SchurComplement). Default: BlockSparseCholesky.")
      .value("cuDSS", cunls::SparseLinearSolverType::cuDSS,
             "NVIDIA cuDSS sparse direct solver (optional dependency, loaded at run time).")
      .value("DenseLDLT", cunls::SparseLinearSolverType::DenseLDLT,
             "Dense pivoted LDLT (small systems).")
      .value("DenseCholesky", cunls::SparseLinearSolverType::DenseCholesky,
             "Dense cuSOLVER Cholesky (small SPD systems).")
      .value("DenseQR", cunls::SparseLinearSolverType::DenseQR,
             "Dense cuSOLVER QR (small non-singular systems).")
      .value("BlockSparsePCG", cunls::SparseLinearSolverType::BlockSparsePCG,
             "Block-Jacobi preconditioned conjugate gradient (inexact steps); for graphs with "
             "many long-range random edges.")
      .value("BlockTridiagonal", cunls::SparseLinearSolverType::BlockTridiagonal,
             "Block-tridiagonal Cholesky of stage-ordered problems (Problem.set_state_stages).")
      .value("BlockSparseCholesky", cunls::SparseLinearSolverType::BlockSparseCholesky,
             "Supernodal sparse Cholesky on the GPU (default; exact steps, no dependencies).");

  nb::enum_<cunls::LinearSystemType>(m, "LinearSystemType",
                                     "How each iteration's linear system is formed "
                                     "(MinimizerOptions.linear_system).")
      .value("Assembled", cunls::LinearSystemType::Assembled,
             "The full normal equations, solved with sparse_linear_solver_type.")
      .value("SchurComplement", cunls::LinearSystemType::SchurComplement,
             "Eliminate the state batches of Problem.set_eliminated_state_batches (the "
             "landmarks of a bundle adjustment) and solve the reduced system with the "
             "built-in supernodal Cholesky (BlockSparseCholesky; sparse_linear_solver_type "
             "is not used).")
      .value("ImplicitSchur", cunls::LinearSystemType::ImplicitSchur,
             "Matrix-free Schur complement solved by block-Jacobi PCG without assembling "
             "off-diagonal blocks of S or its covisibility graph, keeping memory "
             "O(observations + states). Uses host-polled convergence checks (not CUDA "
             "graph-capturable) and whole-batch reductions.");

  nb::enum_<cunls::ColumnScaling>(
      m, "ColumnScaling",
      "Diagonal scaling of the normal equations: none, or hessian_diagonal (S = diag(H)^-1/2, "
      "i.e. 1 / |J column|), which helps when parameters have very different scales.")
      .value("none", cunls::ColumnScaling::None, "No scaling.")
      .value("hessian_diagonal", cunls::ColumnScaling::HessianDiagonal,
             "Scale each column by 1 / sqrt(H_jj) (with a floor).");

  nb::enum_<cunls::JacobianMode>(
      m, "JacobianMode",
      "Selects how a factor batch's Jacobian is obtained: analytic (the "
      "factor's own hand-derived Evaluate() output) or numeric (finite "
      "differences on the manifold tangent space of each referenced state "
      "block, via Problem.add_factor_batch's jacobian_mode_override or "
      "MinimizerOptions.jacobian_mode).")
      .value("analytic", cunls::JacobianMode::kAnalytic,
             "The factor's own hand-derived Jacobians from Evaluate() (default).")
      .value("numeric", cunls::JacobianMode::kNumeric,
             "Finite differences on the tangent space of each referenced state.");

  nb::enum_<cunls::NumericDiffOptions::Method>(
      m, "NumericDiffMethod",
      "Finite-difference scheme used when a factor batch resolves to "
      "JacobianMode.numeric.")
      .value("forward", cunls::NumericDiffOptions::Method::kForward,
             "One-sided: (f(x+eps) - f(x)) / eps. Cheaper, less accurate.")
      .value("central", cunls::NumericDiffOptions::Method::kCentral,
             "Two-sided: (f(x+eps) - f(x-eps)) / (2*eps). Default.");

  nb::class_<cunls::NumericDiffOptions>(
      m, "NumericDiffOptions", "Tuning knobs for numeric (finite-difference) Jacobian computation.")
      .def(nb::init<>())
      .def_rw("method", &cunls::NumericDiffOptions::method,
              "Finite-difference stencil (NumericDiffMethod).")
      .def_rw("relative_step_size", &cunls::NumericDiffOptions::relative_step_size,
              "Per-tangent-coordinate perturbation step size. Default: 1e-4.");

  // --- Minimizer configuration structs ---
  // All fields are read/write so users can tune convergence behaviour
  // from Python before passing the options to a minimizer constructor.

  nb::class_<cunls::MinimizerOptions>(
      m, "MinimizerOptions",
      "Options of GaussNewtonMinimizer, and the base_options of LevenbergMarquardtMinimizer, "
      "AugmentedLagrangianMinimizer and SequentialQuadraticMinimizer (each documents the "
      "fields it reads).")
      .def(nb::init<>())
      .def_rw("max_num_iterations", &cunls::MinimizerOptions::max_num_iterations,
              "Maximum iterations of one minimize() call. Default: 50.")
      .def_rw("real_time", &cunls::MinimizerOptions::real_time,
              "Fixed budget without host synchronization: exactly max_num_iterations "
              "iterations, each with exactly max_line_search_steps line-search evaluations; "
              "the summary has NaN costs and TerminationReason.NotDetermined. The structure "
              "setup synchronizes; with reuse_structure, calls on a structure initialize() (or "
              "an earlier call) set up can be captured in a CUDA graph. In the base_options of "
              "AugmentedLagrangianMinimizerOptions or SequentialQuadraticMinimizerOptions it "
              "makes the whole constrained call real time (SQP: exactly max_num_iterations SQP "
              "iterations of qp_iterations interior-point iterations each). Needs "
              "disable_safety_checks (the default): the safety checks read solver failures "
              "back. Default: False.")
      .def_rw("state_tolerance", &cunls::MinimizerOptions::state_tolerance,
              "Converged when the squared step norm |dx|^2 falls below this (absolute, tangent "
              "units). Default: 1e-6.")
      .def_rw("cost_tolerance", &cunls::MinimizerOptions::cost_tolerance,
              "Converged when the cost falls below this (absolute). Lower it when the final cost "
              "is tiny (exact data, small residual units). Default: 1e-6.")
      .def_rw("max_consecutive_rejected_steps",
              &cunls::MinimizerOptions::max_consecutive_rejected_steps,
              "Stop a subproblem after this many rejected steps in a row (Levenberg-Marquardt: at "
              "full damping); 0 disables. Default: 5.")
      .def_rw(
          "max_line_search_steps", &cunls::MinimizerOptions::max_line_search_steps,
          "Backtracking line search: a step that does not decrease the cost is halved "
          "along the same direction up to this many times; the first shorter step that "
          "decreases the cost is taken (any decreasing step is taken, and LM keeps its damping). "
          "0 (default) disables it.")
      .def_rw("reuse_structure", &cunls::MinimizerOptions::reuse_structure,
              "The problem's structure is unchanged since this minimizer's previous minimize() "
              "or initialize() on it (same batches, connectivity, active/constant counts, "
              "partition): later "
              "calls skip the structure setup. A size change falls back to the full setup. "
              "Default: False.")
      .def_rw("sparse_linear_solver_type", &cunls::MinimizerOptions::sparse_linear_solver_type,
              "Linear solver of each step (SparseLinearSolverType). Default: BlockSparseCholesky "
              "(exact, no dependencies); BlockSparsePCG for graphs with many long-range edges; "
              "cuDSS optional; dense solvers for small dense problems.")
      .def_rw("linear_system", &cunls::MinimizerOptions::linear_system,
              "How each iteration's linear system is formed: LinearSystemType.Assembled "
              "(default) or SchurComplement (needs Problem.set_eliminated_state_batches).")
      .def_rw("column_scaling", &cunls::MinimizerOptions::column_scaling,
              "Diagonal scaling of the normal equations (ColumnScaling): hessian_diagonal helps "
              "when parameters have very different scales. Default: none.")
      .def_rw("jacobian_mode", &cunls::MinimizerOptions::jacobian_mode,
              "Global default JacobianMode for every factor batch, unless "
              "overridden per group via Problem.add_factor_batch's "
              "jacobian_mode_override. Default: JacobianMode.analytic.")
      .def_rw("numeric_diff_options", &cunls::MinimizerOptions::numeric_diff_options,
              "Tuning knobs used whenever a factor batch is evaluated with "
              "JacobianMode.numeric; ignored otherwise.")
      .def_rw("disable_safety_checks", &cunls::MinimizerOptions::disable_safety_checks,
              "When False, the linear solvers check their factorization (BlockSparseCholesky "
              "and Schur pivot flags, cuSOLVER devInfo, QR rank, LDLT pivots; one read-back "
              "each). A failed solve is then a rejected step for Levenberg-Marquardt (more "
              "damping) and a RuntimeError for Gauss-Newton. When True (default) these checks "
              "are skipped for speed: a singular system can give a non-finite step, which is "
              "rejected (summary reason NonFiniteStep). Default: True.");

  nb::enum_<cunls::TerminationReason>(
      m, "TerminationReason", nb::is_arithmetic(),
      "Why a minimizer stopped iterating a (sub)problem, ordered by severity. Convergence: "
      "CostTolerance, StateTolerance, RelativeReductionTolerance (Levenberg-Marquardt, SQP: "
      "a negligible predicted decrease), NoCostDecrease (Gauss-Newton, SQP at a feasible "
      "point, the RANSAC refinement: a step no longer lowered the cost). Not converged: "
      "MaxIterations, MaxRejectedSteps, Infeasible (augmented Lagrangian / SQP: the "
      "constraints are violated and the violation no longer decreases), NonFiniteStep (a "
      "failed linear solve or NaN at the trial states), NonFiniteCost (NaN/Inf cost). Also "
      "NoFreeStates (all states constant) and NotDetermined (real-time solves). Every "
      "minimizer reports these.")
      .value("NotDetermined", cunls::TerminationReason::NotDetermined,
             "Real-time (fixed-iteration) solve: not read back.")
      .value("NoFreeStates", cunls::TerminationReason::NoFreeStates,
             "Every state is constant: nothing to optimize.")
      .value("CostTolerance", cunls::TerminationReason::CostTolerance,
             "Converged: the cost fell below cost_tolerance.")
      .value("StateTolerance", cunls::TerminationReason::StateTolerance,
             "Converged: the squared step norm fell below state_tolerance.")
      .value("RelativeReductionTolerance", cunls::TerminationReason::RelativeReductionTolerance,
             "Converged (Levenberg-Marquardt; SQP at a feasible point): the predicted relative "
             "cost reduction fell below relative_reduction_tolerance.")
      .value("NoCostDecrease", cunls::TerminationReason::NoCostDecrease,
             "Converged (Gauss-Newton; SQP at a feasible point; the RANSAC refinement): a step "
             "no longer lowered the cost.")
      .value("MaxIterations", cunls::TerminationReason::MaxIterations,
             "Not converged: max_num_iterations was reached.")
      .value("MaxRejectedSteps", cunls::TerminationReason::MaxRejectedSteps,
             "Not converged: max_consecutive_rejected_steps steps were rejected in a row.")
      .value("Infeasible", cunls::TerminationReason::Infeasible,
             "Not converged (AugmentedLagrangianMinimizer, SequentialQuadraticMinimizer): the "
             "constraints are violated and the violation no longer decreases; they cannot be "
             "met together near this point.")
      .value("NonFiniteStep", cunls::TerminationReason::NonFiniteStep,
             "Not converged: the last trial steps were not finite (a failed linear solve or NaN "
             "at the trial states).")
      .value("NonFiniteCost", cunls::TerminationReason::NonFiniteCost,
             "Not started, or stopped: a cost or constraint value is NaN or infinite.");

  m.def("is_convergence", &cunls::IsConvergence, nb::arg("reason"),
        "True for the reasons that count as converged (CostTolerance, StateTolerance, "
        "RelativeReductionTolerance, NoCostDecrease); e.g. to test the entries of "
        "subproblem_termination_reasons(). MinimizerSummary.converged() also accepts "
        "NoFreeStates.");

  nb::class_<cunls::MinimizerSummary>(
      m, "MinimizerSummary",
      "Result of every minimizer's minimize(): iterations, costs, the largest constraint "
      "violation, why the solve stopped (termination_reason, message) and the wall time. "
      "Check converged() first; message says what went wrong and what to try. to_dict() "
      "gives a JSON-ready dict, report() a multi-line text.")
      .def_ro("num_iterations", &cunls::MinimizerSummary::num_iterations,
              "Iterations performed: Gauss-Newton / Levenberg-Marquardt iterations, the outer "
              "iterations of the augmented Lagrangian, the SQP iterations, the RANSAC "
              "refinement's iterations.")
      .def_ro("num_inner_iterations", &cunls::MinimizerSummary::num_inner_iterations,
              "Iterations inside them, summed: the augmented Lagrangian's inner "
              "Levenberg-Marquardt iterations, SQP's interior-point iterations; 0 otherwise.")
      .def_ro("initial_cost", &cunls::MinimizerSummary::initial_cost,
              "Total cost 1/2 sum rho(|r|^2) of the states passed in (with constraint "
              "batches: the objective, the cost of the other factors).")
      .def_ro("final_cost", &cunls::MinimizerSummary::final_cost,
              "Total cost of the states written back to the problem.")
      .def_ro("iteration_costs", &cunls::MinimizerSummary::iteration_costs,
              "Total cost at the start of each iteration (Gauss-Newton, Levenberg-Marquardt), "
              "the cost of each refinement iteration (RANSAC); empty for the constrained "
              "minimizers.")
      .def_ro("max_violation", &cunls::MinimizerSummary::max_violation,
              "Largest constraint violation over all rows and subproblems (measured as "
              "constraint_tolerance is); 0 without constraint batches.")
      .def_ro("termination_reason", &cunls::MinimizerSummary::termination_reason,
              "TerminationReason: why the solve stopped (with a partition, the most severe "
              "reason of any subproblem).")
      .def_ro("num_problems_by_reason", &cunls::MinimizerSummary::num_problems_by_reason,
              "Number of subproblems per TerminationReason value (index = int(reason)); empty "
              "for real-time solves.")
      .def_ro("message", &cunls::MinimizerSummary::message,
              "Why the solve stopped and, when it did not converge, the likely causes and what "
              "to try.")
      .def_ro("num_free_parameters", &cunls::MinimizerSummary::num_free_parameters,
              "Number of free (optimized) tangent-space parameters.")
      .def_ro("solve_time_ms", &cunls::MinimizerSummary::solve_time_ms,
              "Wall time of the minimize() call in milliseconds.")
      .def("converged", &cunls::MinimizerSummary::Converged,
           "True when every subproblem stopped at a convergence criterion (or had nothing to "
           "optimize); False at the iteration cap, after repeated rejected steps, or with a "
           "non-finite cost.")
      .def("__repr__", [](const cunls::MinimizerSummary &s) {
        char costs[96];
        std::snprintf(costs, sizeof(costs), "cost %.4g -> %.4g, %.3g ms", s.initial_cost,
                      s.final_cost, s.solve_time_ms);
        std::string violation;
        if (s.max_violation != 0.f) {
          char text[48];
          std::snprintf(text, sizeof(text), ", max violation %.3g", s.max_violation);
          violation = text;
        }
        return std::string("MinimizerSummary(converged=") + (s.Converged() ? "True" : "False") +
               ", reason=" + cunls::ToString(s.termination_reason) +
               ", iterations=" + std::to_string(s.num_iterations) + ", " + costs + violation + ")";
      });

  nb::class_<cunls::LevenbergMarquardtMinimizerOptions>(
      m, "LevenbergMarquardtMinimizerOptions", "Options for the Levenberg-Marquardt minimizer.")
      .def(nb::init<>())
      .def_rw("base_options", &cunls::LevenbergMarquardtMinimizerOptions::base_options,
              "Options common to all minimizers (MinimizerOptions). Set fields on it, e.g. "
              "options.base_options.max_num_iterations = 100.")
      .def_rw("initial_lambda", &cunls::LevenbergMarquardtMinimizerOptions::initial_lambda,
              "Initial damping lambda in [0, lambda_max]; larger is more conservative (closer to "
              "gradient descent). 0 (Gauss-Newton steps) is allowed. Default: 1e-3.")
      .def_rw("relative_reduction_tolerance",
              &cunls::LevenbergMarquardtMinimizerOptions::relative_reduction_tolerance,
              "Converged when the cost reduction the linear model predicts, relative to the cost, "
              "falls below this. Default: 1e-6.")
      .def_rw("lambda_upscale", &cunls::LevenbergMarquardtMinimizerOptions::lambda_upscale,
              "Damping growth on a rejected step (> 1); the k-th rejection in a row multiplies "
              "lambda by lambda_upscale * 2^(k-1). Default: 2.")
      .def_rw("lambda_downscale", &cunls::LevenbergMarquardtMinimizerOptions::lambda_downscale,
              "Damping factor in (0, 1] on a very successful step (rho > "
              "lambda_downscale_threshold). Default: 0.5.")
      .def_rw("lambda_max", &cunls::LevenbergMarquardtMinimizerOptions::lambda_max,
              "Largest damping (>= lambda_min). Default: 1e6.")
      .def_rw("lambda_min", &cunls::LevenbergMarquardtMinimizerOptions::lambda_min,
              "Smallest damping (> 0). Default: 1e-6.")
      .def_rw("min_diagonal", &cunls::LevenbergMarquardtMinimizerOptions::min_diagonal,
              "Floor of the diagonal the damping scales, lambda * max(diag(H), min_diagonal), "
              "so unobservable unknowns (zero Jacobian columns) get a zero step instead of a "
              "singular system. Default: 1e-6.")
      .def_rw("step_accept_threshold",
              &cunls::LevenbergMarquardtMinimizerOptions::step_accept_threshold,
              "Accept a step when rho = actual / predicted cost reduction >= this. Default: 0.25.")
      .def_rw("lambda_downscale_threshold",
              &cunls::LevenbergMarquardtMinimizerOptions::lambda_downscale_threshold,
              "Lower the damping when rho > this. Default: 0.75.");
}
