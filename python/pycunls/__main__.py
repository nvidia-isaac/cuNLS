# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Command line of pycunls.

    python -m pycunls guide              # the agent guide (how to use pycunls, conventions, fixes)
    python -m pycunls doctor [--json]    # check the GPU (via Warp), the native module, a solve
    python -m pycunls describe NAME      # one built-in state or factor batch
    python -m pycunls catalog [QUERY]    # list the built-in state and factor batches
"""

import argparse
import json
import pathlib
import platform
import sys
from typing import Callable, List, Tuple


def _guide() -> str:
    return (pathlib.Path(__file__).with_name("AGENT_GUIDE.md")).read_text()


def _check(name: str, fn: Callable[[], str], fix: str, required: bool = True,
           needs: Tuple[dict, ...] = ()):
    failed = [n["check"] for n in needs if not n["ok"]]
    if failed:  # a check that failed before explains this one
        return {"check": name, "ok": False, "detail": f"skipped: needs {', '.join(failed)}",
                "fix": f"fix {', '.join(failed)} first", "required": required}
    try:
        return {"check": name, "ok": True, "detail": fn(), "required": required}
    except Exception as exc:  # noqa: BLE001 -- report every failure
        return {"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}",
                "fix": fix, "required": required}


def doctor() -> Tuple[bool, List[dict]]:
    """Runs the environment checks; returns (all required checks passed, the results)."""
    results = []

    def python_version():
        if sys.version_info < (3, 10):
            raise RuntimeError(f"Python {platform.python_version()} < 3.10")
        return platform.python_version()

    def warp_gpu():
        import warp as wp
        if hasattr(wp, "LOG_WARNING"):  # Warp >= 1.14; this check reports the GPU, no banner
            wp.config.log_level = wp.LOG_WARNING
        if not wp.is_cuda_available():
            raise RuntimeError(f"Warp {wp.__version__} finds no CUDA device")
        dev = wp.get_cuda_device()
        return f"Warp {wp.__version__}, GPU {dev.ordinal}: {dev.name} (sm_{dev.arch})"

    def native():
        import pycunls
        from pycunls import _pycunls_core  # the original import error, if any
        return f"pycunls {pycunls.__version__} ({pathlib.Path(_pycunls_core.__file__).name})"

    def prior_problem(x, target):
        """One 3-vector state x pulled to target ((1, 3) device arrays)."""
        import pycunls
        states = pycunls.VectorStateBatch(x, 1)
        states.set_num_active_states(1)
        prior = pycunls.PriorVectorFactorBatch(target, 1)
        prior.set_num_active_factors(1)
        problem = pycunls.Problem()
        problem.add_state_batch(states)
        problem.add_factor_batch(prior, [states.state_device_ptr(0)])
        return problem

    def solve():
        import numpy as np
        import warp as wp
        import pycunls
        x = wp.array([[5.0, -3.0, 2.0]], dtype=float)
        target = wp.array([[1.0, 2.0, 3.0]], dtype=float)
        problem = prior_problem(x, target)
        summary = pycunls.LevenbergMarquardtMinimizer().minimize(pycunls.CudaStream(), problem)
        if not summary.converged() or float(np.abs(x.numpy() - target.numpy()).max()) > 1e-3:
            raise RuntimeError(summary.message)
        return f"{summary.num_iterations} iterations, {summary.solve_time_ms:.1f} ms"

    def fit():
        import numpy as np
        import warp as wp
        import pycunls

        @wp.func
        def line(x: float, p: wp.vec2) -> float:
            return p[0] * x + p[1]

        xs = np.linspace(0, 2, 20)
        res = pycunls.fit(line, xs, 2 * xs - 1, p0=[0, 0])
        if not np.allclose(res.params, [2, -1], atol=1e-3):
            raise RuntimeError(f"fit returned {res.params}")
        return "line fit ok"

    def cudss():
        import warp as wp
        import pycunls
        problem = prior_problem(wp.array([[5.0, -3.0, 2.0]], dtype=float),
                                wp.zeros((1, 3), dtype=float))
        options = pycunls.MinimizerOptions()
        options.sparse_linear_solver_type = pycunls.SparseLinearSolverType.cuDSS
        pycunls.GaussNewtonMinimizer(options).minimize(pycunls.CudaStream(), problem)
        return "cuDSS solver available"

    results.append(_check("python", python_version, "use Python 3.10 or newer"))
    gpu = _check("gpu", warp_gpu, "pip install \"warp-lang>=1.18\" and an R580 or newer driver "
                 "(CUDA 13, which pycunls and Warp's PyPI wheels need); check nvidia-smi and "
                 "CUDA_VISIBLE_DEVICES")
    module = _check("native module", native, "reinstall the wheel with its CUDA libraries "
                    "(pip install --force-reinstall pycunls-cu13), or check that LD_LIBRARY_PATH "
                    "names no older CUDA 13 libraries")
    results += [gpu, module]
    solved = _check("solve", solve, "run with CUNLS_LOG_LEVEL=debug and report the output",
                    needs=(gpu, module))
    results.append(solved)
    results.append(_check("fit", fit, "check the solve result above", needs=(solved,)))
    def torch_layer():
        import torch
        import pycunls.torch as pt

        class Prior(pt.Factor):
            def residual(self, x: pt.SE3, target: pt.Data(pt.SE3)):
                return x.minus(target)

        target = pt.SE3.exp(rotation=torch.tensor([0.1, 0.2, 0.3], device="cuda"),
                            translation=torch.tensor([1.0, 2.0, 3.0], device="cuda"))
        p = pt.Problem()
        x = p.add_state(pt.SE3, 1)
        p.add_factor(Prior(), x, target=target)
        sol = pt.Solver(compile=False)(p)[x]
        if not float(sol.minus(target).abs().max()) <= 1e-4:    # (true for NaN)
            raise RuntimeError("the solve did not reach the target")
        return f"torch {torch.__version__} (CUDA {torch.version.cuda})"

    results.append(_check("torch", torch_layer, "optional (pycunls.torch only): pip install torch "
                          "--index-url https://download.pytorch.org/whl/cu130, then "
                          "pip install \"pycunls-cu13[torch]\"", required=False,
                          needs=(gpu, module)))
    results.append(_check("cudss", cudss, "optional (SparseLinearSolverType.cuDSS only): pip "
                          "install nvidia-cudss-cu13==0.8.*, or put a cuDSS 0.8 libcudss.so "
                          "on LD_LIBRARY_PATH", required=False,
                          needs=(gpu, module)))
    ok = all(r["ok"] for r in results if r["required"])
    return ok, results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pycunls", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("guide", help="print the agent guide")
    d = sub.add_parser("doctor", help="check the environment")
    d.add_argument("--json", action="store_true", help="one JSON object instead of text")
    s = sub.add_parser("describe", help="describe a built-in state or factor batch")
    s.add_argument("name")
    c = sub.add_parser("catalog", help="list the built-in state and factor batches")
    c.add_argument("query", nargs="?")
    args = parser.parse_args(argv)

    if args.command == "guide":
        print(_guide())
        return 0
    if args.command == "describe":
        from pycunls.catalog import describe  # no GPU or native module needed
        try:
            print(describe(args.name))
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 1
        return 0
    if args.command == "catalog":
        from pycunls.catalog import catalog
        for entry in catalog(query=args.query):
            print(f"{entry['name']:<46} {entry['kind']:<7} {entry.get('use', entry.get('layout'))}")
        return 0
    ok, results = doctor()
    if args.json:
        print(json.dumps({"ok": ok, "checks": results}))
    else:
        for r in results:
            mark = "ok  " if r["ok"] else ("FAIL" if r["required"] else "skip")
            print(f"[{mark}] {r['check']:<14} {r['detail']}")
            if not r["ok"]:
                print(f"       fix: {r['fix']}")
        print("pycunls is ready." if ok else "pycunls is NOT ready: see the failed checks.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
