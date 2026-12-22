#!/bin/bash
# Installs the exact wheel and its extras inside the CUDA image.
set -euo pipefail
shopt -s nullglob
wheels=(/cunls_install/*.whl)
if [ "${#wheels[@]}" -ne 1 ]; then
  echo "Expected one wheel in /cunls_install; build into a separate directory for each matrix cell." >&2
  exit 1
fi
# The wheels are CUDA 13 builds and use the image's CUDA libraries.
cuda=$(sed -n 's/.*release \([0-9]*\)\..*/\1/p' <(/usr/local/cuda/bin/nvcc --version))
if [ "$cuda" != "13" ]; then
  echo "test_pycunls.sh: the image has CUDA $cuda, but pycunls wheels need CUDA 13 (got $cuda," \
       "expected 13). Fix: ./scripts/build_pycunls_in_docker.sh <wheel_dir> (builds the CUDA 13" \
       "image cunls:local), then run this test again." >&2
  exit 1
fi
# Test with the Python the wheel was built for (its tag, e.g. cp313), in a fresh environment.
tag=$(basename "${wheels[0]}" | cut -d- -f3)
uv venv --seed --python "${tag:2:1}.${tag:3}" /tmp/test-venv
# The PyTorch layer's tests need a CUDA 13 torch, from PyTorch's index (PyPI's default build may
# target another CUDA), resolved together with the wheel: torch pins exact NVIDIA library releases,
# and a later install would replace them with newer ones. WITH_TORCH=0 tests without torch (pycunls must not need it);
# TORCH_REQUIREMENT (e.g. "torch==2.9.*") pins the release, empty: the newest.
torch_args=()
if [ "${WITH_TORCH:-1}" != "0" ]; then
  torch_args=(--torch-backend cu130 "${TORCH_REQUIREMENT:-torch}")
  # One copy of each CUDA library, as in a user's environment: the pip packages torch loads. The
  # image's (LD_LIBRARY_PATH comes first) may be of another release and not link with them. The
  # cell without torch tests the image's.
  unset LD_LIBRARY_PATH
fi
# WARP_REQUIREMENT (e.g. "warp-lang==1.18.*") constrains Warp; empty: the newest the wheel allows.
uv pip install --python /tmp/test-venv/bin/python "${wheels[0]}[test]" "${torch_args[@]}" \
  ${WARP_REQUIREMENT:+"$WARP_REQUIREMENT"}
cd /cunls
/tmp/test-venv/bin/python -m pytest python/tests/ --junitxml=/cunls_install/python-test-results.xml -v
