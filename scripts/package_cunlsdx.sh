#!/bin/bash
# Packages cuNLSDx (header-only device functions for NLS) as its own source archive:
#   <output dir>/cunlsdx-<version>.tar.gz   (+ .sha256)
# holding cunlsdx-<version>/ with the headers, docs, examples, tests, benchmarks, the CMake
# package files and the license. One archive serves every platform and CUDA version (nothing is
# compiled). Packs the files git tracks or would track (.gitignore'd build trees are left out).
#
# Usage: scripts/package_cunlsdx.sh <output dir>
# Then:  tar xzf cunlsdx-<version>.tar.gz && cmake -S cunlsdx-<version> -B build
set -euo pipefail

OUTPUT_DIR=${1:?"Usage: $0 <output dir>. Fix: pass the directory to write the archive to."}
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"

VERSION=$(sed -n 's/^project(cunlsdx VERSION \([0-9.]*\).*/\1/p' cunlsdx/CMakeLists.txt)
if [ -z "$VERSION" ]; then
  echo "package_cunlsdx: no 'project(cunlsdx VERSION x.y.z ...)' in cunlsdx/CMakeLists.txt." \
       "Fix: restore the version in the project() call." >&2
  exit 1
fi
NAME="cunlsdx-${VERSION}"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/$NAME"

# Tracked and untracked-but-not-ignored files under cunlsdx/, paths relative to cunlsdx/.
# Files deleted in the working tree but still in the index are skipped.
git ls-files -z --cached --others --exclude-standard -- cunlsdx |
  while IFS= read -r -d '' path; do
    if [ -f "$path" ]; then printf '%s\0' "${path#cunlsdx/}"; fi
  done |
  (cd cunlsdx && xargs -0 -r cp --parents -t "$STAGE/$NAME")
cp LICENSE NOTICE "$STAGE/$NAME/"
git rev-parse HEAD > "$STAGE/$NAME/COMMIT"

# The archive must hold a usable library and its documentation.
for required in CMakeLists.txt cmake/cunlsdxConfig.cmake.in README.md docs/README.md \
                include/cunlsdx/cunlsdx.cuh LICENSE; do
  if [ ! -f "$STAGE/$NAME/$required" ]; then
    echo "package_cunlsdx: $required is missing from the archive." \
         "Fix: restore cunlsdx/$required (or update this list)." >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR"
ARCHIVE="$(cd "$OUTPUT_DIR" && pwd)/${NAME}.tar.gz"
tar --sort=name --owner=0 --group=0 --numeric-owner -czf "$ARCHIVE" -C "$STAGE" "$NAME"
(cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "package_cunlsdx: wrote $ARCHIVE ($(find "$STAGE/$NAME" -type f | wc -l) files)"
