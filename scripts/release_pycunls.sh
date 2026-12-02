#!/bin/bash
# Publishes the built wheel filenames unchanged as public GitHub release assets, plus every file
# in $EXTRA_ASSET_DIR when set (the cuNLSDx source archive, scripts/package_cunlsdx.sh).
set -euo pipefail

: "${RELEASE_TAG:?Expected v<version>}"
: "${RELEASE_COMMIT:?Expected the built checkout SHA}"
: "${GH_REPO:?Expected nvidia-isaac/cuNLS}"
[ "$GH_REPO" = nvidia-isaac/cuNLS ] || { echo "Only the canonical repository releases wheels." >&2; exit 1; }
[[ "$RELEASE_TAG" = v* ]] || { echo "Expected a v<version> tag." >&2; exit 1; }

sha256sum --check pypi-manifest.sha256
jq -r '.wheels[] | "\(.sha256)  \(.path)"' pypi-manifest.json | sha256sum --check
validated_paths=$(jq -er '.wheels[].path' pypi-manifest.json)
mapfile -t wheels <<< "$validated_paths"
extra_assets=()
if [ -n "${EXTRA_ASSET_DIR:-}" ]; then
  mapfile -t extra_assets < <(find "$EXTRA_ASSET_DIR" -maxdepth 1 -type f | sort)
  [ "${#extra_assets[@]}" -gt 0 ] || { echo "EXTRA_ASSET_DIR=$EXTRA_ASSET_DIR has no files. Fix: run scripts/package_cunlsdx.sh $EXTRA_ASSET_DIR first." >&2; exit 1; }
fi

# gh attaches every asset to a draft before publishing the immutable release.
gh release create "$RELEASE_TAG" "${wheels[@]}" "${extra_assets[@]}" pypi-manifest.json pypi-manifest.sha256 --verify-tag \
  --target "$RELEASE_COMMIT" --title "cuNLS $RELEASE_TAG" \
  --notes "Built from commit $RELEASE_COMMIT. Wheels require the matching CUDA toolkit; the Python import remains pycunls. cunlsdx-<version>.tar.gz: the header-only cuNLSDx sources and docs (docs/README.md inside)."
