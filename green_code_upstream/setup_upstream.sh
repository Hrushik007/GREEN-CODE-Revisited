#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GC_ROOT="${GC_ROOT:-$(cd "$HERE/.." && pwd)}"
TMP="$(mktemp -d)"
git clone -q https://github.com/Large-scale-Sustainable-Computing-LSC/green-code "$TMP/green-code"
git -C "$TMP/green-code" checkout -q 56981c9693749b7a1d8a50fcda398ea5e0931832
git -C "$TMP/green-code" apply "$HERE/green-code-changes.patch"
cp -rn "$TMP/green-code/." "$HERE/"
rm -rf "$HERE/.git" "$TMP"
echo "GREEN-CODE @ 56981c9 (+ green-code-changes.patch) is in $HERE"
echo "Released GREEN-CODE models: download https://doi.org/10.5281/zenodo.14543583 and put the OPT Java model in $GC_ROOT/models/opt-java"
