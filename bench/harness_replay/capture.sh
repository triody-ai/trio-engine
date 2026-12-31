#!/usr/bin/env bash
set -euo pipefail
repo=${1:?Usage: capture.sh TACO_DIR TRACE.json.gz [REV]}
output=${2:?Missing output path}
rev=$(git -C "$repo" rev-parse --verify "${3:-HEAD}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$repo" archive "$rev" harness/src harness/package.json | tar -xf - -C "$tmp"
ln -s "$(cd "$repo/harness/node_modules" && pwd)" "$tmp/harness/node_modules"
cp "$(dirname "$0")/capture.mjs" "$tmp/"
node --experimental-strip-types "$tmp/capture.mjs" "$rev" "$output"
