#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'usage: prepare_graph_sources.sh SGLANG_BACKEND_FILE TMS_ENTRYPOINT_FILE NEW_OUTPUT_DIR' >&2
    exit 2
fi
recipe=$(cd -- "$(dirname -- "$0")" && pwd -P)
destination=$3
[[ ! -e $destination && ! -L $destination ]]
scratch=$(mktemp -d -- "$(dirname -- "$destination")/.graph-sources.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp -- "$1" "$scratch/npu_cudagraph_backend.py"
cp -- "$2" "$scratch/entrypoint.py"
(
    cd -- "$scratch"
    sha256sum -c <<'HASH'
157a61b9dd8ea8a2214dae08696b85c037d6d24dbf3c198adacff583b398865d  npu_cudagraph_backend.py
ba601a8e3c0969bd830e1ec69f301c5d33f80557b8997cee2457838639c28e3f  entrypoint.py
HASH
    patch --batch --fuzz=0 -p1 < "$recipe/graph-capture.patch"
    sha256sum npu_cudagraph_backend.py entrypoint.py > SHA256SUMS
)
mv -Tn -- "$scratch" "$destination"
[[ ! -e $scratch ]]
