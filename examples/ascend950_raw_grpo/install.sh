#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
. ./env.sh
wh=${1:-wheelhouse}
py=${PYTHON:-python3}
mkdir -p install-record
"$py" -m venv --system-site-packages .venv
.venv/bin/python - <<'PY'
import json, importlib.metadata as m, sys
from pathlib import Path
keys = ['torch','torch-npu','sglang','torch-memory-saver','sgl-kernel-npu','ray','sglang-router']
installed = {d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions() if d.metadata['Name']}
print(sys.version)
Path('install-record/image-packages.json').write_text(json.dumps({k:installed.get(k) for k in keys},indent=2))
PY
# Keep the image's CANN-bound torch, SGLang and native extensions. Install only workload Python dependencies.
.venv/bin/python - "$wh" <<'PY'
import json, pathlib, hashlib, sys
for wheel, expected in json.load(open('available-wheels.json'))['ray_router_sha256'].items():
    p = pathlib.Path(sys.argv[1]) / wheel
    assert hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() == expected, p
PY
.venv/bin/python -m pip --disable-pip-version-check install --no-index --find-links "$wh" \
    ray==2.59.0 sglang-router==0.3.2 numpy==1.26.4 pyarrow pylatexenc sympy \
    omegaconf blobfile tensorboard wandb httpx 2>&1 | tee install-record/pip.log
.venv/bin/python -m pip list --format=json > install-record/packages.json
.venv/bin/python target_inventory.py > install-record/providers.json
