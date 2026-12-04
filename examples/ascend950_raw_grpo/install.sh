#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
. ./env.sh
wh=${1:-wheelhouse}
py=${PYTHON:-python3}
# Serialize installs into this venv and retain the previous attempt's receipts.
exec 9>.slime-install.lock
flock 9
if [[ -d install-record ]]; then
    previous=$(mktemp -d install-record.previous.XXXXXXXX)
    mv -- install-record "$previous/records"
fi
mkdir install-record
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
.venv/bin/python - "$wh" > install-record/pinned-wheels.txt <<'PY'
import json
from pathlib import Path
import sys

wheels = json.loads(Path("available-wheels.json").read_text())["pinned_wheels_sha256"]
for name, digest in wheels.items():
    print((Path(sys.argv[1]) / name).resolve(strict=True).as_uri() + "#sha256=" + digest)
PY
# A different build can have the same version in the image or the wheelhouse.
.venv/bin/python -m pip --disable-pip-version-check install --no-index --no-deps --force-reinstall \
    --report install-record/pinned-install.json -r install-record/pinned-wheels.txt 2>&1 | tee install-record/pip.log
.venv/bin/python -m pip --disable-pip-version-check install --no-index --find-links "$wh" \
    -r install-record/pinned-wheels.txt numpy==1.26.4 scipy==1.13.1 pyarrow pylatexenc sympy \
    omegaconf blobfile tensorboard wandb httpx 2>&1 | tee -a install-record/pip.log
.venv/bin/python - <<'PY'
import importlib.metadata
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

wheels = json.loads(Path("available-wheels.json").read_text())["pinned_wheels_sha256"]
actual = {}
for package in ("ray", "sglang-router", "pyarrow"):
    dist = importlib.metadata.distribution(package)
    origin = json.loads(dist.read_text("direct_url.json"))
    name = Path(unquote(urlsplit(origin["url"]).path)).name
    actual[name] = origin["archive_info"]["hashes"]["sha256"]
if actual != wheels:
    raise ValueError(f"Installed wheel origins differ from the recipe: {actual}")
Path("install-record/verified-wheels.json").write_text(json.dumps(actual, indent=2))
PY
# The stock Arrow build can require NumPy 2 even at a matching package version.
.venv/bin/python - <<'CHECK'
import numpy as np
from scipy import sparse
import pyarrow as pa
import pyarrow.parquet as pq

assert sparse.eye(2).toarray().shape == (2, 2)
table = pa.table({"value": np.array([1, 2], dtype=np.int64)})
buffer = pa.BufferOutputStream()
pq.write_table(table, buffer)
assert pq.read_table(pa.BufferReader(buffer.getvalue())).equals(table)
CHECK
.venv/bin/python -m pip list --format=json > install-record/packages.json
.venv/bin/python target_inventory.py > install-record/providers.json
