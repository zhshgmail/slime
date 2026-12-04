#!/usr/bin/env python3
"""Assemble the supplied source exports offline. Never edit an input checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PINS = {
    "slime-ascend": "8216e89e69371d21c9871aad7d69f638ce44316e",
    "mcore": "1dcf0dafa884ad52ffb243625717a3471643e087",
    "bridge": "35b4ebfc486fb15dcc0273ceea804c3606be948a",
    "mbridge": "89eb10887887bc74853f89a4de258c0702932a1c",
    "te": "47d604491f2fb6f284fa470352b127ca20e5eaea",
    "adaptor": "f707a3b6eb9981532c3419c08ea40a8bb5962af5",
}
PATCHES = {"mcore": "megatron", "bridge": "megatron-bridge", "mbridge": "mbridge", "te": "transformer_engine_npu"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def apply(root, patch):
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch.resolve())], cwd=root,
                   env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.resolve().parent)}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("../source"))
    parser.add_argument("--deps", type=Path, default=Path("../deps"))
    parser.add_argument("--output", type=Path, default=Path("runtime"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as scratch:
        dest = Path(scratch) / "runtime"
        dest.mkdir()
        ignore = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")
        for name, rev in PINS.items():
            if (args.deps / (name + ".commit")).read_text().split()[-1] != rev:
                raise ValueError(f"unexpected supplier revision: {name}")
        shutil.copytree(args.source, dest / "slime", symlinks=True, ignore=ignore)
        input_hash = hashlib.sha256(json.dumps(inventory(dest / "slime"), sort_keys=True).encode()).hexdigest()
        if input_hash != (ROOT / "upstream.sha256").read_text().strip():
            raise ValueError("original Slime export content differs from intake")
        apply(dest / "slime", ROOT / "ascend.patch")
        patches = {}
        supplier = args.deps / "slime-ascend/docker/npu_patch/v0.3.0"
        for name in ("mcore", "bridge", "te", "adaptor", "mbridge"):
            target = dest / name
            shutil.copytree(args.deps / name, target, symlinks=True, ignore=ignore)
            if name in PATCHES:
                for patch in sorted((supplier / PATCHES[name]).glob("*.patch")):
                    apply(target, patch)
                    patches[str(patch.relative_to(supplier))] = digest(patch)
        (dest / "build.json").write_text(json.dumps({"pins": PINS, "patches": patches,
                                "upstream_contents": input_hash, "slime_patch": digest(ROOT / "ascend.patch")}, indent=2))
        files = inventory(dest)
        if (ROOT / "runtime.sha256").exists():
            actual = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
            if actual != (ROOT / "runtime.sha256").read_text().strip():
                raise ValueError("effective source content differs from the locally tested build")
        (dest / "files.json").write_text(json.dumps(files, sort_keys=True))
        dest.rename(args.output)
    print(f"Staged {len(files)} files and {len(patches)} ordered supplier patches in {args.output}")


if __name__ == "__main__":
    main()
