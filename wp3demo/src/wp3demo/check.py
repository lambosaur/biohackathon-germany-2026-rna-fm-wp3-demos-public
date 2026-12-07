"""Check that the data of config.toml is complete.

Usage (in a demo folder, after ``uv sync``)::

    uv run python -m wp3demo.check            # paths and file count
    uv run python -m wp3demo.check --sha256   # also the checksums (slow, reads about 125 GB)

The manifests list paths relative to the folder of the precompute outputs.
The first part of each path (for example ``precomputed``) is a key of config.toml.
Other files (REPORT.md, SOURCES.md) are found next to the manifest.
README.md of the precompute outputs is found as README_outputs.md next to the manifest if
that file exists (precomputed_results/README.md is the README of the folder, in git).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from . import config

RENAMED = {"README.md": "README_outputs.md"}


def _target(rel: str, manifest: Path) -> Path:
    if rel in RENAMED and (manifest.parent / RENAMED[rel]).is_file():
        return manifest.parent / RENAMED[rel]
    head, _, rest = rel.partition("/")
    if rest and head in config.PATHS:
        return config.PATHS[head] / rest
    return manifest.parent / rel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sha256", action="store_true", help="also compare the checksums")
    args = parser.parse_args(argv)

    print(config.summary())
    bad = 0
    for manifest in config.MANIFESTS:
        if not manifest.is_file():
            print(f"MISSING manifest {manifest}")
            bad += 1
            continue
        n = missing = wrong = 0
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(maxsplit=1)
            rel = rel.lstrip("*")
            target = _target(rel, manifest)
            n += 1
            if not target.is_file():
                missing += 1
                if missing <= 5:
                    print(f"  missing: {target}")
            elif args.sha256 and _sha256(target) != digest:
                wrong += 1
                print(f"  checksum differs: {target}")
        state = "OK" if missing == wrong == 0 else "INCOMPLETE"
        print(
            f"{manifest.name}: {n} files, {missing} missing, {wrong} wrong checksum"
            f"{'' if args.sha256 else ' (not checked)'}: {state}"
        )
        bad += missing + wrong
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
