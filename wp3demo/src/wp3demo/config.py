"""Read the paths of the WP3 demos from one TOML file.

The file is ``config.toml`` at the root of the repository.
Set WP3_CONFIG to the path of another file to use it instead.
A relative path in the file starts at the folder of the file.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

CONFIG_NAME = "config.toml"
ENV_VAR = "WP3_CONFIG"

# Package location: <repo>/wp3demo/src/wp3demo/config.py, so parents[3] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def config_file() -> Path:
    """The config file: WP3_CONFIG if set, else config.toml at the repository root."""
    env = os.environ.get(ENV_VAR)
    if env:
        path = Path(env).expanduser()
    else:
        # The repository root first; then the current folder and its parents
        # (for an installation that is not editable).
        starts = [_REPO_ROOT, Path.cwd(), *Path.cwd().parents]
        path = next(
            (p / CONFIG_NAME for p in starts if (p / CONFIG_NAME).is_file()), _REPO_ROOT / CONFIG_NAME
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}. Set {ENV_VAR} or restore {CONFIG_NAME}."
        )
    return Path(os.path.abspath(path))


def _resolve(base: Path, value: str) -> Path:
    # normpath, not resolve: a path through a symbolic link keeps the link.
    p = Path(value).expanduser()
    return Path(os.path.normpath(p if p.is_absolute() else base / p))


OUTPUT_KEYS: set[str] = set()  # keys of [outputs]: folders that the notebooks make


def load() -> tuple[Path, dict[str, Path], list[Path]]:
    """Read the config file.

    Returns the config file, a dict of named paths (all sections in one
    namespace) and the list of manifest files.
    """
    path = config_file()
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    base = path.parent
    paths: dict[str, Path] = {}
    manifests: list[Path] = []
    OUTPUT_KEYS.clear()
    for section, values in raw.items():
        if section == "outputs":
            OUTPUT_KEYS.update(values)
        for key, value in values.items():
            if key == "manifests":
                manifests = [_resolve(base, v) for v in value]
            elif key in paths:
                raise ValueError(f"{path}: key {key!r} is in more than one section")
            else:
                paths[key] = _resolve(base, value)
    return path, paths, manifests


FILE, PATHS, MANIFESTS = load()


def path(key: str) -> Path:
    """The path of one config key, for example ``path("precomputed")``."""
    if key not in PATHS:
        raise KeyError(f"{key!r} is not in {FILE}. Keys: {sorted(PATHS)}")
    return PATHS[key]


def _show(p: Path) -> str:
    """The path relative to the folder of the config file if it is inside it, else the full path."""
    try:
        return str(p.relative_to(FILE.parent))
    except ValueError:
        return str(p)


def summary() -> str:
    """One line per config key: the key, the state and the path.

    OK: the path exists. MISSING: an input path does not exist.
    NOT YET: an output folder that a notebook makes when it is necessary.
    """
    lines = [f"config: {FILE.name if FILE.parent == _REPO_ROOT else FILE}"]
    for key, p in PATHS.items():
        if p.exists():
            state = "OK     "
        elif key in OUTPUT_KEYS:
            state = "NOT YET"
        else:
            state = "MISSING"
        lines.append(f"  {key:24s} {state} {_show(p)}")
    return "\n".join(lines)
