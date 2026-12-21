"""Local settings kept out of the repository: the shared output root and Fileglancer data links (a key gives read
access to everything under its directory, and paths name people and projects).

The file is TOML, read from $LICONN_ERR_CONFIG, else ./liconn-err.toml (gitignored), else
$XDG_CONFIG_HOME/liconn-err/config.toml (~/.config by default):

    root = "/path/to/shared/results"     # analyze without --out writes to root/<experiment>/<variant>/s<level>

    [data_links]                         # directory = Fileglancer sharing key
    "/path/to/shared/results" = "<key>"

    [file_shares]                        # mount point = Fileglancer file share name (for file-browser links)
    "/path/to" = "path_to"
"""

from __future__ import annotations

import os
import tomllib
from functools import cache
from pathlib import Path

CONFIG_ENV = "LICONN_ERR_CONFIG"
ROOT_ENV = "LICONN_ERR_ROOT"
LOCAL_NAME = "liconn-err.toml"


def config_path() -> Path | None:
    """The config file in use, or None. $LICONN_ERR_CONFIG must name an existing file."""
    if env := os.environ.get(CONFIG_ENV):
        path = Path(env).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"${CONFIG_ENV} names a missing file: {path}")
        return path
    user = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "liconn-err" / "config.toml"
    return next((p for p in (Path.cwd() / LOCAL_NAME, user) if p.is_file()), None)


@cache
def _read(path: str, mtime: float) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_config() -> dict:
    """The settings in the config file ({} without one); re-read when the file changes."""
    path = config_path()
    return _read(str(path), path.stat().st_mtime) if path else {}


def configured_root() -> Path | None:
    """The shared output root: $LICONN_ERR_ROOT (which `analyze --root` sets), else `root` in the config file."""
    root = os.environ.get(ROOT_ENV) or load_config().get("root")
    return Path(root).expanduser() if root else None


def write_text_atomic(path: str | Path, text: str) -> None:
    """Write `text` whole, then rename it into place: another job reading `path` (the index reads every analysis's
    events.json; cluster jobs finish at any time) never sees half a file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _table(name: str) -> dict[str, str]:
    return {str(k).rstrip("/") or "/": str(v) for k, v in load_config().get(name, {}).items()}


def configured_data_links() -> dict[str, str]:
    return _table("data_links")


def configured_file_shares() -> dict[str, str]:
    return _table("file_shares")
