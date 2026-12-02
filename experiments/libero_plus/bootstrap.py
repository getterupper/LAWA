"""Runtime bootstrap for vendored LIBERO-plus.

LIBERO and LIBERO-plus both import as ``libero``.  These helpers keep the
LIBERO-plus import path local to the dedicated plus entrypoints, so the regular
LIBERO evaluation path keeps using the environment's installed package.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import gettempdir

import yaml


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def setup_libero_plus(vendor_root: str | os.PathLike[str] | None = None) -> Path:
    """Put the vendored LIBERO-plus package first on ``sys.path``.

    Returns the resolved vendor root.  The generated LIBERO config lives under
    a temporary directory by default to avoid touching ``~/.libero`` or the normal LIBERO
    installation.
    """

    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "lawa_mpl_config"))
    Path(os.environ["MPLCONFIGDIR"]).expanduser().mkdir(parents=True, exist_ok=True)

    src_root = _project_root() / "src"
    src_root_str = str(src_root)
    if src_root_str not in sys.path:
        sys.path.insert(0, src_root_str)

    root = Path(vendor_root) if vendor_root is not None else _project_root() / "third_party" / "LIBERO-plus"
    root = root.expanduser().resolve()
    package_root = root / "libero"
    benchmark_root = package_root / "libero"
    if not benchmark_root.exists():
        raise FileNotFoundError(
            f"LIBERO-plus vendor package not found at {benchmark_root}. "
            "Expected third_party/LIBERO-plus/libero/libero."
        )

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    config_dir = Path(
        os.environ.get("LAWA_LIBERO_PLUS_CONFIG_DIR", str(Path(gettempdir()) / "lawa_libero_plus_config"))
    ).expanduser()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)

    config = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(package_root / "datasets"),
        "assets": str(benchmark_root / "assets"),
    }
    config_file = config_dir / "config.yaml"
    tmp_config_file = config_dir / f"config.{os.getpid()}.tmp"
    with tmp_config_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=True)
    os.replace(tmp_config_file, config_file)

    return root
