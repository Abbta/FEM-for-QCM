"""JSON, source hashing and environment provenance helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import netgen
import ngsolve
import numpy as np



def json_value(value):
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, np.ndarray):
        return [json_value(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_files(paths: list[Path], root: Path) -> tuple[str, dict[str, str]]:
    records = {}
    aggregate = hashlib.sha256()
    for path in sorted(paths):
        digest = sha256_file(path)
        relative = path.relative_to(root).as_posix()
        records[relative] = digest
        aggregate.update(relative.encode())
        aggregate.update(digest.encode())
    return aggregate.hexdigest(), records


def environment_record(root: Path) -> dict:
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        pip_freeze = freeze.stdout.splitlines() if freeze.returncode == 0 else None
        pip_freeze_error = freeze.stderr.strip() or None
    except subprocess.TimeoutExpired as error:
        pip_freeze = None
        pip_freeze_error = f"pip freeze timed out after {error.timeout} seconds"
    solver_commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    solver_status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "ngsolve": ngsolve.__version__,
        "netgen": getattr(netgen, "__version__", "NR"),
        "pip_freeze": pip_freeze,
        "pip_freeze_error": pip_freeze_error,
        "root_git": "not_version_controlled" if not (root / ".git").exists() else "present",
        "fem_commit": solver_commit.stdout.strip() or None,
        "fem_dirty": bool(solver_status.stdout.strip()),
        "random_seed": 0,
        "dataset": "not_applicable",
        "data_split": "not_applicable",
        "compute_job_id": "local_process",
    }
