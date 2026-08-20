from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("tnved-ranker")


def require_neural_dependencies() -> None:
    try:
        importlib.import_module("sentence_transformers")
        importlib.import_module("huggingface_hub")
        return
    except ImportError as exc:
        raise RuntimeError("Neural dependencies are unavailable in the active Python") from exc


def bootstrap_neural_venv(
    requirements_path: Path,
    venv_dir: Path,
    auto_install: bool,
    script_path: Path,
    argv: list[str],
) -> None:
    """Create a project venv if needed and re-exec the command inside it."""
    if Path(sys.prefix).resolve() == venv_dir.resolve():
        require_neural_dependencies()
        return

    if not auto_install:
        raise RuntimeError(
            "Full mode requires neural dependencies. Create .venv and install "
            f"them with: .venv/bin/python -m pip install -r {requirements_path}"
        )

    venv_python = venv_dir / "bin" / "python"
    if not venv_python.is_file():
        LOGGER.info("Creating virtual environment at %s", venv_dir)
        venv.EnvBuilder(with_pip=True).create(venv_dir)

    dependency_check = subprocess.run(
        [
            str(venv_python),
            "-c",
            "import sentence_transformers, huggingface_hub",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if dependency_check.returncode != 0:
        LOGGER.info("Installing neural dependencies into %s", venv_dir)
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "-r",
                str(requirements_path),
            ],
            check=True,
        )

    LOGGER.info("Restarting the command with %s", venv_python)
    os.execv(
        str(venv_python),
        [str(venv_python), str(script_path), *argv],
    )


def ensure_model(model: dict[str, Any], project_root: Path) -> Path:
    local_dir = (project_root / str(model["local_dir"])).resolve()
    required_files = [local_dir / name for name in model.get("required_files", ["config.json"])]
    if all(path.is_file() for path in required_files):
        LOGGER.info("Using cached model %s at %s", model["repo_id"], local_dir)
        return local_dir

    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "Downloading %s at revision %s to %s",
        model["repo_id"],
        model["revision"],
        local_dir,
    )
    snapshot_download(
        repo_id=str(model["repo_id"]),
        revision=str(model["revision"]),
        local_dir=str(local_dir),
        allow_patterns=list(model["allow_patterns"]),
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise RuntimeError(f"Downloaded model is incomplete; missing: {missing}")
    return local_dir
