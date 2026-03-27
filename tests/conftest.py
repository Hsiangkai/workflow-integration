"""Shared pytest fixtures for mlrun tests."""
from pathlib import Path
from typing import Any

import pytest

from mlrun.workspace.workspace import Workspace


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Workspace:
    """Return a Workspace rooted in a temporary directory.

    Args:
        tmp_path: pytest-provided temporary directory.

    Returns:
        Workspace instance.
    """
    return Workspace(tmp_path)


@pytest.fixture
def sample_build_config() -> dict[str, Any]:
    """Return a minimal build config dict for testing.

    Returns:
        Build config dict.
    """
    return {
        "name": "test-build",
        "description": "Test build config",
        "workspace": "workspace",
        "build_dir": "build",
        "steps": [
            {
                "name": "clone-test",
                "type": "git_clone",
                "url": "https://github.com/example/repo.git",
                "branch": "main",
                "dest": "src/repo",
                "recurse_submodules": False,
                "skip_if_exists": True,
            },
            {
                "name": "configure-test",
                "type": "cmake",
                "src_dir": "src/repo",
                "build_dir": "build/test",
                "build_type": "Release",
                "generator": "Ninja",
                "cmake_flags": ["-DFOO=ON"],
                "environment": {"CC": "clang", "CXX": "clang++"},
                "targets": {
                    "mytarget": {"build_targets": ["mytarget"]},
                },
            },
        ],
    }


@pytest.fixture
def sample_run_config() -> dict[str, Any]:
    """Return a minimal run config dict for testing.

    Returns:
        Run config dict.
    """
    return {
        "name": "test-run",
        "description": "Test run config",
        "tool": {
            "binary": "mlir-opt",
            "timing_flag": "--mlir-timing",
        },
        "test_cases": [
            {
                "name": "matmul",
                "source": "examples/mlir/matmul.mlir",
                "passes": ["--convert-linalg-to-loops", "--lower-affine"],
            },
            {
                "name": "conv2d",
                "source": "examples/mlir/conv2d.mlir",
                "passes": ["--convert-linalg-to-loops"],
            },
        ],
        "output": {"format": "mlir", "verify": True},
    }


@pytest.fixture
def sample_report_config() -> dict[str, Any]:
    """Return a minimal report config dict for testing.

    Returns:
        Report config dict.
    """
    return {
        "name": "test-report",
        "description": "Test report config",
        "metrics": [
            {"name": "wall_time", "key": "Wall Time", "unit": "ms"},
            {"name": "user_time", "key": "User Time", "unit": "ms"},
        ],
        "digits_separator": ",",
        "format": "markdown",
    }
