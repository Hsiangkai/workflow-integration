"""Shared pytest fixtures for mlrun tests."""
from pathlib import Path
from typing import Any

import pytest

from mlrun.workspace.workspace import Workspace


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


@pytest.fixture
def sample_build_config() -> dict[str, Any]:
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
    return {
        "name": "test-run",
        "description": "Test run config",
        "device": "model",
        "backend": "llvm-cpu",
        "tools": {
            "compile": "/fake/mlir-opt",
            "benchmark": "/fake/mlir-benchmark",
        },
        "pipeline": [
            {
                "stage": "compile",
                "tool": "{compile}",
                "args": [
                    "{source}",
                    "--convert-linalg-to-loops",
                    "--lower-affine",
                    "--mlir-timing",
                ],
            },
        ],
    }


@pytest.fixture
def sample_iree_run_config() -> dict[str, Any]:
    return {
        "name": "test-iree",
        "description": "Test IREE pipeline run config",
        "device": "local-task",
        "backend": "llvm-cpu",
        "tools": {
            "compile": "/fake/iree-compile",
            "benchmark": "/fake/iree-benchmark-module",
        },
        "pipeline": [
            {
                "stage": "compile",
                "tool": "{compile}",
                "args": [
                    "{source}",
                    "--iree-hal-target-backends={backend}",
                    "-o {outputs_dir}/{name}.vmfb",
                ],
            },
            {
                "stage": "benchmark",
                "tool": "{benchmark}",
                "args": [
                    "--module={outputs_dir}/{name}.vmfb",
                    "--function={function}",
                    "--device={device}",
                    "--benchmark_format=json",
                ],
                "capture_output": True,
                "output_file": "benchmark.json",
            },
        ],
    }


IREE_BENCHMARK_JSON: str = """\
{
  "context": {
    "executable": "iree-benchmark-module",
    "num_cpus": 8,
    "mhz_per_cpu": 3200,
    "cpu_scaling_enabled": false,
    "library_build_type": "release"
  },
  "benchmarks": [
    {
      "name": "BM_main",
      "run_name": "BM_main",
      "run_type": "iteration",
      "repetitions": 1,
      "repetition_index": 0,
      "threads": 1,
      "iterations": 10,
      "real_time": 1234567.0,
      "cpu_time": 1200000.0,
      "time_unit": "ns"
    },
    {
      "name": "BM_main_mean",
      "run_name": "BM_main",
      "run_type": "aggregate",
      "aggregate_name": "mean",
      "iterations": 10,
      "real_time": 1234567.0,
      "cpu_time": 1200000.0,
      "time_unit": "ns"
    },
    {
      "name": "BM_main_median",
      "run_name": "BM_main",
      "run_type": "aggregate",
      "aggregate_name": "median",
      "iterations": 10,
      "real_time": 1230000.0,
      "cpu_time": 1195000.0,
      "time_unit": "ns"
    },
    {
      "name": "BM_main_stddev",
      "run_name": "BM_main",
      "run_type": "aggregate",
      "aggregate_name": "stddev",
      "iterations": 10,
      "real_time": 12000.0,
      "cpu_time": 10000.0,
      "time_unit": "ns"
    }
  ]
}
"""


@pytest.fixture
def sample_report_config() -> dict[str, Any]:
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
