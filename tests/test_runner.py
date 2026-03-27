"""Tests for mlrun.run.runner.Runner."""
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from mlrun.run.runner import Runner
from mlrun.workspace.workspace import Workspace


def _make_runner(
    config: dict[str, Any],
    workspace: Workspace,
    verbose: bool = False,
) -> Runner:
    return Runner(config=config, workspace=workspace, verbose=verbose)


def _mock_result(stdout: str = "", returncode: int = 0) -> MagicMock:
    result = MagicMock()
    result.returncode = returncode
    result.stdout = stdout
    result.stderr = ""
    return result


class TestRunnerCreatesWorkspace:
    def test_creates_run_directory(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model")

        run_path = tmp_workspace.run_dir("model", "test-run", "matmul")
        assert run_path.is_dir()
        assert (run_path / "logs").is_dir()
        assert (run_path / "outputs").is_dir()

    def test_runner_runs_with_correct_passes(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model")

        cmd = mock_run.call_args_list[0][0][0]
        assert "--convert-linalg-to-loops" in cmd
        assert "--lower-affine" in cmd

    def test_runner_includes_timing_flag(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model")

        cmd = mock_run.call_args_list[0][0][0]
        assert "--mlir-timing" in cmd

    def test_runner_saves_metadata(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model")

        meta = tmp_workspace.load_metadata("model", "test-run", "matmul")
        assert meta["run_config"] == "test-run"
        assert meta["target"] == "model"
        assert meta["test_case"] == "matmul"
        assert "exit_code" in meta
        assert "elapsed_seconds" in meta
        assert "passes" in meta
        assert "tool_binary" in meta
        assert "timestamp" in meta

    def test_runner_captures_stdout(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result(stdout="tool output here")
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model")

        stdout_file = (
            tmp_workspace.run_dir("model", "test-run", "matmul") / "outputs" / "stdout.txt"
        )
        assert stdout_file.exists()
        assert stdout_file.read_text() == "tool output here"

    def test_runner_runs_all_test_cases_when_no_filter(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(target_device="model")

        # Two test cases: matmul and conv2d
        assert mock_run.call_count == 2


class TestRunnerClean:
    def test_clean_removes_run_directory(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        # Create a run directory first
        tmp_workspace.create_run("model", "test-run", "matmul")
        sentinel = tmp_workspace.run_dir("model", "test-run", "matmul") / "sentinel.txt"
        sentinel.write_text("test")

        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model", clean=True)

        # The sentinel should be gone (dir was cleaned and recreated)
        assert not sentinel.exists()

    def test_clean_data_removes_outputs_only(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        # Pre-create run with an output file
        tmp_workspace.create_run("model", "test-run", "matmul")
        outputs_dir = tmp_workspace.run_dir("model", "test-run", "matmul") / "outputs"
        old_output = outputs_dir / "old_result.txt"
        old_output.write_text("stale")
        # Also write a log file that should be preserved
        logs_dir = tmp_workspace.run_dir("model", "test-run", "matmul") / "logs"
        old_log = logs_dir / "old.log"
        old_log.write_text("log data")

        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(targets=["matmul"], target_device="model", clean_data=True)

        # Old output is gone, log is preserved
        assert not old_output.exists()
        assert old_log.exists()
