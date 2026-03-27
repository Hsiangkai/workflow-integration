"""Tests for mlrun.run.runner.Runner."""
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from mlrun.run.runner import Runner, RunError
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
            runner.run(source="path/mymodel.mlir", target_device="model")

        run_path = tmp_workspace.run_dir("model", "test-run", "mymodel")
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
            runner.run(source="path/mymodel.mlir", target_device="model")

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
            runner.run(source="path/mymodel.mlir", target_device="model")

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
            runner.run(source="path/mymodel.mlir", target_device="model")

        meta = tmp_workspace.load_metadata("model", "test-run", "mymodel")
        assert meta["run_config"] == "test-run"
        assert meta["target"] == "model"
        assert meta["test_case"] == "mymodel"
        assert "exit_code" in meta
        assert "elapsed_seconds" in meta
        assert "stages" in meta
        assert "timestamp" in meta

    def test_runner_requires_source(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        runner = _make_runner(sample_run_config, tmp_workspace)
        with pytest.raises(RunError):
            runner.run(target_device="model")

    def test_runner_tc_name_is_source_stem(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(source="some/path/matmul_512.mlir", target_device="model")

        run_path = tmp_workspace.run_dir("model", "test-run", "matmul_512")
        assert run_path.is_dir()


class TestRunnerPipeline:
    """Tests for IREE-style multi-stage pipeline mode."""

    def test_pipeline_creates_workspace(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="local-task")

        run_path = tmp_workspace.run_dir("local-task", "test-iree", "matmul")
        assert run_path.is_dir()
        assert (run_path / "logs").is_dir()
        assert (run_path / "outputs").is_dir()

    def test_pipeline_runs_both_stages(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="local-task")

        # Two stages → two run_command calls
        assert mock_run.call_count == 2

    def test_pipeline_resolves_template_variables(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(
                source="examples/iree/matmul.mlir",
                function="matmul_128",
                target_device="local-task",
            )

        # First call should be iree-compile with resolved paths
        compile_cmd = mock_run.call_args_list[0][0][0]
        assert compile_cmd[0] == "/fake/iree-compile"
        assert "--iree-hal-target-backends=llvm-cpu" in compile_cmd

        # Second call should be iree-benchmark-module
        bench_cmd = mock_run.call_args_list[1][0][0]
        assert bench_cmd[0] == "/fake/iree-benchmark-module"
        assert "--function=matmul_128" in bench_cmd

    def test_pipeline_saves_benchmark_json(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        benchmark_output = '{"benchmarks": []}'
        with patch("mlrun.run.runner.run_command") as mock_run:
            # compile stage returns empty, benchmark stage returns JSON
            mock_run.side_effect = [
                _mock_result(stdout=""),
                _mock_result(stdout=benchmark_output),
            ]
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="local-task")

        out_dir = tmp_workspace.run_dir("local-task", "test-iree", "matmul") / "outputs"
        json_file = out_dir / "benchmark.json"
        assert json_file.exists()
        assert json_file.read_text() == benchmark_output

    def test_pipeline_saves_metadata_with_stages(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="local-task")

        meta = tmp_workspace.load_metadata("local-task", "test-iree", "matmul")
        assert meta["run_config"] == "test-iree"
        assert meta["target"] == "local-task"
        assert "stages" in meta
        assert len(meta["stages"]) == 2
        assert meta["stages"][0]["stage"] == "compile"
        assert meta["stages"][1]["stage"] == "benchmark"

    def test_pipeline_device_from_cli_overrides_config(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="vulkan")

        run_path = tmp_workspace.run_dir("vulkan", "test-iree", "matmul")
        assert run_path.is_dir()

    def test_pipeline_tc_name_is_source_stem(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="path/to/matmul_128.mlir", target_device="local-task")

        run_path = tmp_workspace.run_dir("local-task", "test-iree", "matmul_128")
        assert run_path.is_dir()

    def test_pipeline_function_empty_when_not_provided(
        self,
        sample_iree_run_config: dict,
        tmp_workspace: Workspace,
    ) -> None:
        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_iree_run_config, tmp_workspace)
            runner.run(source="examples/iree/matmul.mlir", target_device="local-task")

        bench_cmd = mock_run.call_args_list[1][0][0]
        assert "--function=" in bench_cmd


class TestRunnerClean:
    def test_clean_removes_run_directory(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        tmp_workspace.create_run("model", "test-run", "mymodel")
        sentinel = tmp_workspace.run_dir("model", "test-run", "mymodel") / "sentinel.txt"
        sentinel.write_text("test")

        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(source="path/mymodel.mlir", target_device="model", clean=True)

        assert not sentinel.exists()

    def test_clean_data_removes_outputs_only(
        self,
        sample_run_config: dict[str, Any],
        tmp_workspace: Workspace,
    ) -> None:
        tmp_workspace.create_run("model", "test-run", "mymodel")
        outputs_dir = tmp_workspace.run_dir("model", "test-run", "mymodel") / "outputs"
        old_output = outputs_dir / "old_result.txt"
        old_output.write_text("stale")
        logs_dir = tmp_workspace.run_dir("model", "test-run", "mymodel") / "logs"
        old_log = logs_dir / "old.log"
        old_log.write_text("log data")

        with patch("mlrun.run.runner.run_command") as mock_run:
            mock_run.return_value = _mock_result()
            runner = _make_runner(sample_run_config, tmp_workspace)
            runner.run(source="path/mymodel.mlir", target_device="model", clean_data=True)

        assert not old_output.exists()
        assert old_log.exists()
