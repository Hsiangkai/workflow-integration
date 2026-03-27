"""Tests for mlrun.workspace.workspace.Workspace."""
import json
from pathlib import Path

import pytest

from mlrun.workspace.workspace import Workspace


class TestCreateRun:
    def test_creates_run_directory(self, tmp_workspace: Workspace) -> None:
        path = tmp_workspace.create_run("model", "default", "matmul")
        assert path.is_dir()

    def test_creates_logs_subdir(self, tmp_workspace: Workspace) -> None:
        path = tmp_workspace.create_run("model", "default", "matmul")
        assert (path / "logs").is_dir()

    def test_creates_outputs_subdir(self, tmp_workspace: Workspace) -> None:
        path = tmp_workspace.create_run("model", "default", "matmul")
        assert (path / "outputs").is_dir()

    def test_correct_path_structure(self, tmp_workspace: Workspace) -> None:
        path = tmp_workspace.create_run("pixel18", "matmul-linalg", "matmul-128x128")
        expected = tmp_workspace.base_dir / "pixel18" / "matmul-linalg" / "matmul-128x128"
        assert path == expected

    def test_idempotent(self, tmp_workspace: Workspace) -> None:
        path1 = tmp_workspace.create_run("model", "default", "tc")
        path2 = tmp_workspace.create_run("model", "default", "tc")
        assert path1 == path2
        assert path1.is_dir()


class TestSaveLoadMetadata:
    def test_roundtrip(self, tmp_workspace: Workspace) -> None:
        meta = {"timestamp": "2026-01-01T00:00:00+00:00", "exit_code": 0}
        tmp_workspace.save_metadata("model", "default", "matmul", meta)
        loaded = tmp_workspace.load_metadata("model", "default", "matmul")
        assert loaded == meta

    def test_load_missing_returns_empty(self, tmp_workspace: Workspace) -> None:
        result = tmp_workspace.load_metadata("model", "default", "nonexistent")
        assert result == {}

    def test_creates_parent_dirs(self, tmp_workspace: Workspace) -> None:
        meta = {"x": 1}
        tmp_workspace.save_metadata("fpga", "conv2d-affine", "conv2d-3x3", meta)
        meta_path = tmp_workspace.run_dir("fpga", "conv2d-affine", "conv2d-3x3") / "run_meta.json"
        assert meta_path.exists()

    def test_metadata_is_valid_json(self, tmp_workspace: Workspace) -> None:
        meta = {"key": "value", "count": 42}
        tmp_workspace.save_metadata("model", "rc", "tc", meta)
        raw = (tmp_workspace.run_dir("model", "rc", "tc") / "run_meta.json").read_text()
        parsed = json.loads(raw)
        assert parsed == meta


class TestListRuns:
    def _make_run(
        self,
        ws: Workspace,
        target: str,
        rc: str,
        tc: str,
        extra: dict | None = None,
    ) -> None:
        ws.create_run(target, rc, tc)
        meta: dict = {"target": target, "run_config": rc, "test_case": tc}
        if extra:
            meta.update(extra)
        ws.save_metadata(target, rc, tc, meta)

    def test_finds_all_runs(self, tmp_workspace: Workspace) -> None:
        self._make_run(tmp_workspace, "model", "default", "matmul")
        self._make_run(tmp_workspace, "model", "default", "conv2d")
        self._make_run(tmp_workspace, "fpga", "matmul-linalg", "matmul-128x128")
        runs = tmp_workspace.list_runs()
        assert len(runs) == 3

    def test_list_runs_empty_workspace(self, tmp_workspace: Workspace) -> None:
        assert tmp_workspace.list_runs() == []

    def test_filter_by_target(self, tmp_workspace: Workspace) -> None:
        self._make_run(tmp_workspace, "model", "default", "matmul")
        self._make_run(tmp_workspace, "fpga", "default", "matmul")
        runs = tmp_workspace.list_runs(target="model")
        assert all(r["_target"] == "model" for r in runs)
        assert len(runs) == 1

    def test_filter_by_target_and_run_config(self, tmp_workspace: Workspace) -> None:
        self._make_run(tmp_workspace, "model", "default", "matmul")
        self._make_run(tmp_workspace, "model", "matmul-linalg", "matmul-128x128")
        self._make_run(tmp_workspace, "model", "matmul-linalg", "matmul-256x256")
        runs = tmp_workspace.list_runs(target="model", run_config="matmul-linalg")
        assert len(runs) == 2
        assert all(r["_run_config"] == "matmul-linalg" for r in runs)

    def test_run_has_extra_keys(self, tmp_workspace: Workspace) -> None:
        self._make_run(tmp_workspace, "model", "default", "matmul")
        runs = tmp_workspace.list_runs()
        r = runs[0]
        assert r["_target"] == "model"
        assert r["_run_config"] == "default"
        assert r["_test_case"] == "matmul"


class TestCleanRun:
    def test_removes_directory(self, tmp_workspace: Workspace) -> None:
        tmp_workspace.create_run("model", "default", "matmul")
        run_path = tmp_workspace.run_dir("model", "default", "matmul")
        assert run_path.is_dir()
        tmp_workspace.clean_run("model", "default", "matmul")
        assert not run_path.exists()

    def test_clean_nonexistent_is_no_op(self, tmp_workspace: Workspace) -> None:
        # Should not raise
        tmp_workspace.clean_run("model", "default", "nonexistent")


class TestRunDir:
    def test_returns_correct_path(self, tmp_workspace: Workspace) -> None:
        path = tmp_workspace.run_dir("target", "rc", "tc")
        assert path == tmp_workspace.base_dir / "target" / "rc" / "tc"
