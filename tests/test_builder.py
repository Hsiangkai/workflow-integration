"""Tests for mlrun.build.builder.Builder."""
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from mlrun.build.builder import Builder, BuildError
from mlrun.utils.shell import ShellError


def _make_builder(
    config: dict[str, Any],
    tmp_path: Path,
    verbose: bool = False,
) -> Builder:
    return Builder(config=config, workspace_dir=tmp_path, verbose=verbose)


class TestCmakeStep:
    def test_cmake_configure_command(
        self, sample_build_config: dict[str, Any], tmp_path: Path
    ) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "configure",
                    "type": "cmake",
                    "src_dir": "src/repo",
                    "build_dir": "build/test",
                    "build_type": "Release",
                    "generator": "Ninja",
                    "cmake_flags": ["-DFOO=ON"],
                    "environment": {"CC": "clang"},
                    "targets": {},
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build()

        # First call is configure
        first_call_args = mock_run.call_args_list[0]
        cmd = first_call_args[0][0]
        assert cmd[0] == "cmake"
        assert str(tmp_path / "src/repo") in cmd
        assert "-DCMAKE_BUILD_TYPE=Release" in cmd
        assert "-GNinja" in cmd
        assert "-DFOO=ON" in cmd

    def test_cmake_build_command(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "build",
                    "type": "cmake",
                    "src_dir": "src/repo",
                    "build_dir": "build/test",
                    "build_type": "Debug",
                    "generator": "Ninja",
                    "cmake_flags": [],
                    "targets": {
                        "mybin": {"build_targets": ["mybin"]},
                    },
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(targets=["mybin"])

        # Second call is cmake --build
        second_call_args = mock_run.call_args_list[1]
        cmd = second_call_args[0][0]
        assert cmd[0] == "cmake"
        assert "--build" in cmd
        assert "--target" in cmd
        assert "mybin" in cmd

    def test_cmake_parallel_jobs(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "build",
                    "type": "cmake",
                    "src_dir": "src",
                    "build_dir": "build/x",
                    "build_type": "Release",
                    "generator": "Ninja",
                    "cmake_flags": [],
                    "targets": {},
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(jobs=8)

        build_call = mock_run.call_args_list[1]
        cmd = build_call[0][0]
        assert "--parallel" in cmd
        idx = cmd.index("--parallel")
        assert cmd[idx + 1] == "8"

    def test_cmake_environment_passed(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "configure",
                    "type": "cmake",
                    "src_dir": "src",
                    "build_dir": "build/x",
                    "build_type": "Release",
                    "generator": "Ninja",
                    "cmake_flags": [],
                    "environment": {"CC": "clang", "CXX": "clang++"},
                    "targets": {},
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build()

        configure_call = mock_run.call_args_list[0]
        env_arg = configure_call[1].get("env") or configure_call[0][2] if len(configure_call[0]) > 2 else None
        # env is passed as keyword argument
        kwargs = configure_call[1]
        env = kwargs.get("env")
        assert env is not None
        assert env.get("CC") == "clang"
        assert env.get("CXX") == "clang++"


class TestGitCloneStep:
    def test_git_clone_command(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "clone",
                    "type": "git_clone",
                    "url": "https://github.com/example/repo.git",
                    "branch": "main",
                    "dest": "src/repo",
                    "recurse_submodules": False,
                    "skip_if_exists": False,
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build()

        cmd = mock_run.call_args_list[0][0][0]
        assert cmd[0] == "git"
        assert cmd[1] == "clone"
        assert "https://github.com/example/repo.git" in cmd
        assert "--branch" in cmd
        assert "main" in cmd

    def test_git_clone_recurse_submodules(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "clone",
                    "type": "git_clone",
                    "url": "https://github.com/example/repo.git",
                    "dest": "src/repo",
                    "recurse_submodules": True,
                    "skip_if_exists": False,
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build()

        cmd = mock_run.call_args_list[0][0][0]
        assert "--recurse-submodules" in cmd

    def test_git_clone_skips_if_exists(self, tmp_path: Path) -> None:
        dest = tmp_path / "src" / "repo"
        dest.mkdir(parents=True)

        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "clone",
                    "type": "git_clone",
                    "url": "https://github.com/example/repo.git",
                    "dest": "src/repo",
                    "recurse_submodules": False,
                    "skip_if_exists": True,
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            _make_builder(cfg, tmp_path).build()

        mock_run.assert_not_called()


class TestCleanBuild:
    def test_clean_removes_build_dir(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build"
        build_dir.mkdir()
        sentinel = build_dir / "sentinel.txt"
        sentinel.write_text("test")

        cfg = {"name": "test", "build_dir": "build", "steps": []}
        _make_builder(cfg, tmp_path).build(clean=True)

        assert not sentinel.exists()

    def test_clean_false_preserves_build_dir(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build"
        build_dir.mkdir()
        sentinel = build_dir / "sentinel.txt"
        sentinel.write_text("test")

        cfg = {"name": "test", "build_dir": "build", "steps": []}
        _make_builder(cfg, tmp_path).build(clean=False)

        assert sentinel.exists()


class TestBuildError:
    def test_unknown_step_type_raises(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [{"name": "bad", "type": "unknown_type"}],
        }
        with pytest.raises(BuildError, match="Unknown build step type"):
            _make_builder(cfg, tmp_path).build()

    def test_shell_error_raises_build_error(self, tmp_path: Path) -> None:
        cfg = {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "clone",
                    "type": "git_clone",
                    "url": "https://github.com/example/repo.git",
                    "dest": "src/repo",
                    "recurse_submodules": False,
                    "skip_if_exists": False,
                }
            ],
        }
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.side_effect = ShellError("fail", returncode=1)
            with pytest.raises(BuildError):
                _make_builder(cfg, tmp_path).build()


class TestGitOverrides:
    def _clone_cfg(self, tmp_path) -> dict:
        return {
            "name": "test",
            "build_dir": "build",
            "steps": [
                {
                    "name": "clone",
                    "type": "git_clone",
                    "url": "https://github.com/iree-org/iree.git",
                    "branch": "main",
                    "dest": "src/iree",
                    "recurse_submodules": False,
                    "skip_if_exists": False,
                }
            ],
        }

    def test_git_url_override(self, tmp_path) -> None:
        cfg = self._clone_cfg(tmp_path)
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(
                git_overrides={"url": "https://github.com/myfork/iree.git"}
            )
        cmd = mock_run.call_args_list[0][0][0]
        assert "https://github.com/myfork/iree.git" in cmd

    def test_git_branch_override(self, tmp_path) -> None:
        cfg = self._clone_cfg(tmp_path)
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(
                git_overrides={"branch": "my-feature-branch"}
            )
        cmd = mock_run.call_args_list[0][0][0]
        assert "--branch" in cmd
        idx = cmd.index("--branch")
        assert cmd[idx + 1] == "my-feature-branch"

    def test_git_commit_pin_calls_checkout(self, tmp_path) -> None:
        cfg = self._clone_cfg(tmp_path)
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(
                git_overrides={"commit": "abc123def456"}
            )
        # Second call should be git checkout abc123...
        checkout_cmd = mock_run.call_args_list[1][0][0]
        assert checkout_cmd == ["git", "checkout", "abc123def456"]

    def test_no_clone_skips_git_step(self, tmp_path) -> None:
        cfg = self._clone_cfg(tmp_path)
        with patch("mlrun.build.builder.run_command") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _make_builder(cfg, tmp_path).build(git_overrides={"skip": True})
        mock_run.assert_not_called()
