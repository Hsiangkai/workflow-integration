"""Tests for mlrun.config.project (mlrun.yaml loader)."""
from pathlib import Path

import pytest

from mlrun.config.project import (
    apply_project_defaults,
    find_project_config,
    load_project_config,
    resolve_source,
)

SAMPLE_YAML = """\
version: 1
sources:
  iree:
    url: https://github.com/iree-org/iree.git
    branch: main
    recurse_submodules: true
  iree-fork:
    url: https://github.com/myorg/iree.git
    branch: dev
workspace: ./workspace
build:
  config: iree-cpu
  jobs: 16
run:
  config: default
  target: local-task
tools:
  compile: build/iree-cpu/tools/iree-compile
"""


class TestFindProjectConfig:
    def test_finds_config_in_same_dir(self, tmp_path: Path) -> None:
        cfg = tmp_path / "mlrun.yaml"
        cfg.write_text("version: 1\n")
        assert find_project_config(tmp_path) == cfg

    def test_finds_config_in_parent(self, tmp_path: Path) -> None:
        cfg = tmp_path / "mlrun.yaml"
        cfg.write_text("version: 1\n")
        subdir = tmp_path / "sub" / "deep"
        subdir.mkdir(parents=True)
        assert find_project_config(subdir) == cfg

    def test_returns_none_when_not_found(self, tmp_path: Path) -> None:
        assert find_project_config(tmp_path) is None


class TestLoadProjectConfig:
    def test_loads_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "mlrun.yaml"
        cfg_file.write_text(SAMPLE_YAML)
        cfg = load_project_config(cfg_file)
        assert cfg["version"] == 1
        assert "sources" in cfg
        assert cfg["build"]["jobs"] == 16

    def test_returns_empty_when_no_file(self, tmp_path: Path) -> None:
        cfg = load_project_config(tmp_path / "nonexistent.yaml")
        assert cfg == {}

    def test_auto_discovers_from_cwd(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        cfg_file = tmp_path / "mlrun.yaml"
        cfg_file.write_text("version: 1\nworkspace: ./ws\n")
        cfg = load_project_config()
        assert cfg["workspace"] == "./ws"


class TestResolveSource:
    def setup_method(self) -> None:
        import yaml
        self.cfg = yaml.safe_load(SAMPLE_YAML)

    def test_resolves_existing_source(self) -> None:
        src = resolve_source(self.cfg, "iree")
        assert src["url"] == "https://github.com/iree-org/iree.git"
        assert src["branch"] == "main"
        assert src["recurse_submodules"] is True

    def test_resolves_fork(self) -> None:
        src = resolve_source(self.cfg, "iree-fork")
        assert "myorg" in src["url"]
        assert src["branch"] == "dev"

    def test_returns_empty_for_unknown_source(self) -> None:
        src = resolve_source(self.cfg, "does-not-exist")
        assert src == {}

    def test_returns_empty_when_no_sources_key(self) -> None:
        src = resolve_source({}, "iree")
        assert src == {}


class TestApplyProjectDefaults:
    def test_fills_none_values(self) -> None:
        cfg = {"build": {"config": "iree-cpu", "jobs": 16}}
        args = {"build_config": None, "jobs": None}
        result = apply_project_defaults(cfg, args, "build")
        assert result["config"] == "iree-cpu"
        assert result["jobs"] == 16

    def test_cli_values_take_priority(self) -> None:
        cfg = {"build": {"config": "iree-cpu", "jobs": 16}}
        args = {"build_config": "iree-gpu-vulkan", "jobs": 4}
        result = apply_project_defaults(cfg, args, "build")
        # CLI values are not None, so they should NOT be overwritten
        assert result["build_config"] == "iree-gpu-vulkan"
        assert result["jobs"] == 4

    def test_missing_section_is_noop(self) -> None:
        cfg = {}
        args = {"build_config": None}
        result = apply_project_defaults(cfg, args, "build")
        assert result["build_config"] is None
