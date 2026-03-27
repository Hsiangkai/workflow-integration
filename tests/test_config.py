"""Tests for mlrun.config.loader and mlrun.utils.shell.parse_env_string."""
import pytest
from pathlib import Path

from mlrun.config.loader import list_configs, load_config, load_config_file
from mlrun.utils.shell import parse_env_string


class TestListConfigs:
    def test_build_returns_sorted_list(self) -> None:
        configs = list_configs("build")
        assert isinstance(configs, list)
        assert configs == sorted(configs)

    def test_build_contains_expected(self) -> None:
        configs = list_configs("build")
        assert "iree-cpu" in configs
        assert "iree-gpu-vulkan" in configs
        assert "iree-prebuilt" in configs

    def test_run_contains_expected(self) -> None:
        configs = list_configs("run")
        assert "default" in configs
        assert "matmul-llvmcpu" in configs
        assert "conv2d-llvmcpu" in configs

    def test_report_contains_expected(self) -> None:
        configs = list_configs("report")
        assert "default" in configs
        assert "performance" in configs

    def test_invalid_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown config kind"):
            list_configs("invalid")

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path, monkeypatch) -> None:
        # Monkeypatch _CONFIG_ROOT to a directory that has no 'build' subdir
        import mlrun.config.loader as loader_mod
        monkeypatch.setattr(loader_mod, "_CONFIG_ROOT", tmp_path)
        result = list_configs("build")
        assert result == []


class TestLoadConfig:
    def test_load_default_build(self) -> None:
        config = load_config("build", "iree-cpu")
        assert config["name"] == "iree-cpu"
        assert "steps" in config

    def test_load_default_run(self) -> None:
        config = load_config("run", "default")
        assert config["name"] == "default"
        assert "test_cases" in config

    def test_load_default_report(self) -> None:
        config = load_config("report", "default")
        assert config["name"] == "default"
        assert "metrics" in config

    def test_missing_config_raises_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("build", "nonexistent-config-xyz")

    def test_invalid_kind_raises(self) -> None:
        with pytest.raises(ValueError):
            load_config("bogus", "default")


class TestLoadConfigFile:
    def test_load_explicit_path(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text("name: explicit\nvalue: 42\n", encoding="utf-8")
        result = load_config_file(cfg_file)
        assert result["name"] == "explicit"
        assert result["value"] == 42

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config_file(tmp_path / "does_not_exist.yaml")

    def test_empty_yaml_returns_empty_dict(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "empty.yaml"
        cfg_file.write_text("", encoding="utf-8")
        result = load_config_file(cfg_file)
        assert result == {}

    def test_non_mapping_raises(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "list.yaml"
        cfg_file.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected a YAML mapping"):
            load_config_file(cfg_file)


class TestParseEnvString:
    def test_basic_key_value(self) -> None:
        result = parse_env_string("CC=gcc CXX=g++")
        assert result == {"CC": "gcc", "CXX": "g++"}

    def test_empty_string(self) -> None:
        assert parse_env_string("") == {}

    def test_whitespace_only(self) -> None:
        assert parse_env_string("   ") == {}

    def test_single_pair(self) -> None:
        assert parse_env_string("FOO=bar") == {"FOO": "bar"}

    def test_value_with_equals(self) -> None:
        result = parse_env_string("KEY=a=b")
        assert result["KEY"] == "a=b"

    def test_malformed_token_ignored(self, caplog) -> None:
        import logging
        with caplog.at_level(logging.WARNING):
            result = parse_env_string("NOEQUALS")
        assert "NOEQUALS" not in result
