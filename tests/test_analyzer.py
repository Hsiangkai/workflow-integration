"""Tests for mlrun.analyze.analyzer.Analyzer."""
from pathlib import Path
from typing import Any

import pytest

from mlrun.analyze.analyzer import Analyzer, AnalyzerError
from mlrun.workspace.workspace import Workspace


MLIR_TIMING_OUTPUT = """\
===-------------------------------------------------------------------------===
                      ... Pass execution timing report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.0035 seconds

   ---Wall Time---  ---Name---
   0.0035 (100%)  mlir-opt
   0.0018 ( 51%)  Pipeline
   0.0017 ( 49%)  (A) ConvertLinalgToLoopsPass
"""

SIMPLE_KV_OUTPUT = """\
Wall Time: 0.0050s
User Time: 0.0030s
"""


def _seed_run(
    ws: Workspace,
    target: str,
    rc: str,
    tc: str,
    stdout: str,
    exit_code: int = 0,
) -> None:
    """Helper to seed workspace with a synthetic run."""
    ws.create_run(target, rc, tc)
    stdout_path = ws.run_dir(target, rc, tc) / "outputs" / "stdout.txt"
    stdout_path.write_text(stdout, encoding="utf-8")
    ws.save_metadata(
        target,
        rc,
        tc,
        {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "run_config": rc,
            "target": target,
            "test_case": tc,
            "exit_code": exit_code,
            "elapsed_seconds": 0.01,
            "passes": [],
            "tool_binary": "mlir-opt",
        },
    )


class TestParseMetrics:
    def setup_method(self) -> None:
        # Analyzer doesn't need a real workspace for _parse_metrics
        from unittest.mock import MagicMock
        self.analyzer = Analyzer(workspace=MagicMock(), verbose=False)

    def test_parses_mlir_timing_table(self) -> None:
        metrics = self.analyzer._parse_metrics(MLIR_TIMING_OUTPUT)
        assert "wall_time" in metrics
        assert abs(metrics["wall_time"] - 0.0035) < 1e-6

    def test_parses_kv_output(self) -> None:
        metrics = self.analyzer._parse_metrics(SIMPLE_KV_OUTPUT)
        assert "wall_time" in metrics
        assert abs(metrics["wall_time"] - 0.0050) < 1e-6
        assert "user_time" in metrics
        assert abs(metrics["user_time"] - 0.0030) < 1e-6

    def test_empty_output_returns_empty_dict(self) -> None:
        assert self.analyzer._parse_metrics("") == {}

    def test_unrecognised_output_returns_empty(self) -> None:
        result = self.analyzer._parse_metrics("no metrics here at all")
        assert result == {}


class TestCompare:
    def test_compare_raises_with_one_config(self, tmp_workspace: Workspace) -> None:
        analyzer = Analyzer(workspace=tmp_workspace)
        with pytest.raises(AnalyzerError, match="at least two"):
            analyzer.compare(run_configs=["only-one"], target="model")

    def test_compare_returns_improvement(self, tmp_workspace: Workspace) -> None:
        _seed_run(tmp_workspace, "model", "rc-a", "matmul", SIMPLE_KV_OUTPUT)
        # rc-b is faster (smaller wall time)
        faster_output = "Wall Time: 0.0025s\nUser Time: 0.0015s\n"
        _seed_run(tmp_workspace, "model", "rc-b", "matmul", faster_output)

        analyzer = Analyzer(workspace=tmp_workspace)
        result = analyzer.compare(run_configs=["rc-a", "rc-b"], target="model")

        assert "matmul" in result
        assert "wall_time" in result["matmul"]
        imp = result["matmul"]["wall_time"].get("improvement_rc-b_vs_rc-a")
        assert imp is not None
        # (0.005 - 0.0025) / 0.005 * 100 = 50%
        assert abs(imp - 50.0) < 0.1

    def test_compare_with_raw_data_includes_values(self, tmp_workspace: Workspace) -> None:
        _seed_run(tmp_workspace, "model", "rc-a", "matmul", SIMPLE_KV_OUTPUT)
        _seed_run(tmp_workspace, "model", "rc-b", "matmul", SIMPLE_KV_OUTPUT)

        analyzer = Analyzer(workspace=tmp_workspace)
        result = analyzer.compare(run_configs=["rc-a", "rc-b"], target="model", raw_data=True)

        assert "rc-a" in result["matmul"]["wall_time"]
        assert "rc-b" in result["matmul"]["wall_time"]


class TestFormatReport:
    def setup_method(self) -> None:
        from unittest.mock import MagicMock
        self.analyzer = Analyzer(workspace=MagicMock(), verbose=False)

    def test_markdown_contains_header(self, sample_report_config: dict[str, Any]) -> None:
        data = {
            "matmul": {
                "wall_time": {"improvement_rc-b_vs_rc-a": 25.0},
            }
        }
        text = self.analyzer._format_report(
            data=data,
            run_configs=["rc-a", "rc-b"],
            report_config=sample_report_config,
            raw_data=False,
            digits_sep=",",
            fmt="markdown",
        )
        assert "# Performance Report" in text
        assert "matmul" in text
        assert "+25.00%" in text

    def test_markdown_table_structure(self, sample_report_config: dict[str, Any]) -> None:
        data = {
            "tc": {
                "wall_time": {"improvement_b_vs_a": 10.5},
            }
        }
        text = self.analyzer._format_report(
            data=data,
            run_configs=["a", "b"],
            report_config=sample_report_config,
            raw_data=False,
            digits_sep=",",
            fmt="markdown",
        )
        # Markdown table must have pipe separators
        lines = [l for l in text.splitlines() if "|" in l]
        assert len(lines) >= 3  # header + separator + at least one row

    def test_csv_output(self, sample_report_config: dict[str, Any]) -> None:
        data = {
            "matmul": {
                "wall_time": {"improvement_rc-b_vs_rc-a": 30.0},
            }
        }
        text = self.analyzer._format_report(
            data=data,
            run_configs=["rc-a", "rc-b"],
            report_config=sample_report_config,
            raw_data=False,
            digits_sep=",",
            fmt="csv",
        )
        lines = text.strip().splitlines()
        assert lines[0].startswith("test_case,metric")
        assert "matmul" in lines[1]
        assert "30.00" in lines[1]

    def test_empty_data_markdown(self, sample_report_config: dict[str, Any]) -> None:
        text = self.analyzer._format_report(
            data={},
            run_configs=["a", "b"],
            report_config=sample_report_config,
            raw_data=False,
            digits_sep=",",
            fmt="markdown",
        )
        assert "No data available" in text


class TestDigitsSeparator:
    def setup_method(self) -> None:
        from unittest.mock import MagicMock
        self.analyzer = Analyzer(workspace=MagicMock(), verbose=False)

    def test_comma_separator(self) -> None:
        result = Analyzer._fmt_number(1234567.89, ",")
        assert "," in result

    def test_underscore_separator(self) -> None:
        result = Analyzer._fmt_number(1234567.89, "_")
        assert "_" in result
        assert "," not in result

    def test_space_separator(self) -> None:
        result = Analyzer._fmt_number(1234567.89, " ")
        assert " " in result

    def test_none_returns_na(self) -> None:
        assert Analyzer._fmt_number(None, ",") == "N/A"


class TestReportToFile:
    def test_creates_markdown_file(
        self, tmp_workspace: Workspace, tmp_path: Path, sample_report_config: dict[str, Any]
    ) -> None:
        _seed_run(tmp_workspace, "model", "rc-a", "matmul", SIMPLE_KV_OUTPUT)
        _seed_run(tmp_workspace, "model", "rc-b", "matmul", SIMPLE_KV_OUTPUT)

        out_file = tmp_path / "report.md"
        analyzer = Analyzer(workspace=tmp_workspace)
        analyzer.report(
            run_configs=["rc-a", "rc-b"],
            report_config=sample_report_config,
            target="model",
            out_file=out_file,
        )

        assert out_file.exists()
        content = out_file.read_text()
        assert "Performance Report" in content

    def test_creates_csv_file(
        self, tmp_workspace: Workspace, tmp_path: Path, sample_report_config: dict[str, Any]
    ) -> None:
        _seed_run(tmp_workspace, "model", "rc-a", "matmul", SIMPLE_KV_OUTPUT)
        _seed_run(tmp_workspace, "model", "rc-b", "matmul", SIMPLE_KV_OUTPUT)

        out_file = tmp_path / "report.csv"
        analyzer = Analyzer(workspace=tmp_workspace)
        analyzer.report(
            run_configs=["rc-a", "rc-b"],
            report_config=sample_report_config,
            target="model",
            out_file=out_file,
        )

        assert out_file.exists()
        content = out_file.read_text()
        assert "test_case" in content
