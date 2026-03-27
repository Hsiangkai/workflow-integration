"""Analysis and report generation from workspace run data."""
import csv
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

from mlrun.workspace.workspace import Workspace

logger = logging.getLogger(__name__)


class AnalyzerError(Exception):
    """Raised on analysis failures."""


class Analyzer:
    """Parse, compare, and report on run outputs stored in the workspace.

    Args:
        workspace: Workspace instance to read run data from.
        verbose: Enable verbose logging.
    """

    def __init__(self, workspace: Workspace, verbose: bool = False) -> None:
        self.workspace = workspace
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def dump(self, target: str, run_config: str, test_case: str) -> None:
        """Print output files for a run to stdout.

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.
        """
        run_path = self.workspace.run_dir(target, run_config, test_case)
        if not run_path.exists():
            logger.warning("Run directory not found: %s", run_path)
            return

        outputs_dir = run_path / "outputs"
        for output_file in sorted(outputs_dir.glob("*")):
            print(f"=== {output_file.name} ===")
            print(output_file.read_text(encoding="utf-8"))

    def compare(
        self,
        run_configs: list[str],
        target: str,
        test_cases: list[str] | None = None,
        raw_data: bool = False,
    ) -> dict[str, Any]:
        """Compare metrics across run configurations.

        Args:
            run_configs: List of run config names to compare.
            target: Target device name.
            test_cases: If given, restrict comparison to these test cases.
            raw_data: Include raw metric values in addition to percentages.

        Returns:
            Nested dict: {test_case: {metric: {run_config: value, ..., improvement: pct}}}
        """
        if len(run_configs) < 2:
            raise AnalyzerError("Need at least two run configs to compare.")

        # Gather metrics per run_config per test_case
        metrics_by_rc: dict[str, dict[str, dict[str, float]]] = {}
        for rc in run_configs:
            runs = self.workspace.list_runs(target=target, run_config=rc)
            for run_meta in runs:
                tc_name: str = run_meta.get("_test_case", "")
                if test_cases and tc_name not in test_cases:
                    continue

                metrics = self._load_metrics(target, rc, tc_name)
                if metrics is None:
                    continue
                metrics_by_rc.setdefault(rc, {})[tc_name] = metrics

        # Build comparison structure
        baseline_rc = run_configs[0]
        result: dict[str, Any] = {}

        all_test_cases: set[str] = set()
        for rc_data in metrics_by_rc.values():
            all_test_cases.update(rc_data.keys())

        for tc in sorted(all_test_cases):
            result[tc] = {}
            baseline_metrics = metrics_by_rc.get(baseline_rc, {}).get(tc, {})
            all_metric_keys: set[str] = set(baseline_metrics.keys())
            for rc in run_configs[1:]:
                all_metric_keys.update(metrics_by_rc.get(rc, {}).get(tc, {}).keys())

            for metric in sorted(all_metric_keys):
                entry: dict[str, Any] = {}
                baseline_val = baseline_metrics.get(metric)
                if raw_data and baseline_val is not None:
                    entry[baseline_rc] = baseline_val

                for rc in run_configs[1:]:
                    rc_val = metrics_by_rc.get(rc, {}).get(tc, {}).get(metric)
                    if raw_data and rc_val is not None:
                        entry[rc] = rc_val
                    if baseline_val and rc_val is not None and baseline_val != 0:
                        pct = (baseline_val - rc_val) / baseline_val * 100.0
                        entry[f"improvement_{rc}_vs_{baseline_rc}"] = round(pct, 2)

                result[tc][metric] = entry

        return result

    def report(
        self,
        run_configs: list[str],
        report_config: dict[str, Any],
        target: str,
        source: str | None = None,
        raw_data: bool = False,
        out_file: str | Path | None = None,
        digits_sep: str = ",",
    ) -> str:
        """Generate a comparison report.

        Args:
            run_configs: Run config names to compare.
            report_config: Parsed report configuration dict.
            target: Target device name.
            source: Optional source filter (unused currently, for future use).
            raw_data: Include raw data values in addition to improvement %.
            out_file: If given, write the report to this file (.md or .csv).
            digits_sep: Thousands separator character.

        Returns:
            Formatted report string.
        """
        # Override digits_sep from config if not explicitly passed
        if not digits_sep:
            digits_sep = report_config.get("digits_separator", ",")

        comparison = self.compare(
            run_configs=run_configs,
            target=target,
            raw_data=raw_data,
        )

        if out_file:
            out_path = Path(out_file)
            if out_path.suffix.lower() == ".csv":
                report_format = "csv"
            else:
                report_format = "markdown"
        else:
            report_format = "terminal"

        text = self._format_report(
            data=comparison,
            run_configs=run_configs,
            report_config=report_config,
            raw_data=raw_data,
            digits_sep=digits_sep,
            fmt=report_format,
        )

        if out_file:
            out_path = Path(out_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            logger.info("Report written to: %s", out_path)

        return text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_metrics(self, target: str, rc: str, tc_name: str) -> dict[str, float] | None:
        """Load metrics from the best available output file for a run.

        Priority order:
        1. ``benchmark.json`` — IREE benchmark JSON (most structured)
        2. ``stdout.txt``     — Plain text output (MLIR timing etc.)

        Args:
            target: Target device name.
            rc: Run config name.
            tc_name: Test case name.

        Returns:
            Parsed metrics dict, or None if no output file is found.
        """
        outputs_dir = self.workspace.run_dir(target, rc, tc_name) / "outputs"

        json_path = outputs_dir / "benchmark.json"
        if json_path.exists():
            try:
                return self._parse_iree_benchmark_json(json_path)
            except (json.JSONDecodeError, KeyError) as exc:
                logger.debug("Failed to parse %s: %s", json_path, exc)

        txt_path = outputs_dir / "stdout.txt"
        if txt_path.exists():
            return self._parse_metrics(txt_path.read_text(encoding="utf-8"))

        logger.debug("No output file found for %s/%s/%s", target, rc, tc_name)
        return None

    def _parse_iree_benchmark_json(self, path: Path) -> dict[str, float]:
        """Parse an IREE benchmark JSON file produced by iree-benchmark-module.

        IREE benchmark JSON (Google Benchmark format)::

            {
              "context": { ... },
              "benchmarks": [
                {
                  "name": "BM_main",
                  "run_type": "iteration",
                  "iterations": 10,
                  "real_time": 1234567.0,
                  "cpu_time":  1234000.0,
                  "time_unit": "ns"
                },
                { "name": "BM_main_mean",   "run_type": "aggregate", ... },
                { "name": "BM_main_median", "run_type": "aggregate", ... },
                { "name": "BM_main_stddev", "run_type": "aggregate", ... }
              ]
            }

        Args:
            path: Path to the benchmark.json file.

        Returns:
            Dict with keys: ``real_time_ms``, ``cpu_time_ms``, ``iterations``,
            ``real_time_mean_ms``, ``real_time_median_ms``, ``real_time_stddev_ms``.
        """
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)

        metrics: dict[str, float] = {}
        time_unit: str = "ns"

        for bm in data.get("benchmarks", []):
            name: str = bm.get("name", "")
            run_type: str = bm.get("run_type", "")
            time_unit = bm.get("time_unit", "ns")
            scale = self._ns_scale(time_unit)

            if run_type == "iteration":
                metrics["real_time_ms"] = bm.get("real_time", 0.0) * scale
                metrics["cpu_time_ms"] = bm.get("cpu_time", 0.0) * scale
                metrics["iterations"] = float(bm.get("iterations", 0))

            elif run_type == "aggregate":
                agg = bm.get("aggregate_name", name.rsplit("_", 1)[-1])
                if agg == "mean":
                    metrics["real_time_mean_ms"] = bm.get("real_time", 0.0) * scale
                elif agg == "median":
                    metrics["real_time_median_ms"] = bm.get("real_time", 0.0) * scale
                elif agg == "stddev":
                    metrics["real_time_stddev_ms"] = bm.get("real_time", 0.0) * scale

        return metrics

    @staticmethod
    def _ns_scale(time_unit: str) -> float:
        """Return a scale factor to convert the given time unit to milliseconds.

        Args:
            time_unit: One of ``'ns'``, ``'us'``, ``'ms'``, ``'s'``.

        Returns:
            Multiplier to convert the value to milliseconds.
        """
        return {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}.get(time_unit, 1e-6)

    def _parse_metrics(self, output_text: str) -> dict[str, float]:
        """Parse timing metrics from mlir-opt --mlir-timing output.

        Expected format::

            ---Wall Time---  ---Name---
              0.0023 (100%)  mlir-opt
              0.0012 ( 52%)  Pipeline

        Also handles lines like::

            Wall Time: 0.0023s
            User Time: 0.0012s

        Args:
            output_text: Raw stdout from the tool.

        Returns:
            Dict mapping metric names to float values (times in seconds).
        """
        metrics: dict[str, float] = {}

        # Pattern 1: MLIR timing table header + rows
        # The first numeric entry after the header is the total wall time
        header_pattern = re.compile(
            r"-+Wall Time-+\s+-+Name-+",
            re.IGNORECASE,
        )
        row_pattern = re.compile(
            r"^\s*([\d.]+)\s*\(\s*[\d.]+%\s*\)\s+(.+)$",
            re.MULTILINE,
        )

        if header_pattern.search(output_text):
            for match in row_pattern.finditer(output_text):
                value_str, name = match.group(1), match.group(2).strip()
                try:
                    value = float(value_str)
                except ValueError:
                    continue
                # Use the name as the key; the first entry (e.g. "mlir-opt") is
                # typically the total.  Map common names to canonical keys.
                canonical = self._canonical_metric_name(name)
                # Store only the first occurrence (highest-level entry)
                metrics.setdefault(canonical, value)

        # Pattern 2: "Key: value[s]" lines
        kv_pattern = re.compile(
            r"^([\w\s]+):\s*([\d.]+)\s*s?\s*$",
            re.MULTILINE | re.IGNORECASE,
        )
        for match in kv_pattern.finditer(output_text):
            key_raw, val_str = match.group(1).strip(), match.group(2)
            canonical = self._canonical_metric_name(key_raw)
            try:
                metrics.setdefault(canonical, float(val_str))
            except ValueError:
                pass

        return metrics

    @staticmethod
    def _canonical_metric_name(name: str) -> str:
        """Map a raw metric name to a canonical lowercase snake_case key.

        Args:
            name: Raw name from tool output.

        Returns:
            Canonical metric key.
        """
        mapping = {
            "wall time": "wall_time",
            "user time": "user_time",
            "system time": "system_time",
            "mlir-opt": "wall_time",
            "mlir-translate": "wall_time",
            "llc": "wall_time",
            "pipeline": "pipeline_time",
        }
        lower = name.lower().strip()
        return mapping.get(lower, lower.replace(" ", "_").replace("-", "_"))

    def _format_report(
        self,
        data: dict[str, Any],
        run_configs: list[str],
        report_config: dict[str, Any],
        raw_data: bool,
        digits_sep: str,
        fmt: str = "markdown",
    ) -> str:
        """Format comparison data as markdown or CSV.

        Args:
            data: Nested comparison dict from compare().
            run_configs: List of run config names.
            report_config: Report config dict for metric display names.
            raw_data: Include raw values.
            digits_sep: Thousands separator.
            fmt: 'markdown' or 'csv'.

        Returns:
            Formatted report string.
        """
        # Build metric display name map from report_config
        metric_display: dict[str, str] = {}
        for m in report_config.get("metrics", []):
            metric_display[m.get("key", "").replace(" ", "_").lower()] = (
                m.get("name", m.get("key", ""))
            )
            metric_display[m.get("name", "")] = m.get("name", m.get("key", ""))

        if fmt == "csv":
            return self._format_csv(data, run_configs, raw_data, digits_sep)
        if fmt == "terminal":
            return self._format_terminal(data, run_configs, raw_data, digits_sep, metric_display)
        return self._format_markdown(data, run_configs, raw_data, digits_sep, metric_display)

    def _format_markdown(
        self,
        data: dict[str, Any],
        run_configs: list[str],
        raw_data: bool,
        digits_sep: str,
        metric_display: dict[str, str],
    ) -> str:
        """Render comparison data as a Markdown table.

        Args:
            data: Nested comparison dict.
            run_configs: Run config names.
            raw_data: Include raw values.
            digits_sep: Thousands separator.
            metric_display: Mapping from canonical key to display name.

        Returns:
            Markdown table string.
        """
        lines: list[str] = ["# Performance Report", ""]

        if not data:
            lines.append("_No data available._")
            return "\n".join(lines)

        baseline = run_configs[0]
        comparisons = run_configs[1:]

        for tc_name, metrics in sorted(data.items()):
            lines.append(f"## Test Case: {tc_name}")
            lines.append("")

            # Build header
            header_parts = ["| Metric"]
            sep_parts = ["|:------"]
            if raw_data:
                header_parts.append(f"| {baseline}")
                sep_parts.append("|------:")
                for rc in comparisons:
                    header_parts.append(f"| {rc}")
                    sep_parts.append("|------:")
            for rc in comparisons:
                header_parts.append(f"| vs {rc} (%)")
                sep_parts.append("|------:")
            header_parts.append("|")
            sep_parts.append("|")

            lines.append("".join(header_parts))
            lines.append("".join(sep_parts))

            for metric_key, metric_data in sorted(metrics.items()):
                display = metric_display.get(metric_key, metric_key)
                row_parts = [f"| {display}"]

                if raw_data:
                    base_val = metric_data.get(baseline)
                    row_parts.append(
                        f"| {self._fmt_number(base_val, digits_sep)}"
                    )
                    for rc in comparisons:
                        rc_val = metric_data.get(rc)
                        row_parts.append(
                            f"| {self._fmt_number(rc_val, digits_sep)}"
                        )

                for rc in comparisons:
                    imp_key = f"improvement_{rc}_vs_{baseline}"
                    imp = metric_data.get(imp_key)
                    if imp is not None:
                        row_parts.append(f"| {imp:+.2f}%")
                    else:
                        row_parts.append("| N/A")

                row_parts.append("|")
                lines.append("".join(row_parts))

            lines.append("")

        return "\n".join(lines)

    def _format_terminal(
        self,
        data: dict[str, Any],
        run_configs: list[str],
        raw_data: bool,
        digits_sep: str,
        metric_display: dict[str, str],
    ) -> str:
        """Render comparison data as an aligned plain-text table for terminal output.

        Args:
            data: Nested comparison dict.
            run_configs: Run config names.
            raw_data: Include raw values.
            digits_sep: Thousands separator.
            metric_display: Mapping from canonical key to display name.

        Returns:
            Plain-text table string.
        """
        lines: list[str] = ["Performance Report", ""]

        if not data:
            lines.append("No data available.")
            return "\n".join(lines)

        baseline = run_configs[0]
        comparisons = run_configs[1:]

        for tc_name, metrics in sorted(data.items()):
            lines.append(f"Test Case: {tc_name}")

            # Build column headers
            col_headers = ["Metric"]
            if raw_data:
                col_headers.append(baseline)
                col_headers.extend(comparisons)
            col_headers.extend(f"vs {rc}" for rc in comparisons)

            # Build data rows
            rows: list[list[str]] = []
            for metric_key, metric_data in sorted(metrics.items()):
                display = metric_display.get(metric_key, metric_key)
                row = [display]
                if raw_data:
                    row.append(self._fmt_number(metric_data.get(baseline), digits_sep))
                    for rc in comparisons:
                        row.append(self._fmt_number(metric_data.get(rc), digits_sep))
                for rc in comparisons:
                    imp_key = f"improvement_{rc}_vs_{baseline}"
                    imp = metric_data.get(imp_key)
                    row.append(f"{imp:+.2f}%" if imp is not None else "N/A")
                rows.append(row)

            # Compute column widths
            col_widths = [len(h) for h in col_headers]
            for row in rows:
                for i, cell in enumerate(row):
                    if i < len(col_widths):
                        col_widths[i] = max(col_widths[i], len(cell))

            # Separator width
            total_width = sum(col_widths) + 2 * (len(col_widths) - 1)

            # Header line
            header_cells = [col_headers[0].ljust(col_widths[0])]
            for i, h in enumerate(col_headers[1:], 1):
                header_cells.append(h.rjust(col_widths[i]))
            lines.append("  ".join(header_cells))
            lines.append("-" * total_width)

            # Data rows
            for row in rows:
                cells = [row[0].ljust(col_widths[0])]
                for i, cell in enumerate(row[1:], 1):
                    cells.append(cell.rjust(col_widths[i]))
                lines.append("  ".join(cells))

            lines.append("")

        return "\n".join(lines)

    def _format_csv(
        self,
        data: dict[str, Any],
        run_configs: list[str],
        raw_data: bool,
        digits_sep: str,
    ) -> str:
        """Render comparison data as CSV.

        Args:
            data: Nested comparison dict.
            run_configs: Run config names.
            raw_data: Include raw values.
            digits_sep: Thousands separator (applied to raw values).

        Returns:
            CSV string.
        """
        output = io.StringIO()
        writer = csv.writer(output)

        baseline = run_configs[0]
        comparisons = run_configs[1:]

        # Header row
        header = ["test_case", "metric"]
        if raw_data:
            header.append(baseline)
            header.extend(comparisons)
        for rc in comparisons:
            header.append(f"improvement_{rc}_vs_{baseline}_pct")
        writer.writerow(header)

        for tc_name, metrics in sorted(data.items()):
            for metric_key, metric_data in sorted(metrics.items()):
                row: list[str] = [tc_name, metric_key]
                if raw_data:
                    base_val = metric_data.get(baseline)
                    row.append(self._fmt_number(base_val, digits_sep))
                    for rc in comparisons:
                        rc_val = metric_data.get(rc)
                        row.append(self._fmt_number(rc_val, digits_sep))
                for rc in comparisons:
                    imp_key = f"improvement_{rc}_vs_{baseline}"
                    imp = metric_data.get(imp_key)
                    row.append(f"{imp:.2f}" if imp is not None else "")
                writer.writerow(row)

        return output.getvalue()

    @staticmethod
    def _fmt_number(value: float | None, sep: str) -> str:
        """Format a number with thousands separator.

        Always uses fixed-point notation so the thousands separator is visible.

        Args:
            value: Numeric value or None.
            sep: Thousands separator character (e.g. ',', '_', ' ').

        Returns:
            Formatted string.
        """
        if value is None:
            return "N/A"
        # Use fixed-point with up to 6 significant digits expressed as float.
        # We want thousands separators, so we use the comma group format and
        # then substitute the desired separator character.
        formatted = f"{value:,.6f}".rstrip("0").rstrip(".")
        if sep != ",":
            formatted = formatted.replace(",", sep)
        return formatted
