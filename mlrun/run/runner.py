"""Run orchestration: execute tool pipelines and capture results to workspace."""
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlrun.utils.shell import ShellError, run_command
from mlrun.workspace.workspace import Workspace

logger = logging.getLogger(__name__)


class RunError(Exception):
    """Raised when a run step fails."""


class Runner:
    """Orchestrate tool execution for one or more test cases.

    Each test case may specify either:
    - A ``pipeline`` list of stages (e.g. compile then benchmark), or
    - A simple ``tool`` + ``passes`` list (legacy single-tool mode).

    Pipeline stage args support template substitution with these variables:

    +-----------------+--------------------------------------------------+
    | Variable        | Value                                            |
    +=================+==================================================+
    | ``{source}``    | Source file path                                 |
    | ``{name}``      | Test case name                                   |
    | ``{outputs_dir}`` | Absolute path to the outputs/ directory        |
    | ``{logs_dir}``  | Absolute path to the logs/ directory             |
    | ``{function}``  | Function name (from test case config)            |
    | ``{device}``    | Device/target (from run config)                  |
    | ``{backend}``   | Compiler backend (from run config)               |
    | ``{<tool>}``    | Any key from the run config ``tools`` dict       |
    +-----------------+--------------------------------------------------+

    Args:
        config: Parsed run configuration dict.
        workspace: Workspace instance for directory management.
        verbose: Enable verbose shell logging.
    """

    def __init__(
        self,
        config: dict[str, Any],
        workspace: Workspace,
        verbose: bool = False,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.verbose = verbose
        self.run_config_name: str = config.get("name", "unknown")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        targets: list[str] | None = None,
        target_device: str | None = None,
        source: str | None = None,
        clean: bool = False,
        clean_data: bool = False,
        extra_opts: dict[str, Any] | None = None,
    ) -> None:
        """Execute configured test cases.

        Args:
            targets: Specific test case names to run. If None, run all.
            target_device: Device/platform name; overrides config ``device``.
            source: Override the source file for all test cases.
            clean: Remove each run directory before running.
            clean_data: Remove outputs/ directory only before running.
            extra_opts: Extra options forwarded to tool stages.

        Raises:
            RunError: When a test case pipeline fails.
        """
        extra_opts = extra_opts or {}

        # Device: CLI override > config value > "model"
        device = target_device or self.config.get("device", "model")

        test_cases: list[dict[str, Any]] = self.config.get("test_cases", [])
        if not test_cases:
            logger.warning("No test cases defined in run config '%s'.", self.run_config_name)
            return

        if targets:
            test_cases = [tc for tc in test_cases if tc.get("name") in targets]
            if not test_cases:
                logger.warning("No test cases matched targets: %s", targets)
                return

        for tc in test_cases:
            tc_name: str = tc.get("name", "unnamed")
            logger.info("Starting test case: %s  [device=%s]", tc_name, device)

            if "pipeline" in tc:
                self._run_pipeline(
                    tc=tc,
                    tc_name=tc_name,
                    device=device,
                    source_override=source,
                    clean=clean,
                    clean_data=clean_data,
                    extra_opts=extra_opts,
                )
            else:
                self._run_simple(
                    tc=tc,
                    tc_name=tc_name,
                    device=device,
                    source_override=source,
                    clean=clean,
                    clean_data=clean_data,
                    extra_opts=extra_opts,
                )

        logger.info("All test cases completed.")

    # ------------------------------------------------------------------
    # Pipeline mode (IREE and other multi-stage tools)
    # ------------------------------------------------------------------

    def _run_pipeline(
        self,
        tc: dict[str, Any],
        tc_name: str,
        device: str,
        source_override: str | None,
        clean: bool,
        clean_data: bool,
        extra_opts: dict[str, Any],
    ) -> None:
        """Execute a multi-stage pipeline for one test case.

        Args:
            tc: Test case configuration dict containing ``pipeline`` list.
            tc_name: Test case name.
            device: Target device string.
            source_override: If set, use this source file instead of tc source.
            clean: Remove run directory before starting.
            clean_data: Remove outputs/ before starting.
            extra_opts: Extra options (currently forwarded as template vars).
        """
        run_path = self.workspace.run_dir(device, self.run_config_name, tc_name)

        if clean and run_path.exists():
            logger.debug("Cleaning run directory: %s", run_path)
            shutil.rmtree(run_path)

        self.workspace.create_run(device, self.run_config_name, tc_name)

        outputs_dir = run_path / "outputs"
        logs_dir = run_path / "logs"

        if clean_data and outputs_dir.exists():
            logger.debug("Cleaning outputs: %s", outputs_dir)
            shutil.rmtree(outputs_dir)
            outputs_dir.mkdir(parents=True, exist_ok=True)

        source_file = source_override or tc.get("source")
        if not source_file:
            raise RunError(
                f"No source file for test case '{tc_name}'. "
                "Specify one with --source."
            )

        # Build template context
        ctx: dict[str, str] = {
            "source": source_file,
            "name": tc_name,
            "outputs_dir": str(outputs_dir),
            "logs_dir": str(logs_dir),
            "function": tc.get("function", "main"),
            "device": device,
            "backend": self.config.get("backend", "llvm-cpu"),
            # Merge all tool binaries from the run config
            **{k: str(v) for k, v in self.config.get("tools", {}).items()},
            # Extra opts override
            **{k: str(v) for k, v in extra_opts.items()},
        }

        stages: list[dict[str, Any]] = tc.get("pipeline", [])
        stage_results: list[dict[str, Any]] = []
        overall_exit_code = 0
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        total_start = time.monotonic()

        for stage_cfg in stages:
            stage_name = stage_cfg.get("stage", "unknown")
            logger.info("  Stage: %s", stage_name)

            try:
                tool = stage_cfg["tool"].format(**ctx)
            except KeyError as exc:
                raise RunError(
                    f"Unresolved template variable {exc} in stage '{stage_name}' "
                    f"of test case '{tc_name}'"
                ) from exc

            try:
                args = [str(a).format(**ctx) for a in stage_cfg.get("args", [])]
            except KeyError as exc:
                raise RunError(
                    f"Unresolved template variable {exc} in args of stage "
                    f"'{stage_name}', test case '{tc_name}'"
                ) from exc

            cmd = [tool] + args
            capture_output: bool = stage_cfg.get("capture_output", False)
            output_file: str | None = stage_cfg.get("output_file")

            log_file = logs_dir / f"{stage_name}.log"
            stage_start = time.monotonic()
            exit_code = 0

            try:
                result = run_command(
                    cmd,
                    capture=True,
                    check=False,
                    log_file=log_file,
                    verbose=self.verbose,
                    stream=not capture_output,
                    stream_stderr=capture_output,
                )
                exit_code = result.returncode

                if capture_output and output_file and result.stdout:
                    out_path = outputs_dir / output_file
                    out_path.write_text(result.stdout, encoding="utf-8")
                    logger.debug("Saved %s output to %s", stage_name, out_path)

                if result.returncode != 0:
                    logger.warning(
                        "Stage '%s' of test case '%s' exited with code %d",
                        stage_name, tc_name, result.returncode,
                    )
                    if self.verbose and result.stderr:
                        logger.debug("stderr: %s", result.stderr)
                    overall_exit_code = result.returncode

            except ShellError as exc:
                exit_code = exc.returncode
                overall_exit_code = exit_code
                logger.error("Stage '%s' failed: %s", stage_name, exc)

            stage_elapsed = time.monotonic() - stage_start
            stage_results.append({
                "stage": stage_name,
                "exit_code": exit_code,
                "elapsed_seconds": round(stage_elapsed, 4),
            })

        total_elapsed = time.monotonic() - total_start

        metadata: dict[str, Any] = {
            "timestamp": timestamp,
            "run_config": self.run_config_name,
            "target": device,
            "test_case": tc_name,
            "exit_code": overall_exit_code,
            "elapsed_seconds": round(total_elapsed, 4),
            "stages": stage_results,
            "backend": self.config.get("backend", ""),
            "source": source_file,
        }
        self.workspace.save_metadata(device, self.run_config_name, tc_name, metadata)
        logger.debug("Saved metadata for %s (elapsed=%.3fs)", tc_name, total_elapsed)

    # ------------------------------------------------------------------
    # Simple (legacy) mode: single tool + passes list
    # ------------------------------------------------------------------

    def _run_simple(
        self,
        tc: dict[str, Any],
        tc_name: str,
        device: str,
        source_override: str | None,
        clean: bool,
        clean_data: bool,
        extra_opts: dict[str, Any],
    ) -> None:
        """Run a single-tool test case (tool + passes list).

        Args:
            tc: Test case configuration dict.
            tc_name: Test case name.
            device: Target device string.
            source_override: If set, use this source instead of tc source.
            clean: Remove the entire run dir before running.
            clean_data: Remove outputs/ before running.
            extra_opts: Extra runtime options.
        """
        tool_cfg: dict[str, Any] = self.config.get("tool", {})
        binary: str = tool_cfg.get("binary", "mlir-opt")
        timing_flag: str | None = tool_cfg.get("timing_flag")

        run_path = self.workspace.run_dir(device, self.run_config_name, tc_name)

        if clean and run_path.exists():
            logger.debug("Cleaning run directory: %s", run_path)
            shutil.rmtree(run_path)

        self.workspace.create_run(device, self.run_config_name, tc_name)

        outputs_dir = run_path / "outputs"
        if clean_data and outputs_dir.exists():
            logger.debug("Cleaning outputs: %s", outputs_dir)
            shutil.rmtree(outputs_dir)
            outputs_dir.mkdir(parents=True, exist_ok=True)

        source_file: str = source_override or tc.get("source") or ""
        passes: list[str] = tc.get("passes", [])

        cmd: list[str] = [binary]
        if timing_flag:
            cmd.append(timing_flag)
        cmd.extend(passes)

        if extra_opts.get("shader_dump"):
            cmd += ["--verify-each"]

        if source_file:
            cmd.append(source_file)

        log_file = run_path / "logs" / "run.log"
        stdout_file = outputs_dir / "stdout.txt"

        start = time.monotonic()
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        exit_code = 0

        try:
            result = run_command(
                cmd,
                capture=True,
                check=False,
                log_file=log_file,
                verbose=self.verbose,
                stream=True,
            )
            exit_code = result.returncode
            stdout_file.write_text(result.stdout or "", encoding="utf-8")
            if result.returncode != 0:
                logger.warning("Test case %s exited with code %d", tc_name, result.returncode)
                logger.debug("stderr: %s", result.stderr)
        except ShellError as exc:
            exit_code = exc.returncode
            logger.error("Test case %s failed: %s", tc_name, exc)

        elapsed = time.monotonic() - start

        metadata: dict[str, Any] = {
            "timestamp": timestamp,
            "run_config": self.run_config_name,
            "target": device,
            "test_case": tc_name,
            "exit_code": exit_code,
            "elapsed_seconds": round(elapsed, 4),
            "passes": passes,
            "tool_binary": binary,
        }
        self.workspace.save_metadata(device, self.run_config_name, tc_name, metadata)
        logger.debug("Saved metadata for %s (elapsed=%.3fs)", tc_name, elapsed)
