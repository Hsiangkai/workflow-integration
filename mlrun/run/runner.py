"""Run orchestration: execute MLIR tools and capture results."""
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
        target_device: str = "model",
        source: str | None = None,
        clean: bool = False,
        clean_data: bool = False,
        extra_opts: dict[str, Any] | None = None,
    ) -> None:
        """Execute configured test cases.

        Args:
            targets: Specific test case names to run. If None, run all.
            target_device: Device/platform name (used as workspace dimension).
            source: Override the source file for all test cases.
            clean: Remove each run directory before running.
            clean_data: Remove outputs/ directory only before running.
            extra_opts: Additional options passed to the tool (e.g. shader_dump).

        Raises:
            RunError: When a test case fails.
        """
        extra_opts = extra_opts or {}
        tool_cfg: dict[str, Any] = self.config.get("tool", {})
        binary: str = tool_cfg.get("binary", "mlir-opt")
        timing_flag: str | None = tool_cfg.get("timing_flag")

        test_cases: list[dict[str, Any]] = self.config.get("test_cases", [])
        if not test_cases:
            logger.warning("No test cases defined in run config.")
            return

        # Filter to requested targets
        if targets:
            test_cases = [tc for tc in test_cases if tc.get("name") in targets]
            if not test_cases:
                logger.warning("No test cases matched targets: %s", targets)
                return

        for tc in test_cases:
            tc_name: str = tc.get("name", "unnamed")
            self._run_test_case(
                tc=tc,
                tc_name=tc_name,
                binary=binary,
                timing_flag=timing_flag,
                target_device=target_device,
                source_override=source,
                clean=clean,
                clean_data=clean_data,
                extra_opts=extra_opts,
            )

        logger.info("All test cases completed.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_test_case(
        self,
        tc: dict[str, Any],
        tc_name: str,
        binary: str,
        timing_flag: str | None,
        target_device: str,
        source_override: str | None,
        clean: bool,
        clean_data: bool,
        extra_opts: dict[str, Any],
    ) -> None:
        """Run a single test case.

        Args:
            tc: Test case config dict.
            tc_name: Test case name.
            binary: Path to the tool binary.
            timing_flag: Optional flag to enable timing output.
            target_device: Device name for workspace path.
            source_override: If set, use this source instead of tc source.
            clean: Remove the entire run dir before running.
            clean_data: Remove outputs/ before running.
            extra_opts: Extra runtime options.
        """
        logger.info("Running test case: %s (target: %s)", tc_name, target_device)

        run_path = self.workspace.run_dir(target_device, self.run_config_name, tc_name)

        if clean and run_path.exists():
            logger.debug("Cleaning run directory: %s", run_path)
            shutil.rmtree(run_path)

        self.workspace.create_run(target_device, self.run_config_name, tc_name)

        outputs_dir = run_path / "outputs"
        if clean_data and outputs_dir.exists():
            logger.debug("Cleaning outputs directory: %s", outputs_dir)
            shutil.rmtree(outputs_dir)
            outputs_dir.mkdir(parents=True, exist_ok=True)

        # Resolve source file
        source_file: str = source_override or tc.get("source", "")
        passes: list[str] = tc.get("passes", [])

        # Build command
        cmd: list[str] = [binary]
        if timing_flag:
            cmd.append(timing_flag)
        cmd.extend(passes)

        # shader_dump / verification
        shader_dump: str | None = extra_opts.get("shader_dump")
        if shader_dump:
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
                cwd=self.workspace.base_dir,
                capture=True,
                check=False,
                log_file=log_file,
                verbose=self.verbose,
            )
            exit_code = result.returncode
            with stdout_file.open("w", encoding="utf-8") as fh:
                fh.write(result.stdout or "")
            if result.returncode != 0:
                logger.warning(
                    "Test case %s exited with code %d", tc_name, result.returncode
                )
                logger.debug("stderr: %s", result.stderr)
        except ShellError as exc:
            exit_code = exc.returncode
            logger.error("Test case %s failed: %s", tc_name, exc)

        elapsed = time.monotonic() - start

        metadata: dict[str, Any] = {
            "timestamp": timestamp,
            "run_config": self.run_config_name,
            "target": target_device,
            "test_case": tc_name,
            "exit_code": exit_code,
            "elapsed_seconds": round(elapsed, 4),
            "passes": passes,
            "tool_binary": binary,
        }
        self.workspace.save_metadata(
            target_device, self.run_config_name, tc_name, metadata
        )
        logger.debug("Saved metadata for %s (elapsed=%.3fs)", tc_name, elapsed)
