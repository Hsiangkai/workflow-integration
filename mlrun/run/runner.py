"""Run orchestration: execute tool pipelines and capture results to workspace."""
import logging
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlrun.utils.shell import ShellError, run_command
from mlrun.workspace.workspace import Workspace

logger = logging.getLogger(__name__)

_FUNC_RE = re.compile(r'\bfunc(?:\.func)?\s+@(\w+)')
# Matches a single parameter type: tensor<NxMxf32> or a scalar like f32/i32
_PARAM_RE = re.compile(r'%\w+\s*:\s*(tensor<[^>]+>|\w+)')
# Strips tensor<...> wrapper to get the iree-benchmark-module --input= value
_TENSOR_RE = re.compile(r'^tensor<(.+)>$')


def _infer_function(source: str) -> str | None:
    """Return the single public function name from an MLIR source file.

    Scans for ``func @name`` / ``func.func @name`` definitions. If exactly
    one is found it is returned automatically. If zero or multiple are found,
    returns None (caller must require --function).
    """
    try:
        text = Path(source).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    names = _FUNC_RE.findall(text)
    if len(names) == 1:
        logger.info("Auto-detected function: %s", names[0])
        return names[0]
    if len(names) > 1:
        logger.info(
            "Multiple functions in source (%s) — use --function to select one: %s",
            source, ", ".join(names),
        )
    return None


def _infer_inputs(source: str, function: str) -> list[str]:
    """Return iree-benchmark-module --input values for each parameter of ``function``.

    Parses ``func.func @name(%a: TYPE, %b: TYPE, ...) ->`` and converts each
    parameter type to the benchmark input format (e.g. ``tensor<64x64xf32>``
    becomes ``64x64xf32``).  Returns an empty list if parsing fails.
    """
    try:
        text = Path(source).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    # Find the function signature line
    sig_re = re.compile(
        r'\bfunc(?:\.func)?\s+@' + re.escape(function) + r'\s*\(([^)]*)\)',
        re.DOTALL,
    )
    m = sig_re.search(text)
    if not m:
        return []

    inputs: list[str] = []
    for param_type in _PARAM_RE.findall(m.group(1)):
        t = _TENSOR_RE.match(param_type)
        inputs.append(t.group(1) if t else param_type)
    return inputs


class RunError(Exception):
    """Raised when a run step fails."""


class Runner:
    """Orchestrate tool execution for a pipeline run.

    Pipeline stage args support template substitution with these variables:

    +-----------------+--------------------------------------------------+
    | Variable        | Value                                            |
    +=================+==================================================+
    | ``{source}``    | Source file path                                 |
    | ``{name}``      | Source filename stem                             |
    | ``{outputs_dir}`` | Absolute path to the outputs/ directory        |
    | ``{logs_dir}``  | Absolute path to the logs/ directory             |
    | ``{function}``  | Function name (from --function CLI arg)          |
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
        function: str | None = None,
        target_device: str | None = None,
        source: str | None = None,
        clean: bool = False,
        clean_data: bool = False,
        extra_opts: dict[str, Any] | None = None,
    ) -> None:
        extra_opts = extra_opts or {}

        device = target_device or self.config.get("device", "model")

        pipeline: list[dict[str, Any]] = self.config.get("pipeline", [])
        if not pipeline:
            logger.warning("No pipeline defined in run config '%s'.", self.run_config_name)
            return

        if not source:
            raise RunError(
                "No source file specified. Specify one with --source."
            )

        if not function:
            function = _infer_function(source)

        tc_name = Path(source).stem

        self._run_pipeline(
            tc_name=tc_name,
            function=function,
            pipeline=pipeline,
            device=device,
            source_file=source,
            clean=clean,
            clean_data=clean_data,
            extra_opts=extra_opts,
        )

        logger.info("Pipeline completed.")

    # ------------------------------------------------------------------
    # Pipeline mode (IREE and other multi-stage tools)
    # ------------------------------------------------------------------

    def _run_pipeline(
        self,
        tc_name: str,
        function: str | None,
        pipeline: list[dict[str, Any]],
        device: str,
        source_file: str,
        clean: bool,
        clean_data: bool,
        extra_opts: dict[str, Any],
    ) -> None:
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

        ctx: dict[str, str] = {
            "source": source_file,
            "name": tc_name,
            "outputs_dir": str(outputs_dir),
            "logs_dir": str(logs_dir),
            "function": function or "",
            "device": device,
            "backend": self.config.get("backend", "llvm-cpu"),
            **{k: str(v) for k, v in self.config.get("tools", {}).items()},
            **{k: str(v) for k, v in extra_opts.items()},
        }

        stage_results: list[dict[str, Any]] = []
        overall_exit_code = 0
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        total_start = time.monotonic()

        for stage_cfg in pipeline:
            stage_name = stage_cfg.get("stage", "unknown")
            logger.info("  Stage: %s", stage_name)

            try:
                tool = stage_cfg["tool"].format(**ctx)
            except KeyError as exc:
                raise RunError(
                    f"Unresolved template variable {exc} in stage '{stage_name}' "
                    f"of run '{tc_name}'"
                ) from exc

            try:
                args = [str(a).format(**ctx) for a in stage_cfg.get("args", [])]
            except KeyError as exc:
                raise RunError(
                    f"Unresolved template variable {exc} in args of stage "
                    f"'{stage_name}', run '{tc_name}'"
                ) from exc

            if stage_cfg.get("add_inputs"):
                for input_type in _infer_inputs(source_file, function or ""):
                    args.append(f"--input={input_type}")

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
                    stream_stderr=False,
                )
                exit_code = result.returncode

                if capture_output and output_file and result.stdout:
                    out_path = outputs_dir / output_file
                    out_path.write_text(result.stdout, encoding="utf-8")
                    logger.debug("Saved %s output to %s", stage_name, out_path)

                if result.returncode != 0:
                    logger.warning(
                        "Stage '%s' of run '%s' exited with code %d",
                        stage_name, tc_name, result.returncode,
                    )
                    if self.verbose and result.stderr:
                        logger.debug("stderr: %s", result.stderr)
                    overall_exit_code = result.returncode

            except FileNotFoundError:
                exit_code = 127
                overall_exit_code = exit_code
                logger.error(
                    "Stage '%s': tool not found: %s  "
                    "(run 'mlrun.py build --targets iree-dump-module' to build it)",
                    stage_name, tool,
                )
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
