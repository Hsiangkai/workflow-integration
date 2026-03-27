"""Shell command execution utilities."""
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class ShellError(Exception):
    """Raised when a shell command fails."""

    def __init__(
        self,
        message: str,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def __str__(self) -> str:
        parts = [super().__str__(), f"Return code: {self.returncode}"]
        if self.stderr:
            parts.append(f"Stderr: {self.stderr.strip()}")
        return "\n".join(parts)


def run_command(
    cmd: list[str] | str,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    capture: bool = True,
    check: bool = True,
    timeout: int | None = None,
    log_file: Path | str | None = None,
    verbose: bool = False,
    stream: bool = False,
    stream_stderr: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a shell command, optionally streaming output to the terminal.

    Args:
        cmd: Command as a list of strings or a shell string.
        cwd: Working directory for the command.
        env: Environment variables to set (merged with current env).
        capture: Whether to capture stdout/stderr (ignored when stream=True;
            both are always captured for the return value and log file).
        check: Whether to raise ShellError on non-zero exit.
        timeout: Timeout in seconds.
        log_file: Optional path to write combined output.
        verbose: Log command at DEBUG level.
        stream: Stream *both* stdout and stderr to the terminal in real-time
            while also capturing them.  Use for long-running build steps.
        stream_stderr: Stream only stderr to the terminal while capturing
            stdout silently.  Use for benchmark steps where stdout is
            structured data (JSON) but stderr shows progress.

    Returns:
        CompletedProcess with stdout/stderr strings.

    Raises:
        ShellError: If check=True and the command exits non-zero.
    """
    merged_env: dict[str, str] | None = None
    if env:
        merged_env = {**os.environ, **env}

    cmd_str = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
    logger.debug("Running: %s", cmd_str)
    if cwd:
        logger.debug("  cwd: %s", cwd)
    if env:
        logger.debug("  env overrides: %s", env)

    use_shell = isinstance(cmd, str)

    start = time.monotonic()

    if stream or stream_stderr:
        result = _run_streaming(
            cmd=cmd,
            cmd_str=cmd_str,
            cwd=cwd,
            merged_env=merged_env,
            use_shell=use_shell,
            timeout=timeout,
            stream_stdout=stream,
            stream_stderr=stream or stream_stderr,
        )
    else:
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd,
                env=merged_env,
                capture_output=capture,
                text=True,
                timeout=timeout,
                shell=use_shell,
            )
        except subprocess.TimeoutExpired as exc:
            raise ShellError(
                f"Command timed out after {timeout}s: {cmd_str}",
                returncode=-1,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
            ) from exc

    elapsed = time.monotonic() - start
    logger.debug("  exit=%d  elapsed=%.3fs", result.returncode, elapsed)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(f"Command: {cmd_str}\n")
            if cwd:
                fh.write(f"CWD: {cwd}\n")
            fh.write(f"Exit code: {result.returncode}\n")
            fh.write(f"Elapsed: {elapsed:.3f}s\n")
            fh.write("\n--- STDOUT ---\n")
            fh.write(result.stdout or "")
            fh.write("\n--- STDERR ---\n")
            fh.write(result.stderr or "")

    if check and result.returncode != 0:
        raise ShellError(
            f"Command failed (exit {result.returncode}): {cmd_str}",
            returncode=result.returncode,
            stdout=result.stdout or "",
            stderr=result.stderr or "",
        )

    return result


def _run_streaming(
    cmd: list[str] | str,
    cmd_str: str,
    cwd: Path | str | None,
    merged_env: dict[str, str] | None,
    use_shell: bool,
    timeout: int | None,
    stream_stdout: bool,
    stream_stderr: bool,
) -> subprocess.CompletedProcess[str]:
    """Run a command, streaming stdout and/or stderr to the terminal in real-time.

    Both streams are always captured and returned in the CompletedProcess
    result; streaming only controls whether they are also printed live.

    Args:
        cmd: Raw command.
        cmd_str: Human-readable command string (for error messages).
        cwd: Working directory.
        merged_env: Full environment dict (already merged with os.environ).
        use_shell: Whether to run via the shell.
        timeout: Optional timeout in seconds.
        stream_stdout: Print stdout lines to sys.stdout as they arrive.
        stream_stderr: Print stderr lines to sys.stderr as they arrive.

    Returns:
        CompletedProcess with captured stdout and stderr.

    Raises:
        ShellError: On timeout.
    """
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    def _reader(pipe, lines: list[str], dest, do_stream: bool) -> None:
        for line in pipe:
            lines.append(line)
            if do_stream:
                dest.write(line)
                dest.flush()

    try:
        with subprocess.Popen(
            cmd,
            cwd=cwd,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=use_shell,
            bufsize=1,
        ) as proc:
            t_out = threading.Thread(
                target=_reader,
                args=(proc.stdout, stdout_lines, sys.stdout, stream_stdout),
                daemon=True,
            )
            t_err = threading.Thread(
                target=_reader,
                args=(proc.stderr, stderr_lines, sys.stderr, stream_stderr),
                daemon=True,
            )
            t_out.start()
            t_err.start()

            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                t_out.join()
                t_err.join()
                raise ShellError(
                    f"Command timed out after {timeout}s: {cmd_str}",
                    returncode=-1,
                    stdout="".join(stdout_lines),
                    stderr="".join(stderr_lines),
                )

            t_out.join()
            t_err.join()

            return subprocess.CompletedProcess(
                args=cmd,
                returncode=proc.returncode,
                stdout="".join(stdout_lines),
                stderr="".join(stderr_lines),
            )
    except FileNotFoundError as exc:
        raise ShellError(
            f"Command not found: {cmd_str}",
            returncode=127,
        ) from exc


def parse_env_string(env_str: str) -> dict[str, str]:
    """Parse a space-separated KEY=VALUE environment string.

    Args:
        env_str: String like "CC=gcc CXX=g++ CFLAGS=-O2".

    Returns:
        Dict of environment variable names to values.

    Examples:
        >>> parse_env_string("CC=gcc CXX=g++")
        {'CC': 'gcc', 'CXX': 'g++'}
        >>> parse_env_string("")
        {}
    """
    result: dict[str, str] = {}
    if not env_str or not env_str.strip():
        return result

    for token in env_str.split():
        if "=" in token:
            key, _, value = token.partition("=")
            result[key.strip()] = value.strip()
        else:
            logger.warning("Ignoring malformed env token (no '='): %r", token)

    return result
