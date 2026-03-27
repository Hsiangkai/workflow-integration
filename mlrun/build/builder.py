"""Build orchestration: git clone, cmake configure/build, and scripts."""
import logging
import shutil
from pathlib import Path
from typing import Any

from mlrun.utils.shell import ShellError, run_command

logger = logging.getLogger(__name__)


class BuildError(Exception):
    """Raised when a build step fails."""


class Builder:
    """Orchestrate multi-step builds defined by a build config.

    Supported step types:
        git_clone - Clone a git repository.
        cmake     - Configure with CMake then build with ninja/make.
        script    - Execute an arbitrary script.

    Args:
        config: Parsed build configuration dict.
        workspace_dir: Root directory for build artefacts.
        verbose: Enable verbose shell logging.
    """

    def __init__(
        self,
        config: dict[str, Any],
        workspace_dir: Path,
        verbose: bool = False,
    ) -> None:
        self.config = config
        self.workspace_dir = Path(workspace_dir).resolve()
        self.verbose = verbose

        # Resolve the build root from config or default to workspace_dir/build
        build_dir_name: str = config.get("build_dir", "build")
        self.build_root = self.workspace_dir / build_dir_name

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build(
        self,
        targets: list[str] | None = None,
        clean: bool = False,
        jobs: int = 4,
        git_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Execute all build steps from the config.

        Args:
            targets: Specific build targets to build. If None, build all.
            clean: If True, remove the build directory first.
            jobs: Number of parallel jobs for build tools.
            git_overrides: CLI overrides applied to the first ``git_clone`` step:
                - ``url``    — override repository URL
                - ``branch`` — override branch/tag
                - ``commit`` — check out this commit SHA after cloning
                - ``skip``   — skip the clone step entirely (use existing source)

        Raises:
            BuildError: On step failure.
        """
        git_overrides = git_overrides or {}

        if clean and self.build_root.exists():
            logger.info("Cleaning build directory: %s", self.build_root)
            shutil.rmtree(self.build_root)

        steps: list[dict[str, Any]] = self.config.get("steps", [])
        if not steps:
            logger.warning("No build steps defined in config.")
            return

        global_env: dict[str, str] = {}
        for k, v in self.config.get("environment", {}).items():
            global_env[str(k)] = str(v)

        logs_dir = self.workspace_dir / "logs" / "build"
        logs_dir.mkdir(parents=True, exist_ok=True)

        first_clone_seen = False
        for step in steps:
            step_type: str = step.get("type", "")
            step_name: str = step.get("name", step_type)
            log_file = logs_dir / f"{step_name}.log"
            logger.info("==> Step: %s (%s)  [log: %s]", step_name, step_type, log_file)

            try:
                match step_type:
                    case "git_clone":
                        effective_step = dict(step)
                        if not first_clone_seen and git_overrides:
                            first_clone_seen = True
                            if git_overrides.get("skip"):
                                logger.info("Skipping clone step (--no-clone).")
                                continue
                            if "url" in git_overrides:
                                effective_step["url"] = git_overrides["url"]
                                logger.info("  URL overridden: %s", git_overrides["url"])
                            if "branch" in git_overrides:
                                effective_step["branch"] = git_overrides["branch"]
                                logger.info("  Branch overridden: %s", git_overrides["branch"])
                        self._step_git_clone(effective_step, global_env, git_overrides, log_file)
                    case "cmake":
                        self._step_cmake(step, global_env, targets, jobs, log_file)
                    case "script":
                        self._step_script(step, global_env, log_file)
                    case _:
                        raise BuildError(
                            f"Unknown build step type: {step_type!r} in step {step_name!r}"
                        )
            except ShellError as exc:
                raise BuildError(
                    f"Build step {step_name!r} failed: {exc}"
                ) from exc

        logger.info("Build completed successfully.")

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _step_git_clone(
        self,
        step: dict[str, Any],
        global_env: dict[str, str],
        git_overrides: dict[str, Any] | None = None,
        log_file: Path | None = None,
    ) -> None:
        """Handle a git_clone step.

        Args:
            step: Step configuration dict (may already have overrides merged in).
            global_env: Inherited environment variables.
            git_overrides: Optional overrides; used here only for ``commit`` pinning.
            log_file: Optional path to write combined command output.
        """
        git_overrides = git_overrides or {}
        url: str = step["url"]
        dest_rel: str = step.get("dest", "src/repo")
        branch: str | None = step.get("branch")
        recurse: bool = step.get("recurse_submodules", False)
        skip_if_exists: bool = step.get("skip_if_exists", True)

        dest = (self.workspace_dir / dest_rel).resolve()
        if dest.exists() and skip_if_exists:
            logger.info("Skipping clone, destination exists: %s", dest)
            # Still honour commit pinning even on an existing clone
            if git_overrides.get("commit"):
                self._checkout_commit(dest, git_overrides["commit"], global_env)
            return

        cmd: list[str] = ["git", "clone"]
        if branch:
            cmd += ["--branch", branch]
        if recurse:
            cmd.append("--recurse-submodules")
        cmd += [url, str(dest)]

        dest.parent.mkdir(parents=True, exist_ok=True)
        run_command(cmd, env=global_env or None, verbose=self.verbose,
                    stream=True, log_file=log_file)

        if git_overrides.get("commit"):
            self._checkout_commit(dest, git_overrides["commit"], global_env)

    def _checkout_commit(
        self,
        repo_dir: Path,
        commit: str,
        env: dict[str, str],
    ) -> None:
        """Check out a specific commit in the given repo directory.

        Args:
            repo_dir: Path to the git repository.
            commit: Commit SHA or ref to check out.
            env: Environment variables for the git command.
        """
        logger.info("Pinning to commit: %s in %s", commit, repo_dir)
        run_command(
            ["git", "checkout", commit],
            cwd=repo_dir,
            env=env or None,
            verbose=self.verbose,
        )

    def _step_cmake(
        self,
        step: dict[str, Any],
        global_env: dict[str, str],
        requested_targets: list[str] | None,
        jobs: int,
        log_file: Path | None = None,
    ) -> None:
        """Handle a cmake configure + build step.

        Args:
            step: Step configuration dict.
            global_env: Inherited environment variables.
            requested_targets: User-requested build targets (may filter step targets).
            jobs: Parallel job count.
            log_file: Optional path to write combined command output.
        """
        src_dir = (self.workspace_dir / step["src_dir"]).resolve()
        build_dir = (self.workspace_dir / step["build_dir"]).resolve()
        build_type: str = step.get("build_type", "Release")
        generator: str = step.get("generator", "Ninja")
        cmake_flags: list[str] = step.get("cmake_flags", [])

        # Merge step-level environment over global
        step_env: dict[str, str] = {**global_env}
        for k, v in step.get("environment", {}).items():
            step_env[str(k)] = str(v)

        build_dir.mkdir(parents=True, exist_ok=True)

        # CMake configure — log to <step>.configure.log
        configure_log = log_file.with_suffix(".configure.log") if log_file else None
        configure_cmd: list[str] = [
            "cmake",
            str(src_dir),
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-G{generator}",
        ] + cmake_flags

        run_command(
            configure_cmd,
            cwd=build_dir,
            env=step_env or None,
            verbose=self.verbose,
            stream=True,
            log_file=configure_log,
        )

        # Determine which build targets to pass to cmake --build
        step_targets_config: dict[str, Any] = step.get("targets", {})
        build_target_names: list[str] = []

        if requested_targets:
            for rt in requested_targets:
                if rt in step_targets_config:
                    build_target_names.extend(
                        step_targets_config[rt].get("build_targets", [])
                    )
        else:
            # Build all targets defined in the step
            for target_cfg in step_targets_config.values():
                build_target_names.extend(target_cfg.get("build_targets", []))

        build_cmd: list[str] = [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            str(jobs),
        ]
        for t in build_target_names:
            build_cmd += ["--target", t]

        # cmake --build log to <step>.build.log
        build_log = log_file.with_suffix(".build.log") if log_file else None
        run_command(
            build_cmd,
            cwd=build_dir,
            env=step_env or None,
            verbose=self.verbose,
            stream=True,
            log_file=build_log,
        )

    def _step_script(
        self,
        step: dict[str, Any],
        global_env: dict[str, str],
        log_file: Path | None = None,
    ) -> None:
        """Handle a script step.

        Args:
            step: Step configuration dict.
            global_env: Inherited environment variables.
            log_file: Optional path to write combined command output.
        """
        script: str = step["script"]
        args: list[str] = [str(a) for a in step.get("args", [])]
        cwd_rel: str | None = step.get("cwd")
        cwd = (self.workspace_dir / cwd_rel).resolve() if cwd_rel else self.workspace_dir.resolve()

        step_env: dict[str, str] = {**global_env}
        for k, v in step.get("environment", {}).items():
            step_env[str(k)] = str(v)

        cmd = [script] + args
        run_command(
            cmd,
            cwd=cwd,
            env=step_env or None,
            verbose=self.verbose,
            stream=True,
            log_file=log_file,
        )
