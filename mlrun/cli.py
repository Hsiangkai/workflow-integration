"""CLI argument parsing and dispatch for mlrun."""
import logging
import sys
from pathlib import Path
from typing import Any

import argparse

from mlrun.config.loader import list_configs, load_config, load_config_file
from mlrun.config.project import load_project_config, resolve_source
from mlrun.workspace.workspace import Workspace

logger = logging.getLogger(__name__)

try:
    import argcomplete
    _ARGCOMPLETE_AVAILABLE = True
except ImportError:
    _ARGCOMPLETE_AVAILABLE = False


def _load_project(args: argparse.Namespace) -> dict[str, Any]:
    """Load the project config (mlrun.yaml) honoring --project-config."""
    cfg_path = getattr(args, "project_config", None)
    return load_project_config(Path(cfg_path) if cfg_path else None)


def _resolve_workspace(args: argparse.Namespace, project_cfg: dict[str, Any] | None = None) -> Path:
    """Return the workspace path.

    Priority: --workspace CLI > mlrun.yaml workspace > CWD/workspace.
    """
    if getattr(args, "workspace", None):
        return Path(args.workspace)
    if project_cfg:
        proj_ws = project_cfg.get("workspace")
        if proj_ws:
            # Resolve relative to CWD (where mlrun.yaml lives may differ)
            return Path(proj_ws)
    return Path.cwd() / "workspace"


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that prints errors without calling sys.exit directly."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands.

    Returns:
        Configured ArgumentParser.
    """
    parser = _Parser(
        prog="mlrun.py",
        description="Compiler workflow integration tool.",
    )
    parser.add_argument(
        "--workspace",
        metavar="DIR",
        default=None,
        help=(
            "Workspace root directory for build artifacts and run outputs. "
            "Default: value from mlrun.yaml, then ./workspace in CWD."
        ),
    )
    parser.add_argument(
        "--project-config",
        metavar="FILE",
        default=None,
        help=(
            "Path to project config file (default: auto-discover mlrun.yaml "
            "by walking up from CWD)."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    _add_build_subparser(subparsers)
    _add_run_subparser(subparsers)
    _add_report_subparser(subparsers)

    return parser


# ------------------------------------------------------------------
# Subparser builders
# ------------------------------------------------------------------

def _add_build_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
) -> None:
    build_configs = list_configs("build")

    sub = subparsers.add_parser(
        "build",
        help="Build IREE tools from source.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub.add_argument(
        "--build-config",
        metavar=f"{{{','.join(build_configs)},...}}" if build_configs else "NAME",
        default="default",
        choices=build_configs if build_configs else None,
        help=(
            "Name of the build configuration file "
            "(from config/build/ without .yaml extension). "
            f"Available: {build_configs}"
        ),
    )
    sub.add_argument(
        "--targets",
        nargs="+",
        metavar="{iree-compile,iree-run-module,iree-benchmark-module,all}",
        help="List of targets to build.",
    )
    # Git source overrides — applied to the first git_clone step in the config
    sub.add_argument(
        "--git-url",
        metavar="URL",
        help=(
            "Override the git repository URL for the source clone step. "
            "Useful for pointing at a fork or mirror."
        ),
    )
    sub.add_argument(
        "--git-branch",
        metavar="BRANCH",
        help="Override the git branch (or tag) to clone.",
    )
    sub.add_argument(
        "--git-commit",
        metavar="COMMIT",
        help=(
            "Pin to a specific commit SHA after cloning. "
            "The repo is cloned normally then checked out to this commit."
        ),
    )
    sub.add_argument(
        "--no-clone",
        action="store_true",
        help="Skip the git clone step (use the existing source directory).",
    )
    sub.add_argument(
        "--clean",
        action="store_true",
        help="Clean build directory before building.",
    )
    sub.add_argument(
        "--jobs",
        type=int,
        default=4,
        metavar="JOBS",
        help="Number of parallel jobs to use for build (default: 4).",
    )
    sub.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose mode.",
    )


def _add_run_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
) -> None:
    run_configs = list_configs("run")

    sub = subparsers.add_parser(
        "run",
        help="Compile and benchmark ML models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub.add_argument(
        "--run-config",
        metavar=f"{{{','.join(run_configs)},...}}" if run_configs else "NAME",
        default="default",
        choices=run_configs if run_configs else None,
        help=(
            "Name of the run config to apply run options "
            "(from config/run/). "
            f"Available: {run_configs}"
        ),
    )
    sub.add_argument(
        "--source",
        metavar="SOURCE",
        help="Path to the source file to run.",
    )
    sub.add_argument(
        "--targets",
        nargs="+",
        metavar="{model,orion-o6,...}",
        help="List of test cases/models to run.",
    )
    sub.add_argument(
        "--function",
        metavar="FUNCTION",
        help="Function name to compile/benchmark ({function} template variable).",
    )
    sub.add_argument(
        "--target",
        metavar="{model,pixel18,fpga,...}",
        default="model",
        help="Target device to run on (model, pixel18, fpga, etc.).",
    )
    sub.add_argument(
        "--shader-dump",
        metavar="PATH",
        help="Path to reference file to verify output tensors.",
    )
    sub.add_argument(
        "--no-auto-tuning",
        action="store_true",
        help="Disable auto-tuning during run.",
    )
    sub.add_argument(
        "--rf-dump",
        action="store_true",
        help="Dump sector flow information.",
    )
    sub.add_argument(
        "--clean",
        action="store_true",
        help="Clean the run directory before running.",
    )
    sub.add_argument(
        "--clean-data",
        action="store_true",
        help="Clean data only.",
    )
    sub.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose mode.",
    )


def _add_report_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
) -> None:
    run_configs = list_configs("run")
    report_configs = list_configs("report")

    sub = subparsers.add_parser(
        "report",
        help="Generate comparison reports from run results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub.add_argument(
        "--digits-separator",
        metavar="{,|_| }",
        default=",",
        choices=[",", "_", " "],
        help="Override digits separator config setting.",
    )
    sub.add_argument(
        "--run-configs",
        nargs="+",
        metavar=f"{{{','.join(run_configs)},...}}" if run_configs else "NAME",
        help=(
            "List of run configs to compare in report. "
            f"Available: {run_configs}"
        ),
    )
    sub.add_argument(
        "--report-config",
        nargs="+",
        metavar=f"{{{','.join(report_configs)},...}}" if report_configs else "NAME",
        default=["default"],
        help=(
            "Name of the report config (from config/report/). "
            f"Available: {report_configs}"
        ),
    )
    sub.add_argument(
        "--target",
        metavar="{model,pixel18,fpga,...}",
        default="model",
        help="Target device.",
    )
    sub.add_argument(
        "--source",
        metavar="SOURCE",
        help="Path to source file to report.",
    )
    sub.add_argument(
        "--raw-data",
        action="store_true",
        help="Output raw data in addition to relative improvement percentage.",
    )
    sub.add_argument(
        "--out",
        metavar="OUT",
        help="Output file for the report (.md or .csv).",
    )
    sub.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose mode.",
    )


# ------------------------------------------------------------------
# Handlers
# ------------------------------------------------------------------

def _handle_build(args: argparse.Namespace) -> int:
    """Handle the build subcommand.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code.
    """
    from mlrun.build.builder import Builder, BuildError

    verbose: bool = args.verbose
    _configure_logging(verbose)

    project_cfg = _load_project(args)

    try:
        config = load_config("build", args.build_config)
    except FileNotFoundError as exc:
        logger.error("Build config not found: %s", exc)
        return 1

    workspace_dir = _resolve_workspace(args, project_cfg)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    # Build git overrides: CLI flags take priority, then mlrun.yaml sources
    git_overrides: dict[str, Any] = {}
    if args.no_clone:
        git_overrides["skip"] = True
    else:
        # Determine which source name the first git_clone step references
        first_clone_step = next(
            (s for s in config.get("steps", []) if s.get("type") == "git_clone"),
            None,
        )
        source_name: str | None = first_clone_step.get("source_name") if first_clone_step else None
        if source_name:
            src_def = resolve_source(project_cfg, source_name)
            if src_def:
                git_overrides.update({k: v for k, v in src_def.items() if v})
                logger.debug("Loaded source '%s' from project config", source_name)
        # CLI flags always override project config
        if args.git_url:
            git_overrides["url"] = args.git_url
        if args.git_branch:
            git_overrides["branch"] = args.git_branch
        if args.git_commit:
            git_overrides["commit"] = args.git_commit

    jobs: int = args.jobs or project_cfg.get("build", {}).get("jobs", 4)

    builder = Builder(config=config, workspace_dir=workspace_dir, verbose=verbose)
    try:
        builder.build(
            targets=args.targets,
            clean=args.clean,
            jobs=jobs,
            git_overrides=git_overrides,
        )
    except BuildError as exc:
        logger.error("Build failed: %s", exc)
        return 1

    return 0


def _handle_run(args: argparse.Namespace) -> int:
    """Handle the run subcommand.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code.
    """
    from mlrun.run.runner import Runner, RunError

    verbose: bool = args.verbose
    _configure_logging(verbose)

    project_cfg = _load_project(args)

    try:
        config = load_config("run", args.run_config)
    except FileNotFoundError as exc:
        logger.error("Run config not found: %s", exc)
        return 1

    # Merge project-level tool paths into the run config (run config wins)
    proj_tools: dict[str, Any] = project_cfg.get("tools", {})
    if proj_tools:
        merged_tools = {**proj_tools, **config.get("tools", {})}
        config = {**config, "tools": merged_tools}

    workspace = Workspace(_resolve_workspace(args, project_cfg))

    extra_opts: dict[str, Any] = {}
    if args.shader_dump:
        extra_opts["shader_dump"] = args.shader_dump
    if args.no_auto_tuning:
        extra_opts["no_auto_tuning"] = True
    if args.rf_dump:
        extra_opts["rf_dump"] = True

    runner = Runner(config=config, workspace=workspace, verbose=verbose)
    try:
        runner.run(
            function=args.function,
            target_device=args.target,
            source=args.source,
            clean=args.clean,
            clean_data=args.clean_data,
            extra_opts=extra_opts,
        )
    except RunError as exc:
        logger.error("Run failed: %s", exc)
        return 1

    return 0


def _handle_report(args: argparse.Namespace) -> int:
    """Handle the report subcommand.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code.
    """
    from mlrun.analyze.analyzer import Analyzer, AnalyzerError

    verbose: bool = args.verbose
    _configure_logging(verbose)

    project_cfg = _load_project(args)

    # Load the first report config (or 'default')
    report_config_name = args.report_config[0] if args.report_config else "default"
    try:
        report_config = load_config("report", report_config_name)
    except FileNotFoundError as exc:
        logger.error("Report config not found: %s", exc)
        return 1

    run_configs: list[str] = args.run_configs or list_configs("run")
    if len(run_configs) < 2:
        logger.error(
            "Need at least two run configs to compare. "
            "Use --run-configs to specify them."
        )
        return 1

    workspace = Workspace(_resolve_workspace(args, project_cfg))
    analyzer = Analyzer(workspace=workspace, verbose=verbose)

    try:
        text = analyzer.report(
            run_configs=run_configs,
            report_config=report_config,
            target=args.target,
            source=args.source,
            raw_data=args.raw_data,
            out_file=args.out,
            digits_sep=args.digits_separator,
        )
    except AnalyzerError as exc:
        logger.error("Report failed: %s", exc)
        return 1

    print(text)
    return 0


# ------------------------------------------------------------------
# Logging helpers
# ------------------------------------------------------------------

def _configure_logging(verbose: bool) -> None:
    """Configure root logging level.

    Args:
        verbose: If True, use DEBUG level; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> None:
    """Parse arguments and dispatch to the appropriate handler."""
    parser = build_parser()
    if _ARGCOMPLETE_AVAILABLE:
        argcomplete.autocomplete(parser)
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {
        "build": _handle_build,
        "run": _handle_run,
        "report": _handle_report,
    }

    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))
