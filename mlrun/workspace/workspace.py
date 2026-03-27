"""Hierarchical workspace management."""
import json
import logging
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Workspace:
    """Manages a hierarchical workspace: base_dir/target/run_config/test_case.

    Each run directory contains:
        logs/    - command log files
        outputs/ - tool output files
        run_meta.json - run metadata
    """

    def __init__(self, base_dir: Path | str) -> None:
        """Initialise workspace.

        Args:
            base_dir: Root directory for all workspace data.
        """
        self.base_dir = Path(base_dir).resolve()

    def run_dir(
        self,
        target: str,
        run_config: str,
        test_case: str,
    ) -> Path:
        """Return the path for a specific run.

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.

        Returns:
            Path to the run directory.
        """
        return self.base_dir / "run" / target / run_config / test_case

    def create_run(
        self,
        target: str,
        run_config: str,
        test_case: str,
    ) -> Path:
        """Create the directory structure for a run.

        Creates:
            <base_dir>/<target>/<run_config>/<test_case>/logs/
            <base_dir>/<target>/<run_config>/<test_case>/outputs/

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.

        Returns:
            Path to the run directory.
        """
        run_path = self.run_dir(target, run_config, test_case)
        (run_path / "logs").mkdir(parents=True, exist_ok=True)
        (run_path / "outputs").mkdir(parents=True, exist_ok=True)
        logger.debug("Created run directory: %s", run_path)
        return run_path

    def save_metadata(
        self,
        target: str,
        run_config: str,
        test_case: str,
        metadata: dict[str, Any],
    ) -> None:
        """Save run metadata to run_meta.json.

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.
            metadata: Dict of metadata to persist.
        """
        run_path = self.run_dir(target, run_config, test_case)
        run_path.mkdir(parents=True, exist_ok=True)
        meta_path = run_path / "run_meta.json"
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
        logger.debug("Saved metadata: %s", meta_path)

    def load_metadata(
        self,
        target: str,
        run_config: str,
        test_case: str,
    ) -> dict[str, Any]:
        """Load run metadata from run_meta.json.

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.

        Returns:
            Metadata dict. Empty dict if not found.
        """
        meta_path = self.run_dir(target, run_config, test_case) / "run_meta.json"
        if not meta_path.exists():
            logger.debug("No metadata found at: %s", meta_path)
            return {}
        with meta_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data  # type: ignore[return-value]

    def list_runs(
        self,
        target: str | None = None,
        run_config: str | None = None,
    ) -> list[dict[str, Any]]:
        """Glob for all run_meta.json files and return run info.

        Each returned dict is the metadata with three extra keys added:
            _target, _run_config, _test_case

        Args:
            target: If given, only include runs for this target.
            run_config: If given, only include runs with this run config.
                Only used when target is also provided.

        Returns:
            List of metadata dicts.
        """
        if target is not None and run_config is not None:
            pattern = f"run/{target}/{run_config}/*/run_meta.json"
        elif target is not None:
            pattern = f"run/{target}/*/*/run_meta.json"
        else:
            pattern = "run/*/*/*/run_meta.json"

        runs: list[dict[str, Any]] = []
        for meta_path in sorted(self.base_dir.glob(pattern)):
            # base_dir/run/target/run_config/test_case/run_meta.json
            parts = meta_path.relative_to(self.base_dir).parts
            if len(parts) != 5:
                continue
            _, t, rc, tc, _ = parts
            try:
                with meta_path.open("r", encoding="utf-8") as fh:
                    data: dict[str, Any] = json.load(fh)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not load metadata %s: %s", meta_path, exc)
                data = {}
            data["_target"] = t
            data["_run_config"] = rc
            data["_test_case"] = tc
            runs.append(data)

        return runs

    def clean_run(
        self,
        target: str,
        run_config: str,
        test_case: str,
    ) -> None:
        """Remove the run directory entirely.

        Args:
            target: Target device name.
            run_config: Run configuration name.
            test_case: Test case name.
        """
        run_path = self.run_dir(target, run_config, test_case)
        if run_path.exists():
            shutil.rmtree(run_path)
            logger.debug("Cleaned run directory: %s", run_path)
        else:
            logger.debug("Run directory does not exist, skipping clean: %s", run_path)
