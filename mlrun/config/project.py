"""Project-level configuration loader (mlrun.yaml)."""
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PROJECT_CONFIG_NAME = "mlrun.yaml"


def find_project_config(start: Path | None = None) -> Path | None:
    """Walk up the directory tree from *start* looking for mlrun.yaml.

    Stops at the filesystem root.  Returns None if not found.

    Args:
        start: Directory to start searching from. Defaults to CWD.

    Returns:
        Path to the first mlrun.yaml found, or None.
    """
    current = (start or Path.cwd()).resolve()
    while True:
        candidate = current / _PROJECT_CONFIG_NAME
        if candidate.is_file():
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def load_project_config(path: Path | None = None) -> dict[str, Any]:
    """Load mlrun.yaml from *path* (or auto-discover it).

    Args:
        path: Explicit path to mlrun.yaml. If None, auto-discover by walking
              up from CWD.

    Returns:
        Parsed config dict, or an empty dict if no file is found.
    """
    if path is None:
        path = find_project_config()
    if path is None or not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    logger.debug("Loaded project config from %s", path)
    return data


def resolve_source(project_cfg: dict[str, Any], source_name: str) -> dict[str, Any]:
    """Look up a named source definition from the project config.

    Args:
        project_cfg: Parsed mlrun.yaml dict.
        source_name: Key under ``sources:`` to look up.

    Returns:
        Source dict with at minimum a ``url`` key, or an empty dict if not
        found.
    """
    return project_cfg.get("sources", {}).get(source_name, {})


def apply_project_defaults(
    project_cfg: dict[str, Any],
    args_dict: dict[str, Any],
    section: str,
) -> dict[str, Any]:
    """Merge project config defaults into an args dict without overriding set values.

    CLI values (non-None) always win.  Project defaults fill in None values.

    Args:
        project_cfg: Parsed mlrun.yaml dict.
        args_dict: Dict of argument names to their current values.
        section: Section key in project config (``'build'``, ``'run'``,
                 ``'report'``).

    Returns:
        Updated args dict with project defaults applied.
    """
    section_cfg: dict[str, Any] = project_cfg.get(section, {})
    result = dict(args_dict)
    for key, default_val in section_cfg.items():
        # Map snake_case config keys to argparse-style keys
        arg_key = key.replace("-", "_")
        if result.get(arg_key) is None:
            result[arg_key] = default_val
    return result
