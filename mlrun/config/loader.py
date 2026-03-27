"""YAML configuration loading utilities."""
import logging
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyYAML is required. Install with: pip install pyyaml"
    ) from exc

logger = logging.getLogger(__name__)

# Config root is three levels up from this file: mlrun/config/loader.py -> config/
_CONFIG_ROOT = Path(__file__).parent.parent.parent / "config"

_VALID_KINDS = ("build", "run", "report")


def _kind_dir(kind: str) -> Path:
    """Return the config directory for the given kind.

    Args:
        kind: One of 'build', 'run', or 'report'.

    Returns:
        Path to the config subdirectory.

    Raises:
        ValueError: If kind is not recognised.
    """
    if kind not in _VALID_KINDS:
        raise ValueError(
            f"Unknown config kind {kind!r}. Must be one of: {_VALID_KINDS}"
        )
    return _CONFIG_ROOT / kind


def list_configs(kind: str) -> list[str]:
    """Scan config/<kind>/ and return sorted YAML stem names.

    Args:
        kind: One of 'build', 'run', or 'report'.

    Returns:
        Sorted list of config names (filename stems without .yaml).
    """
    config_dir = _kind_dir(kind)
    if not config_dir.is_dir():
        logger.warning("Config directory does not exist: %s", config_dir)
        return []

    names = sorted(p.stem for p in config_dir.glob("*.yaml"))
    logger.debug("Found %d %s configs: %s", len(names), kind, names)
    return names


def load_config(kind: str, name: str) -> dict[str, Any]:
    """Load a YAML config by kind and name.

    Args:
        kind: One of 'build', 'run', or 'report'.
        name: Config stem name (without .yaml extension).

    Returns:
        Parsed config as a dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = _kind_dir(kind) / f"{name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}"
        )
    return load_config_file(config_path)


def load_config_file(path: Path | str) -> dict[str, Any]:
    """Load a YAML config from an explicit file path.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed config as a dict.

    Raises:
        FileNotFoundError: If the file does not exist.
        yaml.YAMLError: If the file cannot be parsed.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.debug("Loading config: %s", config_path)
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping at the top level, got {type(data).__name__}: {config_path}"
        )

    return data
