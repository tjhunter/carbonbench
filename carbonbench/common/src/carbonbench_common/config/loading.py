"""Load and assemble CarbonBench configuration from external sources."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict, cast

from carbonbench_common.config.model import CarbonBenchConfig, StorageConfig

DEFAULT_LOCAL_CONFIG_FILENAME = "carbonbench.toml"
CONFIG_PATH_ENVIRONMENT_VARIABLE = "CARBONBENCH_CONFIG"

_ENVIRONMENT_KEYS = {
    "CARBONBENCH_WORKSPACE_ROOT": "workspace_root",
    "CARBONBENCH_DATA_ROOT": "data_root",
    "CARBONBENCH_RUNS_ROOT": "runs_root",
    "CARBONBENCH_CACHE_ROOT": "cache_root",
}
_STORAGE_KEYS = frozenset(_ENVIRONMENT_KEYS.values())

PathInput = str | Path
OverrideMapping = Mapping[str, object]


class StorageOverrides(TypedDict, total=False):
    """Potentially incomplete storage values read from one source."""

    workspace_root: PathInput
    data_root: PathInput
    runs_root: PathInput
    cache_root: PathInput


class ConfigError(ValueError):
    """Raised when CarbonBench configuration cannot be loaded or validated."""


def read_toml_config(path: PathInput) -> StorageOverrides:
    """Read storage overrides from a TOML configuration file.

    Relative storage paths in TOML are interpreted relative to the TOML file,
    not relative to the process working directory.
    """
    config_path = _normalize_config_file_path(path)
    if not config_path.is_file():
        message = f"CarbonBench configuration file does not exist: {config_path}"
        raise ConfigError(message)

    try:
        with config_path.open("rb") as file_handle:
            document = tomllib.load(file_handle)
    except tomllib.TOMLDecodeError as error:
        message = f"Invalid TOML in CarbonBench configuration file {config_path}: {error}"
        raise ConfigError(message) from error
    except OSError as error:
        message = f"Could not read CarbonBench configuration file {config_path}: {error}"
        raise ConfigError(message) from error

    unknown_sections = set(document) - {"storage"}
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        message = f"Unknown top-level CarbonBench configuration section(s): {names}"
        raise ConfigError(message)

    storage_values = document.get("storage", {})
    if not isinstance(storage_values, dict):
        message = f"The [storage] section in {config_path} must be a TOML table"
        raise ConfigError(message)

    validated = _validate_overrides(
        storage_values,
        source=f"TOML file {config_path}",
        relative_to=config_path.parent,
    )
    return cast("StorageOverrides", validated)


def read_environment(environ: Mapping[str, str] | None = None) -> StorageOverrides:
    """Read storage overrides from CarbonBench environment variables."""
    environment = os.environ if environ is None else environ
    values: dict[str, PathInput] = {}

    for environment_key, storage_key in _ENVIRONMENT_KEYS.items():
        if environment_key not in environment:
            continue
        value = environment[environment_key]
        if not value.strip():
            message = f"Environment variable {environment_key} must not be empty"
            raise ConfigError(message)
        values[storage_key] = value

    return cast("StorageOverrides", values)


def assemble_config(
    *,
    file_values: OverrideMapping | None = None,
    environment_values: OverrideMapping | None = None,
    cli_values: OverrideMapping | None = None,
) -> CarbonBenchConfig:
    """Merge, normalize, validate, and construct CarbonBench configuration.

    Values later in the precedence order replace earlier values:
    configuration file, environment, then command-line overrides.
    """
    merged: dict[str, PathInput] = {}

    for source_name, source_values in (
        ("configuration file", file_values),
        ("environment", environment_values),
        ("command line", cli_values),
    ):
        if source_values is None:
            continue
        merged.update(_validate_overrides(source_values, source=source_name))

    workspace_value = merged.get("workspace_root")
    if workspace_value is None:
        message = (
            "workspace_root is required; set it in [storage] in carbonbench.toml, "
            "set CARBONBENCH_WORKSPACE_ROOT, or pass a command-line override"
        )
        raise ConfigError(message)

    workspace_root = _normalize_storage_path(workspace_value, name="workspace_root")
    data_root = _normalize_storage_path(
        merged.get("data_root", workspace_root),
        name="data_root",
    )
    runs_root = _normalize_storage_path(
        merged.get("runs_root", workspace_root / "runs"),
        name="runs_root",
    )
    cache_root = _normalize_storage_path(
        merged.get("cache_root", workspace_root / "cache"),
        name="cache_root",
    )

    return CarbonBenchConfig(
        storage=StorageConfig(
            workspace_root=workspace_root,
            data_root=data_root,
            runs_root=runs_root,
            cache_root=cache_root,
        )
    )


def load_config(
    *,
    config_path: PathInput | None = None,
    environ: Mapping[str, str] | None = None,
    cli_overrides: OverrideMapping | None = None,
) -> CarbonBenchConfig:
    """Load CarbonBench configuration from TOML, environment, and CLI values.

    The TOML path is selected in this order:

    1. ``config_path`` passed explicitly;
    2. ``CARBONBENCH_CONFIG``;
    3. the nearest ``carbonbench.toml`` from the working directory upward.

    Storage values use the precedence TOML < environment < CLI. Loading has no
    filesystem side effects beyond reading the selected TOML file.
    """
    environment = os.environ if environ is None else environ
    selected_config_path = _select_config_path(config_path, environment)
    file_values: StorageOverrides = {}
    if selected_config_path is not None:
        file_values = read_toml_config(selected_config_path)

    return assemble_config(
        file_values=file_values,
        environment_values=read_environment(environment),
        cli_values=cli_overrides,
    )


def _select_config_path(
    explicit_path: PathInput | None,
    environ: Mapping[str, str],
) -> Path | None:
    if explicit_path is not None:
        return _normalize_config_file_path(explicit_path)

    environment_path = environ.get(CONFIG_PATH_ENVIRONMENT_VARIABLE)
    if environment_path is not None:
        if not environment_path.strip():
            message = f"Environment variable {CONFIG_PATH_ENVIRONMENT_VARIABLE} must not be empty"
            raise ConfigError(message)
        return _normalize_config_file_path(environment_path)

    return _find_default_config_path()


def _find_default_config_path() -> Path | None:
    working_directory = Path.cwd()
    for directory in (working_directory, *working_directory.parents):
        config_path = directory / DEFAULT_LOCAL_CONFIG_FILENAME
        if config_path.is_file():
            return config_path
    return None


def _validate_overrides(
    values: Mapping[str, object],
    *,
    source: str,
    relative_to: Path | None = None,
) -> dict[str, PathInput]:
    unknown_keys = set(values) - _STORAGE_KEYS
    if unknown_keys:
        names = ", ".join(sorted(unknown_keys))
        message = f"Unknown storage configuration key(s) from {source}: {names}"
        raise ConfigError(message)

    validated: dict[str, PathInput] = {}
    for key, value in values.items():
        if value is None:
            continue
        if not isinstance(value, (str, Path)):
            message = f"Storage configuration value {key} from {source} must be a path string"
            raise ConfigError(message)
        if isinstance(value, str) and not value.strip():
            message = f"Storage configuration value {key} from {source} must not be empty"
            raise ConfigError(message)

        if relative_to is not None:
            path_value = Path(value).expanduser()
            if not path_value.is_absolute():
                path_value = relative_to / path_value
            validated[key] = path_value
        else:
            validated[key] = value

    return validated


def _normalize_storage_path(value: PathInput, *, name: str) -> Path:
    try:
        return Path(value).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        message = f"Invalid {name}: {value!r}"
        raise ConfigError(message) from error


def _normalize_config_file_path(value: PathInput) -> Path:
    if isinstance(value, str) and not value.strip():
        raise ConfigError("Configuration file path must not be empty")
    return _normalize_storage_path(value, name="configuration file path")
