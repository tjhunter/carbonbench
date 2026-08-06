"""Source-agnostic, validated CarbonBench configuration models."""

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Resolved local storage locations used by CarbonBench.

    Every path is absolute and normalized before this object is constructed.
    The model deliberately has no knowledge of TOML, environment variables, or
    command-line arguments.
    """

    workspace_root: Path
    data_root: Path
    runs_root: Path
    cache_root: Path

    def __post_init__(self) -> None:
        """Enforce invariants for direct construction as well as loaded values."""
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, Path):
                message = f"{field.name} must be a pathlib.Path, got {type(value).__name__}"
                raise TypeError(message)
            if not value.is_absolute():
                message = f"{field.name} must be absolute, got {value}"
                raise ValueError(message)


@dataclass(frozen=True, slots=True)
class CarbonBenchConfig:
    """Complete, validated CarbonBench configuration."""

    storage: StorageConfig

    def __post_init__(self) -> None:
        """Reject invalid nested configuration objects."""
        if not isinstance(self.storage, StorageConfig):
            message = f"storage must be a StorageConfig, got {type(self.storage).__name__}"
            raise TypeError(message)
