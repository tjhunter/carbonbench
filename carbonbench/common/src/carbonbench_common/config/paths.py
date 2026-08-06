"""Deterministic paths derived from validated CarbonBench configuration."""

from dataclasses import dataclass
from pathlib import Path

from carbonbench_common.config.model import CarbonBenchConfig

_DATASET_SPLITS = frozenset({"train", "val", "test"})
_EXPERIMENT_SOURCE_ROOTS = frozenset({"transport_models", "data_assimilation"})


@dataclass(frozen=True, slots=True)
class CarbonTrackerPaths:
    """Canonical paths for prepared CarbonTracker datasets."""

    root: Path

    def __post_init__(self) -> None:
        """Require an absolute prepared-dataset root."""
        if not isinstance(self.root, Path):
            message = f"root must be a pathlib.Path, got {type(self.root).__name__}"
            raise TypeError(message)
        if not self.root.is_absolute():
            message = f"root must be absolute, got {self.root}"
            raise ValueError(message)

    @classmethod
    def from_config(cls, config: CarbonBenchConfig) -> "CarbonTrackerPaths":
        """Construct paths from the configured prepared-data root."""
        return cls(root=config.storage.data_root / "Carbontracker")

    @property
    def train_root(self) -> Path:
        """Return the training-split directory."""
        return self.root / "train"

    @property
    def validation_root(self) -> Path:
        """Return the validation-split directory."""
        return self.root / "val"

    @property
    def test_root(self) -> Path:
        """Return the test-split directory."""
        return self.root / "test"

    def dataset(
        self,
        split: str,
        *,
        grid: str,
        vertical_levels: str,
        frequency: str,
    ) -> Path:
        """Return a prepared CarbonTracker dataset store."""
        return self._split_root(split) / f"carbontracker_{grid}_{vertical_levels}_{frequency}.zarr"

    def statistics(self, *, grid: str, vertical_levels: str, frequency: str) -> Path:
        """Return the training-statistics store."""
        return self.train_root / f"carbontracker_{grid}_{vertical_levels}_{frequency}_stats.zarr"

    def observations(self, *, grid: str, vertical_levels: str, frequency: str) -> Path:
        """Return the prepared observation-comparison store."""
        return self.test_root / f"obs_carbontracker_{grid}_{vertical_levels}_{frequency}.zarr"

    def _split_root(self, split: str) -> Path:
        if split not in _DATASET_SPLITS:
            expected = ", ".join(sorted(_DATASET_SPLITS))
            message = f"Unknown CarbonTracker split {split!r}; expected one of: {expected}"
            raise ValueError(message)
        return self.root / split


def experiment_run_dir(config: CarbonBenchConfig, script_file: str | Path) -> Path:
    """Map an experiment script directory into the configured runs root.

    The source hierarchy beginning at ``transport_models`` or
    ``data_assimilation`` is preserved beneath ``runs_root``.
    """
    script_parent = Path(script_file).resolve(strict=False).parent
    for index, part in enumerate(script_parent.parts):
        if part in _EXPERIMENT_SOURCE_ROOTS:
            relative_experiment_path = Path(*script_parent.parts[index:])
            return config.storage.runs_root / relative_experiment_path

    expected = ", ".join(sorted(_EXPERIMENT_SOURCE_ROOTS))
    message = f"Experiment script {script_file!s} is not below one of: {expected}"
    raise ValueError(message)
