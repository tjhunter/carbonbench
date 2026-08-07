"""Tests for source-independent CarbonBench configuration loading."""

import tempfile
import unittest
from collections.abc import Callable
from contextlib import chdir
from dataclasses import FrozenInstanceError
from pathlib import Path

from carbonbench_common.config import (
    CarbonBenchConfig,
    CarbonTrackerPaths,
    ConfigError,
    StorageConfig,
    assemble_config,
    experiment_run_dir,
    load_config,
    read_toml_config,
)


def _capture_config_error(callback: Callable[[], object]) -> ConfigError:
    """Run a callback and return its expected configuration error."""
    try:
        callback()
    except ConfigError as error:
        return error
    raise AssertionError("Expected a ConfigError")


class ConfigAssemblyTests(unittest.TestCase):
    """Verify precedence, derivation, validation, and immutability."""

    def test_single_workspace_root_derives_storage_paths(self) -> None:
        """A workspace alone derives concrete data, run, and cache roots."""
        workspace = Path("/example/carbonbench").resolve(strict=False)
        config = assemble_config(cli_values={"workspace_root": workspace})

        assert config == CarbonBenchConfig(
            storage=StorageConfig(
                workspace_root=workspace,
                data_root=workspace,
                runs_root=workspace / "runs",
                cache_root=workspace / "cache",
            )
        )

    def test_precedence_is_file_then_environment_then_cli(self) -> None:
        """Later configuration sources override earlier ones by field."""
        config = assemble_config(
            file_values={
                "workspace_root": "/from-file",
                "runs_root": "/file-runs",
                "cache_root": "/file-cache",
            },
            environment_values={
                "workspace_root": "/from-environment",
                "runs_root": "/environment-runs",
            },
            cli_values={"workspace_root": "/from-cli"},
        )

        assert config.storage.workspace_root == Path("/from-cli")
        assert config.storage.data_root == Path("/from-cli")
        assert config.storage.runs_root == Path("/environment-runs")
        assert config.storage.cache_root == Path("/file-cache")

    def test_toml_relative_paths_are_relative_to_config_file(self) -> None:
        """Relative TOML values use the configuration file directory."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = directory / "config.toml"
            config_path.write_text(
                '[storage]\nworkspace_root = "workspace"\nruns_root = "outputs"\n',
                encoding="utf-8",
            )

            values = read_toml_config(config_path)
            config = assemble_config(file_values=values)

            assert config.storage.workspace_root == directory / "workspace"
            assert config.storage.data_root == directory / "workspace"
            assert config.storage.runs_root == directory / "outputs"

    def test_load_config_finds_project_config_from_subdirectory(self) -> None:
        """The public loader finds carbonbench.toml in a project parent."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_directory = Path(temporary_directory)
            (project_directory / "carbonbench.toml").write_text(
                '[storage]\nworkspace_root = "workspace"\n',
                encoding="utf-8",
            )
            nested_directory = project_directory / "data"
            nested_directory.mkdir()

            with chdir(nested_directory):
                config = load_config(environ={})

            assert config.storage.workspace_root == project_directory / "workspace"

    def test_load_config_applies_environment_over_toml(self) -> None:
        """The public loader applies environment values after TOML values."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = directory / "config.toml"
            config_path.write_text(
                '[storage]\nworkspace_root = "/from-file"\n',
                encoding="utf-8",
            )

            config = load_config(
                environ={
                    "CARBONBENCH_CONFIG": str(config_path),
                    "CARBONBENCH_WORKSPACE_ROOT": "/from-environment",
                }
            )

            assert config.storage.workspace_root == Path("/from-environment")

    def test_missing_workspace_root_is_rejected(self) -> None:
        """Assembly rejects sources that do not define a workspace root."""
        error = _capture_config_error(assemble_config)

        assert "workspace_root is required" in str(error)

    def test_unknown_key_is_rejected(self) -> None:
        """Assembly rejects misspelled or unsupported override keys."""
        error = _capture_config_error(
            lambda: assemble_config(
                cli_values={
                    "workspace_root": "/example/carbonbench",
                    "unknown_root": "/example/unknown",
                }
            )
        )

        assert "unknown_root" in str(error)

    def test_carbontracker_paths_derive_canonical_stores(self) -> None:
        """Dataset paths are derived consistently from the configured data root."""
        config = assemble_config(
            cli_values={
                "workspace_root": "/example/carbonbench",
                "data_root": "/example/data",
            }
        )
        paths = CarbonTrackerPaths.from_config(config)

        assert paths.root == Path("/example/data/Carbontracker")
        assert paths.statistics(grid="latlon5.625", vertical_levels="l10", frequency="6h") == Path(
            "/example/data/Carbontracker/train/carbontracker_latlon5.625_l10_6h_stats.zarr"
        )
        assert paths.observations(grid="latlon5.625", vertical_levels="l10", frequency="6h") == Path(
            "/example/data/Carbontracker/test/obs_carbontracker_latlon5.625_l10_6h.zarr"
        )

    def test_experiment_run_dir_preserves_source_hierarchy(self) -> None:
        """Experiment outputs preserve their source hierarchy under runs_root."""
        config = assemble_config(
            cli_values={
                "workspace_root": "/example/carbonbench",
                "runs_root": "/example/runs",
            }
        )

        run_dir = experiment_run_dir(
            config,
            "/checkout/transport_models/carbontracker_lowres/unet/unet_M/train.py",
        )

        assert run_dir == Path("/example/runs/transport_models/carbontracker_lowres/unet/unet_M")

    def test_loaded_config_is_frozen(self) -> None:
        """Loaded configuration cannot be mutated after validation."""
        config = assemble_config(cli_values={"workspace_root": "/example/carbonbench"})

        try:
            config.storage.runs_root = Path("/another-directory")  # type: ignore[misc]
        except FrozenInstanceError:
            pass
        else:
            raise AssertionError("StorageConfig is mutable")


if __name__ == "__main__":
    unittest.main()
