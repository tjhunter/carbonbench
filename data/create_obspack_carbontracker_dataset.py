"""Collocate a prepared CarbonTracker test dataset with ObsPack observations."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import xarray as xr
from carbonbench_common.config import load_config
from dask.diagnostics.progress import ProgressBar

LOGGER = logging.getLogger(__name__)


def _resolve_existing_path(explicit_path: str | None, candidates: list[Path], description: str) -> Path:
    """Resolve an explicit path or the first existing default candidate."""
    if explicit_path is not None:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"{description} does not exist: {path}")
        return path

    for candidate in candidates:
        path = candidate.expanduser().resolve()
        if path.exists():
            return path

    formatted_candidates = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        f"Could not find {description}. Checked:\n{formatted_candidates}\n"
        "Pass its path explicitly to override these locations."
    )


def _load_carbontracker(path: Path) -> xr.Dataset:
    """Load the fields needed to match CarbonTracker to station observations."""
    LOGGER.info("Opening CarbonTracker test store: %s", path)
    packed = xr.open_zarr(path)
    try:
        required = {"variables_2d", "variables_3d"}
        missing = required.difference(packed.data_vars)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"CarbonTracker store is missing packed variables: {names}")

        unpacked = xr.merge(
            [
                packed.variables_2d.to_dataset("vari_2d"),
                packed.variables_3d.to_dataset("vari_3d"),
            ]
        )
        fields = ["co2massmix", "gph_bottom", "gph_top"]
        missing = set(fields).difference(unpacked.data_vars)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"CarbonTracker store is missing required fields: {names}")

        selected = xr.Dataset({name: unpacked[name] for name in fields})
        LOGGER.info("Loading CarbonTracker fields into memory: %s", ", ".join(fields))
        with ProgressBar():
            return selected.compute()
    finally:
        packed.close()


def _load_obspack(path: Path, carbontracker_time: xr.DataArray) -> xr.Dataset:
    """Load ObsPack observations on the CarbonTracker test timestamps."""
    LOGGER.info("Opening ObsPack store: %s", path)
    source = xr.open_zarr(path)
    try:
        required = {"lat", "lon", "height", "co2molemix", "filename"}
        missing = required.difference(source.data_vars)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"ObsPack store is missing required fields: {names}")

        with ProgressBar():
            observations = source.sel(time=carbontracker_time, method="nearest").compute()
    finally:
        source.close()

    for name in ("lat", "lon", "height"):
        observations[name] = observations[name].interpolate_na(
            dim="time",
            method="nearest",
            fill_value="extrapolate",
        )

    # NumPy 2 uses a native string dtype that cannot be outer-filled with NaN
    # when station availability changes between timestamps. Object strings retain
    # the historical xarray behavior used by the upstream collocation routine.
    observations["filename"] = observations["filename"].astype(object)
    return observations


def _extract_obspack_locations(dataset: xr.Dataset, observations: xr.Dataset) -> xr.Dataset:
    """Extract one timestamp using the repository's lat/lon collocation algorithm."""
    observations_at_time = observations.sel(time=dataset.time, method="nearest").dropna(
        "cell",
        how="all",
        subset=["lat", "lon", "height"],
    )
    dataset_at_locations = dataset.sel(
        lat=observations_at_time["lat"],
        lon=observations_at_time["lon"],
        method="nearest",
    )

    height_index = (
        (observations_at_time["height"] >= dataset_at_locations["gph_bottom"] * 1000)
        & (observations_at_time["height"] <= dataset_at_locations["gph_top"] * 1000)
    ).argmax("level")
    height_index = height_index.assign_coords(height=("cell", height_index.values)).compute()
    dataset_at_cells = dataset_at_locations.isel(level=height_index)

    observation_fields = observations_at_time.rename(
        {name: f"obs_{name}" for name in observations_at_time.data_vars}
    )
    return xr.merge(
        [
            dataset_at_cells.drop_vars(["level", "lat", "lon"]),
            observation_fields,
        ],
        compat="no_conflicts",
    )


def collocate_carbontracker_obspack(
    carbontracker_path: Path,
    obspack_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write CarbonTracker values at each ObsPack station location and altitude."""
    carbontracker_path = carbontracker_path.expanduser().resolve()
    obspack_path = obspack_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Pass --overwrite to replace it.")

    carbontracker = _load_carbontracker(carbontracker_path)
    observations = _load_obspack(obspack_path, carbontracker.time)

    LOGGER.info(
        "Collocating %d timestamps and %d ObsPack cells",
        carbontracker.sizes["time"],
        observations.sizes["cell"],
    )
    collocated_times = []
    for index in range(carbontracker.sizes["time"]):
        if index % 100 == 0 or index + 1 == carbontracker.sizes["time"]:
            LOGGER.info("Collocating timestamp %d/%d", index + 1, carbontracker.sizes["time"])
        collocated_times.append(
            _extract_obspack_locations(
                carbontracker.isel(time=index),
                observations,
            )
        )

    with ProgressBar():
        collocated = (
            xr.concat(
                collocated_times,
                dim="time",
                join="outer",
                coords="different",
                compat="equals",
            )
            .compute()
            .drop_encoding()
            .chunk({"time": -1, "cell": 100})
        )

    collocated.attrs.update(
        {
            "carbontracker_source": str(carbontracker_path),
            "obspack_source": str(obspack_path),
            "collocation_method": "nearest horizontal grid cell and enclosing geopotential-height layer",
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.partial")
    if temporary_path.exists():
        LOGGER.warning("Removing stale temporary output: %s", temporary_path)
        shutil.rmtree(temporary_path)

    LOGGER.info("Writing temporary collocated store: %s", temporary_path)
    try:
        with ProgressBar():
            collocated.to_zarr(temporary_path, mode="w", zarr_format=2)

        if output_path.exists():
            shutil.rmtree(output_path)
        temporary_path.replace(output_path)
    except BaseException:
        LOGGER.error("Collocation failed; partial output remains at %s", temporary_path)
        raise

    written = xr.open_zarr(output_path)
    try:
        required = {"co2massmix", "obs_co2molemix", "obs_filename"}
        missing = required.difference(written.data_vars)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"Written output is missing required fields: {names}")
        LOGGER.info("Created %s", output_path)
        LOGGER.info("Output dimensions: %s", dict(written.sizes))
    finally:
        written.close()

    return output_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    config = load_config()
    data_root = config.storage.data_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=data_root,
        help="Root containing downloaded CarbonTracker and prepared ObsPack data",
    )
    parser.add_argument(
        "--carbontracker-path",
        type=str,
        default=None,
        help="Explicit CarbonTracker test Zarr; otherwise detected beneath --data-root",
    )
    parser.add_argument(
        "--obspack-path",
        type=str,
        default=None,
        help="Explicit prepared ObsPack Zarr; otherwise detected beneath --data-root",
    )
    parser.add_argument("--output-path", type=Path, default=None, help="Output Zarr; defaults beside the test store")
    parser.add_argument("--gridname", default="latlon5.625")
    parser.add_argument("--vertical-levels", default="l10")
    parser.add_argument("--freq", default="6h")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Resolve input paths and create the collocated evaluation dataset."""
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    data_root = args.data_root.expanduser().resolve()
    dataset_name = f"carbontracker_{args.gridname}_{args.vertical_levels}_{args.freq}.zarr"
    observation_name = f"obs_carbontracker_{args.gridname}_{args.vertical_levels}_{args.freq}.zarr"

    carbontracker_path = _resolve_existing_path(
        args.carbontracker_path,
        [
            data_root / "Carbontracker" / "test" / dataset_name,
            data_root / "data" / "test" / dataset_name,
        ],
        "CarbonTracker test store",
    )
    obspack_path = _resolve_existing_path(
        args.obspack_path,
        [data_root / "Obspack" / f"obspack_{args.freq}.zarr"],
        "prepared ObsPack store",
    )
    output_path = args.output_path or carbontracker_path.parent / observation_name

    LOGGER.info("CarbonTracker input: %s", carbontracker_path)
    LOGGER.info("ObsPack input: %s", obspack_path)
    LOGGER.info("Collocated output: %s", output_path)

    collocate_carbontracker_obspack(
        carbontracker_path,
        obspack_path,
        output_path,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
