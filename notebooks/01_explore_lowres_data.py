import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    from carbonbench_common.config import load_config

    return Path, load_config, mo, np, plt, xr


@app.cell
def _(mo):
    mo.md(r"""
    # Explore the CarbonTracker LowRes training data

    This notebook opens the Zarr store **lazily** with xarray. The complete
    dataset is about 22 GB, but the plots below load only one map, one
    profile, or a short point time series at a time.

    The store is packed into two arrays:

    - `variables_2d(time, vari_2d, lat, lon)` for surface and grid forcings
    - `variables_3d(time, vari_3d, level, lat, lon)` for atmospheric fields

    Select a variable by name with `.sel(vari_2d=name)` or
    `.sel(vari_3d=name)` before selecting a small slice.
    """)
    return


@app.cell
def _(load_config, mo):
    dataset_path_input = mo.ui.text(
        value=str(load_config().storage.data_root / "carbontracker_latlon5.625_l10_6h.zarr"),
        label="Training Zarr path",
        full_width=True,
    )
    dataset_path_input
    return (dataset_path_input,)


@app.cell
def _(Path, dataset_path_input, mo, xr):
    dataset_path = Path(dataset_path_input.value).expanduser()
    mo.stop(
        not dataset_path.exists(),
        mo.callout(
            f"No Zarr store exists at `{dataset_path}`. Edit the path above.",
            kind="warn",
        ),
    )
    dataset = xr.open_zarr(dataset_path, consolidated=None)
    return dataset, dataset_path


@app.cell
def _():
    variable_info = {
        "blh": ("2-D", "Boundary-layer height", "m"),
        "cell_area": ("2-D", "Grid-cell area", "m²"),
        "co2flux_anthro": ("2-D", "Anthropogenic + fire CO₂ flux", "kg m⁻² s⁻¹"),
        "co2flux_land": ("2-D", "Optimized terrestrial biosphere CO₂ flux", "kg m⁻² s⁻¹"),
        "co2flux_ocean": ("2-D", "Optimized ocean CO₂ flux", "kg m⁻² s⁻¹"),
        "orography": ("2-D", "Surface elevation", "m"),
        "tisr": ("2-D", "Top-of-atmosphere incident solar radiation", "J m⁻²"),
        "airmass": ("3-D", "Air mass in each grid-cell layer", "Pg"),
        "co2massmix": ("3-D", "CO₂ mass mixing ratio", "10⁻⁶ kg kg⁻¹"),
        "gph_bottom": ("3-D", "Geopotential height at layer bottom", "km"),
        "gph_top": ("3-D", "Geopotential height at layer top", "km"),
        "p_bottom": ("3-D", "Pressure at layer bottom", "hPa"),
        "p_top": ("3-D", "Pressure at layer top", "hPa"),
        "q": ("3-D", "Specific humidity", "kg kg⁻¹"),
        "t": ("3-D", "Air temperature", "K"),
        "u": ("3-D", "Eastward wind", "m s⁻¹"),
        "v": ("3-D", "Northward wind", "m s⁻¹"),
    }
    return (variable_info,)


@app.cell
def _(dataset, dataset_path, mo):
    _time_start = str(dataset.time.values[0])
    _time_end = str(dataset.time.values[-1])
    _size_gib = dataset.nbytes / 1024**3
    _chunks_2d = dataset["variables_2d"].encoding.get("chunks")
    _chunks_3d = dataset["variables_3d"].encoding.get("chunks")

    mo.md(
        f"""
        ## Store overview

        | Property | Value |
        |---|---|
        | Path | `{dataset_path}` |
        | Logical array size | **{_size_gib:.1f} GiB** |
        | Time steps | **{dataset.sizes['time']:,}**, six-hourly |
        | Time range | `{_time_start}` to `{_time_end}` |
        | Grid | `{dataset.sizes['lat']} × {dataset.sizes['lon']}` at 5.625° |
        | Vertical layers | `{dataset.sizes['level']}` representative pressure levels |
        | `variables_2d` storage chunk | `{_chunks_2d}` |
        | `variables_3d` storage chunk | `{_chunks_3d}` |

        The two arrays use different time chunk sizes, so inspect their chunks
        separately rather than calling `dataset.chunksizes` on the whole store.
        Opening the store and reading coordinates does not load the data arrays.
        """
    )
    return


@app.cell
def _(mo, variable_info):
    _rows = "\n".join(
        f"| `{_name}` | {_group} | {_meaning} | {_units} |"
        for _name, (_group, _meaning, _units) in variable_info.items()
    )
    mo.md(
        f"""
        ## Variables

        The packing step drops per-variable xarray attributes, so this table is
        based on the preprocessing definitions in
        `../neural_transport/neural_transport/datasets/carbontracker.py`.

        | Name | Group | Meaning | Expected unit |
        |---|---|---|---|
        {_rows}

        `level` contains representative pressure values in hPa, ordered from
        near-surface layers toward the upper atmosphere. `co2massmix` is the
        model target; the other fields provide transport, geometry, flux, and
        radiation context.
        """
    )
    return


@app.cell
def _(dataset, mo, variable_info):
    variable_selector = mo.ui.dropdown(
        options=list(variable_info),
        value="co2massmix",
        label="Variable",
    )
    time_index = mo.ui.slider(
        start=0,
        stop=dataset.sizes["time"] - 1,
        value=0,
        step=1,
        label="Time index",
        full_width=True,
    )
    level_index = mo.ui.slider(
        start=0,
        stop=dataset.sizes["level"] - 1,
        value=0,
        step=1,
        label="Level index (3-D variables)",
        full_width=True,
    )
    mo.vstack([variable_selector, time_index, level_index])
    return level_index, time_index, variable_selector


@app.cell(hide_code=True)
def _(
    dataset,
    level_index,
    mo,
    np,
    plt,
    time_index,
    variable_info,
    variable_selector,
):
    _name = variable_selector.value
    _group, _meaning, _unit = variable_info[_name]
    _timestamp = np.datetime_as_string(dataset.time.values[time_index.value], unit="h")

    if _group == "2-D":
        _field = dataset["variables_2d"].sel(vari_2d=_name).isel(time=time_index.value)
        _level_label = "surface/grid field"
    else:
        _field = (
            dataset["variables_3d"]
            .sel(vari_3d=_name)
            .isel(time=time_index.value, level=level_index.value)
        )
        _pressure = float(dataset.level.values[level_index.value])
        _level_label = f"representative level {_pressure:g} hPa"

    # This is the first data read: one 32 x 64 field only.
    _values = _field.load().values
    _figure, _axis = plt.subplots(figsize=(10, 4.8))
    _mesh = _axis.pcolormesh(
        dataset.lon.values,
        dataset.lat.values,
        _values,
        shading="auto",
        cmap="viridis",
    )
    _figure.colorbar(_mesh, ax=_axis, label=_unit)
    _axis.set(xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)")
    _axis.set_title(f"{_name}: {_meaning}\n{_timestamp}, {_level_label}")
    _figure.tight_layout()

    mo.vstack(
        [
            mo.md(
                f"Loaded slice shape: `{_field.shape}`. The full dataset remains lazy."
            ),
            _figure,
        ]
    )
    return


@app.cell
def _(dataset, mo):
    latitude = mo.ui.slider(
        start=float(dataset.lat.values[0]),
        stop=float(dataset.lat.values[-1]),
        value=float(dataset.lat.values[dataset.sizes["lat"] // 2]),
        step=float(dataset.lat.values[1] - dataset.lat.values[0]),
        label="Latitude (°)",
        full_width=True,
    )
    longitude = mo.ui.slider(
        start=float(dataset.lon.values[0]),
        stop=float(dataset.lon.values[-1]),
        value=float(dataset.lon.values[0]),
        step=float(dataset.lon.values[1] - dataset.lon.values[0]),
        label="Longitude (°E)",
        full_width=True,
    )
    mo.md("## Vertical profile and short point time series")
    mo.hstack([latitude, longitude], widths="equal")
    return latitude, longitude


@app.cell(hide_code=True)
def _(
    dataset,
    latitude,
    level_index,
    longitude,
    np,
    plt,
    time_index,
    variable_info,
    variable_selector,
):
    _name = variable_selector.value
    _group, _meaning, _unit = variable_info[_name]
    _lat = latitude.value
    _lon = longitude.value
    _timestamp = np.datetime_as_string(dataset.time.values[time_index.value], unit="h")

    _figure, (_profile_axis, _series_axis) = plt.subplots(1, 2, figsize=(11, 4.5))

    if _group == "3-D":
        # Ten values at one grid cell and one time.
        _profile = (
            dataset["variables_3d"]
            .sel(vari_3d=_name, lat=_lat, lon=_lon)
            .isel(time=time_index.value)
            .load()
        )
        _profile_axis.plot(_profile.values, dataset.level.values, marker="o")
        _profile_axis.invert_yaxis()
        _profile_axis.set(
            xlabel=f"{_name} ({_unit})",
            ylabel="Representative pressure (hPa)",
            title=f"Vertical profile at {_timestamp}",
        )
        _series_source = dataset["variables_3d"].sel(
            vari_3d=_name,
            lat=_lat,
            lon=_lon,
        ).isel(level=level_index.value)
        _selected_pressure = float(dataset.level.values[level_index.value])
        _series_label = f"{_name} at {_selected_pressure:g} hPa"
    else:
        _profile_axis.text(
            0.5,
            0.5,
            "Select a 3-D variable\nfor a vertical profile",
            ha="center",
            va="center",
            transform=_profile_axis.transAxes,
        )
        _profile_axis.set_axis_off()
        _series_source = dataset["variables_2d"].sel(
            vari_2d=_name,
            lat=_lat,
            lon=_lon,
        )
        _series_label = _name

    # Seven days around the selected index: at most 29 scalar values.
    _start = max(0, time_index.value - 14)
    _stop = min(dataset.sizes["time"], time_index.value + 15)
    _series = _series_source.isel(time=slice(_start, _stop)).load()
    _series_axis.plot(_series.time.values, _series.values, marker=".")
    _series_axis.tick_params(axis="x", rotation=35)
    _series_axis.set(
        xlabel="Time",
        ylabel=_unit,
        title=f"{_series_label}\nlat={_lat:g}°, lon={_lon:g}°E",
    )
    _figure.suptitle(_meaning)
    _figure.tight_layout()
    _figure
    return


@app.cell
def _(mo):
    mo.callout(
        mo.md(
            r"""
            **Memory-safe exploration rule:** select `vari_2d`/`vari_3d`, time,
            level, and location before calling `.load()`, `.compute()`, or
            `.values`. Avoid computing the complete dataset or a global time
            reduction unless you deliberately provision for it.
            """
        ),
        kind="info",
    )
    return


if __name__ == "__main__":
    app.run()
