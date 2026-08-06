import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import dask.array as da
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    from carbonbench_common.config import load_config

    return Path, da, load_config, mo, np, plt, xr


@app.cell
def _(mo):
    mo.md(r"""
    # From CarbonTracker fields to model inputs and targets

    This notebook follows the representative configuration in
    `transport_models/carbontracker_lowres/unet/unet_M/train.py`.

    At each six-hour step, the U-Net receives current CO₂ plus transport and
    forcing fields. It internally predicts the **change** in
    `co2massmix`, then reconstructs the absolute next state:

    ```text
    predicted_delta = network(normalized current state and forcings)
    predicted_co2(t + 6h) = co2(t) + predicted_delta
    ```

    Only selected maps are loaded below. The channel assembly remains a
    lazy dask array.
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
    return (dataset,)


@app.cell
def _():
    target_vars = ["co2massmix"]
    forcing_vars_2d = [
        "blh",
        "cell_area",
        "co2flux_anthro",
        "co2flux_land",
        "co2flux_ocean",
        "orography",
        "tisr",
    ]
    forcing_vars_3d = [
        "airmass",
        "gph_bottom",
        "gph_top",
        "p_bottom",
        "p_top",
        "q",
        "t",
        "u",
        "v",
    ]
    return forcing_vars_2d, forcing_vars_3d, target_vars


@app.cell
def _(forcing_vars_2d, forcing_vars_3d, mo):
    _n_target_channels = 10
    _n_2d_channels = len(forcing_vars_2d)
    _n_3d_channels = 10 * len(forcing_vars_3d)
    _n_input_channels = _n_target_channels + _n_2d_channels + _n_3d_channels

    mo.md(
        f"""
        ## Channel composition

        | Block | Variables | Channels |
        |---|---|---:|
        | Current target state | `co2massmix` × 10 levels | {_n_target_channels} |
        | 2-D forcings | {', '.join(f'`{_v}`' for _v in forcing_vars_2d)} | {_n_2d_channels} |
        | 3-D forcings | {', '.join(f'`{_v}`' for _v in forcing_vars_3d)} × 10 levels | {_n_3d_channels} |
        | **U-Net input** | all blocks | **{_n_input_channels}** |
        | **U-Net output** | `co2massmix` delta × 10 levels | **10** |

        The experiment sets `in_chans=107`, `out_chans=10`,
        `predict_delta=True`, and `dt=21,600` seconds. `airmass` is loaded at
        both current and next times for mass accounting, but it is a forcing,
        not a predicted model output.
        """
    )
    return


@app.cell
def _(dataset, mo):
    time_index = mo.ui.slider(
        start=0,
        stop=dataset.sizes["time"] - 2,
        value=0,
        step=1,
        label="Current time index",
        full_width=True,
    )
    level_index = mo.ui.slider(
        start=0,
        stop=dataset.sizes["level"] - 1,
        value=0,
        step=1,
        label="CO₂ level index",
        full_width=True,
    )
    mo.vstack([time_index, level_index])
    return level_index, time_index


@app.cell
def _(dataset, level_index, mo, np, plt, time_index):
    # Loading two adjacent 32 x 64 maps keeps the read bounded to a small number
    # of Zarr chunks; no other times are computed.
    _pair = (
        dataset["variables_3d"]
        .sel(vari_3d="co2massmix")
        .isel(time=slice(time_index.value, time_index.value + 2), level=level_index.value)
        .load()
    )
    _current = _pair.isel(time=0).values
    _next = _pair.isel(time=1).values
    _delta = _next - _current
    _pressure = float(dataset.level.values[level_index.value])
    _current_time = np.datetime_as_string(_pair.time.values[0], unit="h")
    _next_time = np.datetime_as_string(_pair.time.values[1], unit="h")

    _absolute_min = float(min(_current.min(), _next.min()))
    _absolute_max = float(max(_current.max(), _next.max()))
    _delta_limit = float(max(abs(_delta.min()), abs(_delta.max())))
    if _delta_limit == 0:
        _delta_limit = 1.0

    _figure, _axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True, sharey=True)
    _absolute_mesh = _axes[0].pcolormesh(
        dataset.lon.values,
        dataset.lat.values,
        _current,
        shading="auto",
        cmap="viridis",
        vmin=_absolute_min,
        vmax=_absolute_max,
    )
    _axes[1].pcolormesh(
        dataset.lon.values,
        dataset.lat.values,
        _next,
        shading="auto",
        cmap="viridis",
        vmin=_absolute_min,
        vmax=_absolute_max,
    )
    _delta_mesh = _axes[2].pcolormesh(
        dataset.lon.values,
        dataset.lat.values,
        _delta,
        shading="auto",
        cmap="RdBu_r",
        vmin=-_delta_limit,
        vmax=_delta_limit,
    )
    _axes[0].set_title(f"Current\n{_current_time}")
    _axes[1].set_title(f"Target\n{_next_time}")
    _axes[2].set_title("True six-hour delta\ntarget - current")
    for _axis in _axes:
        _axis.set_xlabel("Longitude (°E)")
    _axes[0].set_ylabel("Latitude (°N)")
    _figure.colorbar(
        _absolute_mesh,
        ax=_axes[:2],
        label="CO₂ mass mixing ratio (10⁻⁶ kg kg⁻¹)",
        shrink=0.82,
    )
    _figure.colorbar(
        _delta_mesh,
        ax=_axes[2],
        label="Six-hour change (10⁻⁶ kg kg⁻¹)",
        shrink=0.82,
    )
    _figure.suptitle(f"`co2massmix` at representative level {_pressure:g} hPa")

    mo.vstack(
        [
            mo.md(
                "The network is trained to produce the delta internally, while "
                "the loss compares the reconstructed absolute prediction with "
                "the next state."
            ),
            _figure,
        ]
    )
    return


@app.cell
def _(
    da,
    dataset,
    forcing_vars_2d,
    forcing_vars_3d,
    mo,
    target_vars,
    time_index,
):
    # Reproduce the configured channel order without loading the array. Each 3-D
    # variable contributes ten consecutive level channels; each 2-D field adds
    # one channel.
    _blocks = []
    _channel_rows = []
    _channel_start = 0

    for _name in target_vars:
        _block = (
            dataset["variables_3d"]
            .sel(vari_3d=_name)
            .isel(time=time_index.value)
            .transpose("level", "lat", "lon")
            .data
        )
        _blocks.append(_block)
        _channel_rows.append(
            f"| {_channel_start}–{_channel_start + 9} | `{_name}` | 10 levels |"
        )
        _channel_start += 10

    for _name in forcing_vars_2d:
        _block = (
            dataset["variables_2d"]
            .sel(vari_2d=_name)
            .isel(time=time_index.value)
            .data[None, :, :]
        )
        _blocks.append(_block)
        _channel_rows.append(f"| {_channel_start} | `{_name}` | 2-D |")
        _channel_start += 1

    for _name in forcing_vars_3d:
        _block = (
            dataset["variables_3d"]
            .sel(vari_3d=_name)
            .isel(time=time_index.value)
            .transpose("level", "lat", "lon")
            .data
        )
        _blocks.append(_block)
        _channel_rows.append(
            f"| {_channel_start}–{_channel_start + 9} | `{_name}` | 10 levels |"
        )
        _channel_start += 10

    _model_input = da.concatenate(_blocks, axis=0)
    _next_target = (
        dataset["variables_3d"]
        .sel(vari_3d="co2massmix")
        .isel(time=time_index.value + 1)
        .transpose("level", "lat", "lon")
        .data
    )
    _rows = "\n".join(_channel_rows)

    mo.md(
        f"""
        ## Lazy model-shaped arrays

        | Array | Shape | Loaded? |
        |---|---|---|
        | Current model input | `{_model_input.shape}` | No — dask-backed |
        | Next CO₂ target | `{_next_target.shape}` | No — dask-backed |

        Channel order:

        | Channel(s) | Variable | Kind |
        |---:|---|---|
        {_rows}

        The actual `CarbonDataset` first stacks `(lat, lon)` into 2,048 cells
        and emits each variable as `[T, 2048, C]`, where `C=10` for 3-D and
        `C=1` for 2-D. After batching and normalization,
        `RegularGridModel.preprocess_inputs()` concatenates and reshapes these
        fields to `[B, 107, 32, 64]`, matching the lazy unbatched shape above.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Where this happens in code

    1. `../neural_transport/neural_transport/datamodule.py`
       - `CarbonDataset` opens packed Zarr and returns current fields,
         `co2massmix_next`, `airmass_next`, and normalization statistics.
       - `CarbonDataModule.setup()` selects `train/`, `val/`, or `test/`.
    2. `../neural_transport/neural_transport/models/regulargrid.py`
       - `preprocess_inputs()` normalizes and concatenates 107 channels.
       - `denormalize_tensor()` turns the network delta into the absolute
         next CO₂ state.
       - the configured scale mass fixer adjusts evaluation predictions to
         satisfy global mass accounting.
    3. `../neural_transport/neural_transport/litmodule.py`
       - `NeuralTransport.forward()` feeds predicted CO₂ back during a
         multi-step rollout while taking future meteorology and fluxes from
         the dataset.
    4. `../neural_transport/neural_transport/training/train.py`
       - creates checkpoints and TensorBoard logs, then runs forecasts,
         scoring, and plots.

    The root-level Zarr downloaded here is enough for these exploratory
    notebooks. Full model training also needs split directories and
    statistics stores; see `notebooks/README.md` for the expected layout.
    """)
    return


if __name__ == "__main__":
    app.run()
