import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")

with app.setup:
    from collections import defaultdict

    import marimo as mo
    import matplotlib.pyplot as plt
    import torch
    import xarray as xr
    from carbonbench_common.compute import resolve_compute_target
    from carbonbench_common.config import CarbonTrackerPaths, load_config
    from neural_transport.litmodule import NeuralTransport
    from neural_transport.training.train import load_dataset

    PLOT_CMAP = "inferno"
    DIFFERENCE_CMAP = "RdBu_r"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Evaluating SwinTransformer on CarbonBench

    This tutorial loads a trained SwinTransformer, predicts the next atmospheric
    CO₂ state, compares it with the target, and generates a short rollout.

    Data and checkpoint paths come from the local `carbonbench.toml`. Both are
    read from `storage.data_root` using the directory layout downloaded from
    Hugging Face.
    """)
    return


@app.cell
def _():
    config = load_config()
    # Using the post-processed root from hugging face
    # TODO: it should be the default one from the config
    carbontracker_paths = CarbonTrackerPaths(root=config.storage.data_root / "data")

    grid = "latlon5.625"
    vertical_levels = "l10"
    frequency = "6h"

    test_dataset_path = carbontracker_paths.dataset(
        "test",
        grid=grid,
        vertical_levels=vertical_levels,
        frequency=frequency,
    )
    checkpoint_path = config.storage.data_root / "weights" / "carbontracker_lowres" / "swintransformer.ckpt"
    compute_target = resolve_compute_target(cuda_devices=1)
    device = torch.device(compute_target.inference_device)
    return (
        carbontracker_paths,
        compute_target,
        checkpoint_path,
        config,
        device,
        frequency,
        grid,
        test_dataset_path,
        vertical_levels,
    )


@app.cell
def _(checkpoint_path, compute_target, config, device, test_dataset_path):
    _missing_paths = [_path for _path in (test_dataset_path, checkpoint_path) if not _path.exists()]
    _missing_items = "\n".join(f"- `{_path}`" for _path in _missing_paths)
    mo.stop(
        bool(_missing_paths),
        mo.callout(
            mo.md(
                f"""
                The tutorial cannot run until these configured artifacts exist:

                {_missing_items}

                Update `data_root` in `carbonbench.toml`, download the released
                artifacts, or create them at the paths above.
                """
            ),
            kind="warn",
        ),
    )

    artifacts_ready = True
    mo.md(
        f"""
        ## Resolved configuration

        | Resource | Path |
        |---|---|
        | Data root | `{config.storage.data_root}` |
        | Test dataset | `{test_dataset_path}` |
        | Checkpoint | `{checkpoint_path}` |
        | Compute backend | `{compute_target.backend}` |
        | Torch device | `{device}` |
        """
    )
    return (artifacts_ready,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Inspect the test dataset

    Opening the Zarr store with xarray is lazy; this cell reads metadata but
    does not load the complete dataset into memory.
    """)
    return


@app.cell
def _(artifacts_ready, test_dataset_path):
    if not artifacts_ready:
        raise RuntimeError("Configured tutorial artifacts are unavailable")
    dataset = xr.open_zarr(test_dataset_path, consolidated=None)
    return (dataset,)


@app.cell
def _(dataset):
    dataset
    return


@app.cell
def _(dataset):
    dataset["vari_3d"]
    return


@app.cell
def _():
    v3d_variable = mo.ui.dropdown(
        options=[
            "airmass",
            "co2massmix",
            "gph_bottom",
            "gph_top",
            "p_bottom",
            "p_top",
            "q",
            "t",
            "u",
            "v",
        ],
        value="co2massmix",
        label="3D field",
    )
    v3d_variable
    return (v3d_variable,)


@app.cell
def _(dataset, v3d_variable):
    _v3d_field = dataset["variables_3d"].sel(vari_3d=v3d_variable.value)
    # low_quantile = 0.1
    # up_quantile = 0.9
    low_quantile = 0.01
    up_quantile = 0.99
    _v3d_percentiles = _v3d_field.quantile([low_quantile, up_quantile]).compute()
    v3d_plot_vmin = float(_v3d_percentiles.sel(quantile=low_quantile).item())
    v3d_plot_vmax = float(_v3d_percentiles.sel(quantile=up_quantile).item())
    print(f"{v3d_variable.value} stats: {low_quantile}:{v3d_plot_vmin} {up_quantile}:{v3d_plot_vmax}")
    return v3d_plot_vmax, v3d_plot_vmin


@app.cell
def _(dataset):
    dataset_time_index = mo.ui.slider(
        start=0,
        stop=int(dataset.sizes["time"]) - 1,
        step=1,
        value=0,
        label="Time index",
        show_value=True,
    )
    dataset_level_index = mo.ui.slider(
        start=0,
        stop=int(dataset.sizes["level"]) - 1,
        step=1,
        value=0,
        label="Level index",
        show_value=True,
    )
    mo.hstack([dataset_time_index, dataset_level_index])
    return dataset_level_index, dataset_time_index


@app.cell(hide_code=True)
def _(
    dataset,
    dataset_level_index,
    dataset_time_index,
    v3d_plot_vmax,
    v3d_plot_vmin,
    v3d_variable,
):
    _time_index = dataset_time_index.value
    _level_index = dataset_level_index.value
    _start_time = dataset.indexes["time"][0]
    _valid_time = dataset.indexes["time"][_time_index]
    _lead_hours = int((_valid_time - _start_time).total_seconds() / 3600)
    _valid_time_label = _valid_time.strftime("%Y-%m-%d %H:%M UTC")

    _figure, _axis = plt.subplots(figsize=(8, 4))
    dataset["variables_3d"].sel(vari_3d=v3d_variable.value).isel(
        time=_time_index,
        level=_level_index,
    ).plot(
        ax=_axis,
        vmin=v3d_plot_vmin,
        vmax=v3d_plot_vmax,
        cmap=PLOT_CMAP,
        extend="both",
    )
    _axis.set_title(
        f"Ground truth {v3d_variable.value} · time index {_time_index} · "
        f"{_valid_time_label} · level index {_level_index}"
    )
    _figure.tight_layout()
    _figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Load the trained model and CarbonDataset

    The model is loaded on CPU first and then moved to a working MPS backend,
    CUDA device, or CPU in that order. CPU execution is supported for
    exploration but will be slower.

    The released checkpoint is loaded with trusted legacy deserialization because
    it contains objects that are not supported by PyTorch's weights-only loader.
    Its training-only spectral loss configuration is disabled for inference, so
    the optional `torch_harmonics` dependency is not required.
    """)
    return


@app.cell
def _(artifacts_ready, checkpoint_path, device):
    if not artifacts_ready:
        raise RuntimeError("Configured tutorial artifacts are unavailable")
    model = NeuralTransport.load_from_checkpoint(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        loss_kwargs={},
        strict=False,
    )
    model.eval()
    model.to(device)
    return (model,)


@app.cell
def _(model):
    model
    return


@app.cell
def _(carbontracker_paths, dataset, frequency, grid, vertical_levels):
    nlev = int(dataset.sizes["level"])
    data_kwargs = {
        "data_path": carbontracker_paths.root,
        "dataset": "carbontracker",
        "grid": grid,
        "vertical_levels": vertical_levels,
        "freq": frequency,
        "n_timesteps": 1,
        "batch_size_train": 16,
        "batch_size_pred": 16,
        "num_workers": 0,
        "val_rollout_n_timesteps": 31,
        "target_vars": ["co2massmix", "airmass"],
        "forcing_vars": [
            "gph_bottom",
            "gph_top",
            "p_bottom",
            "p_top",
            "q",
            "t",
            "u",
            "v",
            "blh",
            "cell_area",
            "co2flux_anthro",
            "co2flux_land",
            "co2flux_ocean",
            "orography",
            "tisr",
        ],
        "compute": False,
    }
    return data_kwargs, nlev


@app.cell
def _(artifacts_ready, carbontracker_paths, data_kwargs):
    if not artifacts_ready:
        raise RuntimeError("Configured tutorial artifacts are unavailable")
    carbon_dataset = load_dataset(carbontracker_paths.test_root, data_kwargs)
    return (carbon_dataset,)


@app.cell
def _(carbon_dataset):
    carbon_dataset
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Predict one time step

    Batch tensors have shape `batch × time × grid cell × channel`. Here the
    batch size is one and the grid-cell dimension is `latitude × longitude`.
    """)
    return


@app.cell
def _(carbon_dataset, device):
    batch = {_key: _value.unsqueeze(0).to(device) for _key, _value in carbon_dataset[0].items()}
    return (batch,)


@app.cell
def _(batch):
    _rows = [f"| `{_key}` | `{tuple(batch[_key].shape)}` |" for _key in sorted(batch)]
    mo.md("## Batch variables\n\n| Variable | Shape |\n|---|---|\n" + "\n".join(_rows))
    return


@app.cell
def _(batch, model):
    with torch.no_grad():
        prediction = model(batch)
    return (prediction,)


@app.cell
def _(prediction):
    prediction
    return


@app.cell
def _(nlev):
    prediction_level_index = mo.ui.slider(
        start=0,
        stop=nlev - 1,
        step=1,
        value=0,
        label="CO₂ level index",
        show_value=True,
    )
    prediction_level_index
    return (prediction_level_index,)


@app.cell(hide_code=True)
def _(batch, dataset, prediction, prediction_level_index):
    _level = prediction_level_index.value
    _predicted = prediction["co2massmix"].squeeze().detach().cpu().numpy()
    _truth = batch["co2massmix_next"].squeeze().detach().cpu().numpy()
    _nlat = int(dataset.sizes["lat"])
    _nlon = int(dataset.sizes["lon"])
    _prediction_map = _predicted[:, _level].reshape(_nlat, _nlon)
    _truth_map = _truth[:, _level].reshape(_nlat, _nlon)
    _difference_map = _prediction_map - _truth_map
    _vmin = min(_prediction_map.min(), _truth_map.min())
    _vmax = max(_prediction_map.max(), _truth_map.max())
    _difference_limit = max(abs(_difference_map.min()), abs(_difference_map.max()))

    _figure, (_prediction_axis, _truth_axis, _difference_axis) = plt.subplots(1, 3, figsize=(15, 3))
    _prediction_image = _prediction_axis.imshow(
        _prediction_map,
        origin="lower",
        vmin=_vmin,
        vmax=_vmax,
        cmap=PLOT_CMAP,
    )
    _prediction_axis.set_title(f"Prediction, level {_level}")
    _figure.colorbar(
        _prediction_image,
        ax=_prediction_axis,
        fraction=0.046,
        pad=0.04,
    )

    _truth_image = _truth_axis.imshow(
        _truth_map,
        origin="lower",
        vmin=_vmin,
        vmax=_vmax,
        cmap=PLOT_CMAP,
    )
    _truth_axis.set_title(f"Ground truth, level {_level}")
    _figure.colorbar(
        _truth_image,
        ax=_truth_axis,
        fraction=0.046,
        pad=0.04,
    )

    _difference_image = _difference_axis.imshow(
        _difference_map,
        origin="lower",
        vmin=-_difference_limit,
        vmax=_difference_limit,
        cmap=DIFFERENCE_CMAP,
    )
    _difference_axis.set_title(f"Prediction − ground truth, level {_level}")
    _figure.colorbar(
        _difference_image,
        ax=_difference_axis,
        fraction=0.046,
        pad=0.04,
    )

    _figure.tight_layout()
    _figure
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Generate a 10-step rollout

    This is more expensive than the single-step example, so it only runs after
    pressing the button.
    """)
    return


@app.cell
def _():
    rollout_button = mo.ui.run_button(label="Run 10-step forecast")
    rollout_button
    return (rollout_button,)


@app.cell
def run_forecast(carbon_dataset, device, model, rollout_button):
    mo.stop(not rollout_button.value)

    _collected_predictions = defaultdict(list)
    _previous_prediction = None
    for _time_index in range(10):
        _rollout_batch = {_key: _value.unsqueeze(0).to(device) for _key, _value in carbon_dataset[_time_index].items()}
        if _previous_prediction is not None:
            for _key, _value in _previous_prediction.items():
                _rollout_batch[_key] = _value

        with torch.no_grad():
            _previous_prediction = model(_rollout_batch)

        for _key, _value in _previous_prediction.items():
            _collected_predictions[_key].append(_value)

    rollout_predictions = {_key: torch.cat(_values, dim=1) for _key, _values in _collected_predictions.items()}
    return (rollout_predictions,)


@app.cell
def build_forecast_plots(dataset, rollout_predictions):
    _rollout = rollout_predictions["co2massmix"].detach().cpu()
    _surface_rollout = _rollout[..., 0]
    _nlat = int(dataset.sizes["lat"])
    _nlon = int(dataset.sizes["lon"])
    _forecast_start_time = dataset.indexes["time"][0]
    _vmin = _surface_rollout.min().item()
    _vmax = _surface_rollout.max().item()

    forecast_lead_hours = []
    forecast_plots = []
    forecast_valid_times = []
    for _time_index in range(_surface_rollout.shape[1]):
        _prediction_map = _surface_rollout[:, _time_index, ...].reshape(
            _nlat,
            _nlon,
        )
        _valid_time = dataset.indexes["time"][_time_index + 1]
        _lead_hours = int((_valid_time - _forecast_start_time).total_seconds() / 3600)
        _valid_time_label = _valid_time.strftime("%Y-%m-%d %H:%M")

        _figure, _axis = plt.subplots(figsize=(10, 3))
        _image = _axis.imshow(
            _prediction_map,
            origin="lower",
            vmin=_vmin,
            vmax=_vmax,
            cmap=PLOT_CMAP,
        )
        _axis.set_title(f"Prediction +{_lead_hours:02d} h — valid {_valid_time_label}")
        _colorbar = _figure.colorbar(_image, ax=_axis, fraction=0.046, pad=0.04)
        _colorbar.set_label("CO₂ mass mixing ratio")
        _figure.tight_layout()

        forecast_lead_hours.append(_lead_hours)
        forecast_plots.append(_figure)
        forecast_valid_times.append(_valid_time_label)
    return forecast_lead_hours, forecast_plots, forecast_valid_times


@app.cell
def _(forecast_lead_hours):
    forecast_step = mo.ui.slider(
        steps=forecast_lead_hours,
        value=forecast_lead_hours[0],
        label="Forecast lead time (hours)",
        show_value=True,
    )
    return (forecast_step,)


@app.cell
def _(
    forecast_lead_hours,
    forecast_plots,
    forecast_step,
    forecast_valid_times,
):
    _plot_index = forecast_lead_hours.index(forecast_step.value)
    mo.vstack(
        [
            forecast_step,
            mo.md(f"**Valid time:** `{forecast_valid_times[_plot_index]}`"),
            forecast_plots[_plot_index],
        ]
    )
    return


if __name__ == "__main__":
    app.run()
