# CarbonBench data notebooks

These marimo notebooks inspect the downloaded CarbonTracker LowRes training
store without computing the complete ~22 GB dataset.

## Run

From the CarbonBench repository root:

```bash
uv run marimo edit notebooks/01_explore_lowres_data.py
uv run marimo edit notebooks/02_model_inputs_and_targets.py
```

Both notebooks default to
`config.storage.data_root / "carbontracker_latlon5.625_l10_6h.zarr"`, resolved
through `carbonbench_common.config.load_config()`. Set the workspace in
`carbonbench.local.toml`, with `CARBONBENCH_CONFIG`, or with the storage
environment variables before launching marimo.

Edit the path field at the top of a notebook to inspect another store.

- `01_explore_lowres_data.py` explains the packed schema and plots one global
  map, one vertical profile, and a short point time series.
- `02_model_inputs_and_targets.py` shows the current CO₂ field, its next
  six-hour target, their delta, and the exact 107-channel U-Net input layout.

The notebooks open Zarr lazily. They call `.load()` only after selecting small
slices. Do not call `.compute()` or `.load()` on the full dataset.

## What is in the downloaded store?

The downloaded file is the **training split**:

```text
time:  2000-01-01 06:00 through 2016-12-31 18:00, every 6 hours
lat:   32 centers, -87.1875° through 87.1875°
lon:   64 centers, 0° through 354.375°
level: 10 representative pressure levels, 1013 through 73 hPa
```

It contains two packed float32 arrays:

```text
variables_2d(time, vari_2d, lat, lon)
variables_3d(time, vari_3d, level, lat, lon)
```

Named fields are selected with:

```python
field_2d = ds.variables_2d.sel(vari_2d="co2flux_land")
field_3d = ds.variables_3d.sel(vari_3d="co2massmix")
```

The packing is performed by `optimize_zarr()` in
`../neural_transport/neural_transport/datasets/common.py`; it is used by
`write_carbontracker()` in
`../neural_transport/neural_transport/datasets/carbontracker.py`.

## Data construction workflow

`data/create_carbontracker_dataset.py` orchestrates this sequence:

```text
raw daily NOAA CarbonTracker NetCDF
  -> regrid_carbontracker()
  -> resample_carbontracker()
  -> write_carbontracker()
  -> stats_carbontracker()
  -> obspack_carbontracker()
```

The implementations are in
`../neural_transport/neural_transport/datasets/carbontracker.py`; shared
packing/statistics utilities are in
`../neural_transport/neural_transport/datasets/common.py`.

The write step produces these time splits:

- `train`: through 2016-12-31
- `val`: calendar year 2017
- `test`: 2018-01-01 through 2020-12-31

The creation script is intentionally not needed for these notebooks and should
not be run merely to inspect the downloaded training store.

## Expected training layout

`CarbonDataModule.setup()` in
`../neural_transport/neural_transport/datamodule.py` appends `train/`, `val/`,
or `test/` to its `data_path`. Full training/evaluation therefore expects:

```text
<carbontracker-data-root>/
├── train/
│   ├── carbontracker_latlon5.625_l10_6h.zarr
│   └── carbontracker_latlon5.625_l10_6h_stats.zarr
├── val/
│   ├── carbontracker_latlon5.625_l10_6h.zarr
│   └── carbontracker_latlon5.625_l10_6h_stats.zarr
└── test/
    ├── carbontracker_latlon5.625_l10_6h.zarr
    ├── carbontracker_latlon5.625_l10_6h_stats.zarr
    └── obs_carbontracker_latlon5.625_l10_6h.zarr
```

The single-file Hugging Face downloader currently extracts the chosen archive
directly under `--local-dir`, so the downloaded root-level training Zarr does
**not** by itself satisfy the model loader's split layout. It also does not
include validation, test, statistics, or ObsPack stores. No data needs to be
moved to use these notebooks.

## Model workflow

The representative experiment is
`transport_models/carbontracker_lowres/unet/unet_M/train.py`:

1. `CarbonDataset` in `../neural_transport/neural_transport/datamodule.py`
   selects named variables from the packed arrays. For each sample it returns
   current fields, `co2massmix_next`, `airmass_next`, and normalization values
   from the training statistics store.
2. `RegularGridModel.preprocess_inputs()` in
   `../neural_transport/neural_transport/models/regulargrid.py` normalizes and
   concatenates:
   - current `co2massmix`: 10 channels;
   - seven 2-D forcings: 7 channels;
   - nine 3-D forcings: 90 channels.
3. The U-Net receives `[batch, 107, 32, 64]` and emits 10 channels. With
   `predict_delta=True`, these are denormalized as a six-hour CO₂ change and
   added to the current state.
4. `NeuralTransport.forward()` in
   `../neural_transport/neural_transport/litmodule.py` feeds predicted CO₂ back
   autoregressively for multi-step rollouts. Meteorology, fluxes, and air mass
   for future steps continue to come from the dataset.
5. `train_and_eval_singlestep()` or `train_and_eval_rollout()` in
   `../neural_transport/neural_transport/training/train.py` trains, forecasts,
   scores, and plots.

The experiment script has several cluster-specific absolute paths in addition
to `data_kwargs["data_path"]`: the loss-statistics store,
`data_path_forecast`, and `obs_compare_path`. Passing `--data_path` alone does
not currently make full local training runnable.

## Generated experiment outputs

For the representative experiment, `run_dir` is the directory containing
`train.py`. Training writes under either `singlestep/` or `rollout/`:

```text
singlestep/ or rollout/
├── checkpoints/
│   ├── best.ckpt
│   └── last.ckpt
├── events.out.tfevents.*
├── hparams.yaml
├── val_ds/
│   └── ds_<epoch>.nc
├── preds/
│   └── ckpt=<checkpoint>_massfixer=<setting>/
│       ├── co2_pred_rollout_QS.zarr
│       └── obs_co2_pred_rollout_QS.zarr
├── scores/
│   └── ckpt=<checkpoint>_massfixer=<setting>/
│       ├── metrics.csv
│       └── obs_metrics.csv
└── plots/
    └── ckpt=<checkpoint>_massfixer=<setting>/
        ├── *.pdf
        ├── *.mp4
        └── *.gif
```

- `checkpoints/`: learned model weights and optimizer/trainer state.
- `val_ds/`: validation predictions captured during training.
- `co2_pred_rollout_QS.zarr`: gridded quarterly-reset CO₂ forecasts. Forcing
  fields still come from the test dataset.
- `obs_co2_pred_rollout_QS.zarr`: forecast values sampled at ObsPack locations.
- `metrics.csv`: global/grid/level forecast metrics and mass errors.
- `obs_metrics.csv`: per-station RMSE, R², NSE, bias, and relative bias.
- `plots/`: metric plots, spectra, animations, and station comparisons.

Plotting examples that consume these outputs are under
`plotting/first_paper/`, including
`plotting/first_paper/plots_per_model/maps_850hpa.py`.
