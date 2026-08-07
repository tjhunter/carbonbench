#!usr/bin/python



import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import xarray as xr
from pytorch_lightning.profilers import AdvancedProfiler

from carbonbench_common.compute import resolve_compute_target
from carbonbench_common.config import (
    CarbonTrackerPaths,
    experiment_run_dir,
    load_config,
)
from neural_transport.datasets.grids import (
    LATLON_PROTOTYPE_COORDS,
    VERTICAL_LAYERS_PROTOTYPE_COORDS,
)
from neural_transport.datasets.vars import *
from neural_transport.training import train_and_eval_rollout, train_and_eval_singlestep

torch.set_float32_matmul_precision("high")
pl.seed_everything(42)

TARGET_VARS = ["co2massmix"]
FORCING_VARS_2D = [
    "blh",
    "cell_area",
    "co2flux_anthro",
    "co2flux_land",
    "co2flux_ocean",
    "orography",
    "tisr",
]
FORCING_VARS_3D = [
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
grid = "latlon2x3"
vertical_levels = "l34"
freq = "3h"

nlev = len(VERTICAL_LAYERS_PROTOTYPE_COORDS[vertical_levels]["level"])

FORCING_VARS = FORCING_VARS_2D + FORCING_VARS_3D
LEN_ALL_TARGET_VARS = nlev * len(TARGET_VARS)
LEN_ALL_FORCING_VARS = len(FORCING_VARS_2D) + nlev * len(FORCING_VARS_3D)
LEN_ALL_VARS = LEN_ALL_TARGET_VARS + LEN_ALL_FORCING_VARS

lat = LATLON_PROTOTYPE_COORDS[grid]["lat"]
lon = LATLON_PROTOTYPE_COORDS[grid]["lon"]

cos_lat = np.cos(np.radians(lat))[:, None, None].repeat(len(lon), axis=1).reshape(-1, 1)
cos_lat = cos_lat / np.mean(cos_lat)

config = load_config()
carbontracker_paths = CarbonTrackerPaths.from_config(config)
stats_path = carbontracker_paths.statistics(
    grid=grid,
    vertical_levels=vertical_levels,
    frequency=freq,
)
ds_stats = xr.open_zarr(stats_path).compute()

inv_std = {
    k: 1
    / (ds_stats[f"{k}_delta"].sel(stats="std").where(lambda x: x > 1e-14, 1).values)
    ** 2
    for k in TARGET_VARS  # CARBOSCOPE_CARBON3D_VARS
}

weights = {k: cos_lat * inv_std[k] for k in inv_std}

LOSS_WEIGHTS = {k: (10 * v / LEN_ALL_TARGET_VARS) for k, v in weights.items()}

METRIC_WEIGHTS = {f"{k}_delta": cos_lat for k in TARGET_VARS}


MODEL_DIMS = {
    "XS": dict(embed_dim=256, depth=8),
    "S": dict(embed_dim=512, depth=12),
    "M": dict(embed_dim=768, depth=12),
    "L": dict(embed_dim=768, depth=24),
    "XL": dict(embed_dim=1024, depth=24),
}

MODEL_SIZE = "S"

model_kwargs = dict(
    model_kwargs=dict(
        img_size=(90, 120),
        patch_size=1,
        window_size=(5, 8),
        embed_dim=MODEL_DIMS[MODEL_SIZE]["embed_dim"],
        depths=(MODEL_DIMS[MODEL_SIZE]["depth"],),
        in_chans=LEN_ALL_VARS,
        out_chans=LEN_ALL_TARGET_VARS,
        num_heads=(8,),
        mlp_ratio=4.0,
        drop_path_rate=0.1,
        interpolation_mode="nearest-exact",
    ),
    input_vars=TARGET_VARS + FORCING_VARS,
    target_vars=TARGET_VARS,
    nlat=len(lat),
    nlon=len(lon),
    predict_delta=True,
    add_surfflux=True,
    dt=60 * 60 * 3,
    massfixer="scale",
    targshift=True,
)

lit_module_kwargs = dict(
    model="swintransformer",
    model_kwargs=model_kwargs,
    loss="mse",
    loss_kwargs=dict(
        weights=LOSS_WEIGHTS,
        spectral_power_weight=0.1,
        nlat=len(lat),
        nlon=len(lon),
        # cutoff=(len(lat) // 4) * 3,
    ),
    metrics=[
        dict(name=m, kwargs=dict(weights=METRIC_WEIGHTS))
        for m in ["rmse", "r2", "nse", "rabsbias", "rrmse"]
    ]
    + [dict(name="mass_rmsev2", kwargs=dict(molecule=m)) for m in ["co2"]],
    no_grad_step_shedule=None,
    lr=1e-3,
    weight_decay=0.1,
    lr_shedule_kwargs=dict(
        warmup_steps=1000, halfcosine_steps=199000, min_lr=3e-7, max_lr=1.0
    ),
    val_dataloader_names=["singlestep", "rollout"],  #
    plot_kwargs=dict(
        variables=["co2molemix"],
        layer_idxs=[0, 3, 5, 8],
        n_samples=2,
        dataset="carbontracker",
        grid=grid,
        vertical_levels=vertical_levels,
        max_workers=32,
    ),
)

CUDA_DEVICES = 4
BATCH_SIZE_TRAIN = 48  # 64
BATCH_SIZE_PRED = 24  # 32

# torch_harmonics spectral loss registers float64 buffers unsupported by MPS.
MPS_COMPATIBLE = (
    lit_module_kwargs["loss_kwargs"].get("spectral_power_weight", 0.0) == 0.0
)
compute_target = resolve_compute_target(
    cuda_devices=CUDA_DEVICES,
    allow_mps=MPS_COMPATIBLE,
)


data_kwargs = dict(
    data_path=carbontracker_paths.root,
    dataset="carbontracker",
    grid=grid,
    vertical_levels=vertical_levels,
    freq=freq,
    n_timesteps=1,
    batch_size_train=BATCH_SIZE_TRAIN // compute_target.world_size,
    batch_size_pred=BATCH_SIZE_PRED,
    num_workers=16 * compute_target.world_size,
    val_rollout_n_timesteps=31,
    target_vars=["co2massmix", "airmass"],
    forcing_vars=[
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
    compute=False,
    # time_interval=["1990-01-01", "2014-12-31"],
)

data_path_forecast = carbontracker_paths.test_root


trainer_kwargs = dict(
    max_steps=200000,
    log_every_n_steps=100,
    gradient_clip_val=32,
    # precision="bf16-mixed",
    **compute_target.lightning_kwargs(),
    # profiler="simple"
    # fast_dev_run=True,
)

rollout_trainer_kwargs = dict(
    max_epochs=2,
    log_every_n_steps=50,
    gradient_clip_val=32,
    # precision="bf16-mixed",
    **compute_target.lightning_kwargs(),
)

obs_compare_path = carbontracker_paths.observations(
    grid=grid,
    vertical_levels=vertical_levels,
    frequency=freq,
)


def main(rollout=False, train=True, ckpt="last", data_path=None):
    run_dir = experiment_run_dir(config, __file__)

    if data_path is not None:
        data_kwargs["data_path"] = data_path

    if rollout:
        train_and_eval_rollout(
            run_dir,
            data_kwargs,
            lit_module_kwargs,
            rollout_trainer_kwargs,
            data_path_forecast,
            device=compute_target.inference_device,
            freq="QS",
            obs_compare_path=obs_compare_path,
            movie_interval=["2018-01-01", "2018-03-31"],
            num_workers=32,
            rollout_constant_lr=1e-5,
            timesteps=[3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31],
            train=train,
            ckpt=ckpt,
            massfixers=[None, "scale"],
        )

    else:
        train_and_eval_singlestep(
            run_dir,
            data_kwargs,
            lit_module_kwargs,
            trainer_kwargs,
            data_path_forecast,
            device=compute_target.inference_device,
            freq="QS",
            obs_compare_path=obs_compare_path,
            movie_interval=["2018-01-01", "2018-03-31"],
            num_workers=32,
            train=train,
            ckpt=ckpt,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--only_pred", action="store_true")
    parser.add_argument("--ckpt", type=str, default="best")
    parser.add_argument("--data_path", type=str, default=None)
    args = parser.parse_args()
    main(
        rollout=args.rollout,
        train=not args.only_pred,
        ckpt=args.ckpt,
        data_path=args.data_path,
    )
