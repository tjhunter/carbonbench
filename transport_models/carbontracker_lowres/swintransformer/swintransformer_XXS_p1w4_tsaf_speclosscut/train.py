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
from neural_transport.training.train import train_singlestep

torch.set_float32_matmul_precision("high")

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
grid = "latlon5.625"
vertical_levels = "l10"
freq = "6h"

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
    "XXS": dict(embed_dim=128, depth=8),
    "XS": dict(embed_dim=256, depth=8),
    "S": dict(embed_dim=512, depth=12),
    "M": dict(embed_dim=768, depth=12),
    "L": dict(embed_dim=768, depth=24),
    "XL": dict(embed_dim=1024, depth=24),
}

MODEL_SIZE = "XXS"

model_kwargs = dict(
    model_kwargs=dict(
        img_size=(32, 64),
        patch_size=1,
        window_size=(4, 8),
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
    dt=60 * 60 * 6,
    massfixer="scale",
    targshift=True,
)

lit_module_kwargs = dict(
    model="swintransformer",
    model_kwargs=model_kwargs,
    loss="mse",
    loss_kwargs=dict(weights=LOSS_WEIGHTS),
    metrics=[
        dict(name=m, kwargs=dict(weights=METRIC_WEIGHTS))
        for m in ["rmse", "r2", "nse", "rabsbias", "rrmse"]
    ]
    + [dict(name="mass_rmsev2", kwargs=dict(molecule=m)) for m in ["co2"]],
    no_grad_step_shedule=None,
    lr=1e-3,
    weight_decay=0.1,
    lr_shedule_kwargs=dict(
        warmup_steps=1000, halfcosine_steps=99000, min_lr=3e-7, max_lr=1.0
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

CUDA_DEVICES = 1
BATCH_SIZE_TRAIN = 4 # 64
BATCH_SIZE_PRED = 2 # 32

# Plain weighted MSE is compatible with MPS.
MPS_COMPATIBLE = True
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
    num_workers=2, #32 * compute_target.world_size,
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
    max_steps=100000,
    log_every_n_steps=10, # TODO: debug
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


def main(
    rollout=False,
    train=True,
    ckpt="last",
    data_path=None,
    smoke_test=False,
    num_workers=None,
):
    pl.seed_everything(42, workers=True)
    run_dir = experiment_run_dir(config, __file__)

    if data_path is not None:
        data_kwargs["data_path"] = data_path
    if num_workers is not None:
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        data_kwargs["num_workers"] = num_workers

    if smoke_test:
        if rollout or not train:
            raise ValueError("--smoke-test only supports single-step training")

        smoke_num_workers = 2 if num_workers is None else num_workers
        smoke_data_kwargs = data_kwargs | {
            "batch_size_train": 2,
            "batch_size_pred": 2,
            "num_workers": smoke_num_workers,
            "val_rollout_n_timesteps": None,
        }
        smoke_lit_module_kwargs = lit_module_kwargs | {
            "plot_kwargs": lit_module_kwargs["plot_kwargs"]
            | {
                "layer_idxs": [0],
                "n_samples": 1,
                "max_workers": 1,
            }
        }
        smoke_trainer_kwargs = trainer_kwargs | {
            "fast_dev_run": 2,
            "num_sanity_val_steps": 0,
        }
        print(
            "Starting XXS smoke test with 2 train batches, 2 validation "
            f"batches, and {smoke_num_workers} data-loader workers"
        )
        train_singlestep(
            run_dir / "smoke_test",
            smoke_data_kwargs,
            smoke_lit_module_kwargs,
            smoke_trainer_kwargs,
        )
        return

    inference_num_workers = 2 if num_workers is None else num_workers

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
            num_workers=inference_num_workers,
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
            num_workers=inference_num_workers,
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
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    main(
        rollout=args.rollout,
        train=not args.only_pred,
        ckpt=args.ckpt,
        data_path=args.data_path,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )
