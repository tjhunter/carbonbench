![#](https://raw.githubusercontent.com/vitusbenson/carbonbench/main/carbonbench_logo.png)


*A model intercomparison of neural network emulators for atmospheric transport, extended with a data assimilation and sampling framework based on Flow Matching.*


<a href="https://opensource.org/licenses/MIT" target="_blank">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License">
</a>
<a href="https://ai4carbon.github.io/datasets/carbonbench/" target="_blank">
    <img src="https://img.shields.io/badge/Documentation-018EF5?logo=readme&logoColor=fff" alt="Documentation">
</a>
<a href="https://twitter.com/vitusbenson" target="_blank">
    <img src="https://img.shields.io/twitter/follow/vitusbenson?style=social" alt="Twitter">
</a>
<a href="https://bsky.app/profile/vitusbenson.bsky.social" target="_blank">
    <img src="https://img.shields.io/badge/Follow%20vitusbenson.bsky.social-0285FF?logo=bluesky&logoColor=fff" alt="BlueSky">
</a>
<a href="https://arxiv.org/abs/2408.11032" target="_blank">
    <img src="https://img.shields.io/badge/arXiv-2408.11032-b31b1b.svg" alt="ArXiv">
</a>

## Configure local storage

Copy the example configuration and set `workspace_root` once:

```bash
cp carbonbench.example.toml carbonbench.toml
```

`carbonbench.toml` is ignored by Git and is discovered from the current
working directory or any parent directory. With only `workspace_root` set,
prepared data uses that directory, experiment outputs use `workspace_root/runs`,
and caches use `workspace_root/cache`. These locations
can be overridden independently with `data_root`, `runs_root`, and
`cache_root`. You can also select a different file with
`CARBONBENCH_CONFIG=/path/to/config.toml` or use the corresponding
`CARBONBENCH_*_ROOT` environment variables.

## Downloading CarbonBench from Huggingface

You can download a standard version of CarbonBench from Hugging Face into the
configured `data_root`:

```bash
uv run python data/download_from_huggingface.py --download-all
```

`--local-dir` remains available as a one-off override.

> Then you should continue with preparing the ObsPack data - this you can unfortunately not download from Huggingface for licensing reasons.

## Building CarbonBench Dataset

The scripts under [`data/`](data/) can download and pre-process the CarbonTracker and ObsPack data into the CarbonBench format.

### CarbonBench LowRes
```
uv run python data/create_carbontracker_dataset.py --gridname "latlon5.625" --vertical_levels "l10" --freq "6h"
```
### CarbonBench MidRes
```
uv run python data/create_carbontracker_dataset.py --gridname "latlon2.8125" --vertical_levels "l20" --freq "6h"
```
### CarbonBench OrigRes
```
uv run python data/create_carbontracker_dataset.py --gridname "latlon2x3" --vertical_levels "l34" --freq "3h"
```
### Prepare ObsPack Evaluation Data

ObsPack requires submitting its download form manually. Copy the temporary
archive URL returned by the form and pass it to the preparation script:

```bash
uv run python data/create_obspack_dataset.py \
  --freq "6h" \
  --obspack-url "<temporary-obspack-archive-url>"
```

For Slurm, export the URL as `OBSPACK_URL` before submitting
`data/create_obspack_dataset.slurm`.

>>> Before running these scripts, make sure that you have enough disk space (>>1TB) and enough memory on your machine (> 250GB)

## Training Models

Models can be trained with the python scripts under [`transport_models`](transport_models/)

The scripts have all the same structure and are called as follows:

```
uv run python transport_models/carbontracker_lowres/swintransformer/swintransformer_S_p1w4_tsaf_specloss_long/train.py
```

The additional flag `--rollout` initiates the n-step-ahead training schedule which should only be run after the 1-step training is completed.

The additional flag `--only_pred` runs only a forward run and evaluation and plotting routines for the best available checkpoint.

### Apple Silicon acceleration

The dedicated SwinTransformer training scripts and tutorial probe MPS first,
then CUDA, and finally CPU. MPS and CPU use one device; multi-device CUDA keeps
the existing DDP strategy. Training and post-training inference always use the
same resolved backend.

SwinTransformer recipes with spectral-power loss preserve that objective by
skipping MPS and falling back to CUDA or CPU. Their `torch_harmonics` transform
uses float64 buffers, which MPS does not support. Non-spectral SwinTransformer
training and released-checkpoint inference can use MPS. Other model families
are unchanged.

The source hierarchy is preserved beneath the configured `runs_root`. If
running a script twice (once without and once with `--rollout`), the resulting
folder structure should look like this:
```
<runs_root>/transport_models/dataset/model/experiment
├── singlestep   		# 1-step-ahead training
|  ├── checkpoints      # model weights
|  |  ├── best.ckpt 	# best checkpoint according to validation loss
|  |  └── ...
|  ├── plots            # visualizations
|  |  ├── ckpt=best_massfixer=default/      # folder with many plots for one choice of checkpoints and massfixer
|  |  └── ...
|  ├── preds            # outputs
|  |  ├── ckpt=best_massfixer=default/      # one choice of checkpoints and massfixer
|  |  |  ├── co2_pred_rollout_QS.zarr       # full 3D field
|  |  |  └── obs_co2_pred_rollout_QS.zarr   # readout at obspack stations
|  |  └── ...
|  ├── scores           # metrics
|  |  ├── ckpt=best_massfixer=default/      # one choice of checkpoints and massfixer
|  |  |  ├── metrics.csv                    # global metrics
|  |  |  └── obs_metrics.csv                # obspack station data metrics
|  |  └── ...
|  ├── val_ds/                      # folder with validation data output during model training, for debug only
|  ├── events.out.tfevent.*         # tensorboard log data
|  └── hparams.yaml                 # hyperparameters for pytorch lightning model
├── rollout             # same as singlestep, but for the n-step-ahead training
|  ├── ...
...
```

>>> The scripts will expect at least 1 GPU to train on, we recommend an NVIDIA A100 with 80GB, to not run into issues with GPU memory.

### Reproducing figures from Benson et al. 2024
1. Train (all / some) models (see above)
2. Run the plotting scripts under [`plotting/first_paper`](plotting/first_paper): Adjust all paths in these scripts to match the paths where you stored data and experiment outputs.

## Data Assimilation Experiments (Flow Matching)

In addition to the baseline atmospheric transport emulators, this repository now includes an experimental data assimilation framework based on Flow Matching, wrapped around the existing models.<br>
The [flow_matching](https://github.com/facebookresearch/flow_matching) generative modeling framework (Lipman et al., [2024](https://arxiv.org/abs/2412.06264)) is used.<br>
The experiments mirror the structure in `transport_models` after running the scripts located under:
```
data_assimilation/
│
├── carbontracker_lowres/
|  ├── 00_fm_model_description
|  |  ├── train.py 	   # standalone training/generation script based on description
|  |  └── train.slurm  # submits train.py to a SLURM cluster
|  ├── 01_fm_model_description
|  └── ...
├── carbontracker_midres/
|  ├── ...
```
These scripts implement training, sampling, masking experiments, and noise exploration for generative CO₂ transport modeling using Flow Matching.

Current Limitations:
- Masking patterns remain as an artifact in the generated samples.
- The transition from artificial 3D observational data to satellite-based 2D observational data leads to a significant performance drop, which is an open challenge.

## Installation

CarbonBench requires Python 3.12 or newer.

Check out [NeuralTransport](https://github.com/vitusbenson/neural_transport) as a sibling directory named `neural_transport`:

```
parent-directory/
├── carbonbench/
└── neural_transport/
```

Run commands from the `carbonbench` directory with `uv run`. uv automatically creates and syncs the project environment and installs the sibling `neural_transport` checkout in editable mode, so no separate `pip install -e ../neural_transport` step is needed.

## Cite CarbonBench

In case you use CarbonBench in your research or work, it would be highly appreciated if you include a reference to our [paper](https://arxiv.org/abs/2408.11032) in any kind of publication.

```bibtex
@article{benson2024neuraltransport,
  title = {Atmospheric Transport Modeling of CO2 with Neural Networks},
  author = {Benson, Vitus and Bastos, Ana and Reimers, Christian and Winkler, Alexander J. and Yang, Fanny and Reichstein, Markus},
  year = {2025},
  pages = {e2024MS004655},
  journal = {Journal of Advances in Modeling Earth Systems},
  volume = {17},
  number = {2},
  publisher = {Wiley Online Library},
  url = {https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024MS004655},
}
```

## Contact

For questions or comments regarding the usage of this repository, please use the [discussion section](https://github.com/vitusbenson/carbonbench/discussions) on Github. For bug reports and feature requests, please open an [issue](https://github.com/vitusbenson/carbonbench/issues) on GitHub.
In special cases, you can reach out to Vitus (find his email on his [website](https://vitusbenson.github.io/)).
