#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240000
#SBATCH --gres=gpu:A100:1
#SBATCH --job-name=flowmatching_optuna
#SBATCH --mail-type=END
#SBATCH -o slurm_%A.out

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_ROOT}"

source activate neuraltransport

export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

echo "Starting run at: $(date)"
printenv

DATA_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.data_root)')"
RUNS_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.runs_root)')"
CACHE_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.cache_root)')"
RUN_DIR="${RUNS_ROOT}/data_assimilation/carbontracker_lowres/00_fm_unet_hyperparameters"
SCRIPT_PATH="${REPO_ROOT}/data_assimilation/carbontracker_lowres/00_fm_unet_hyperparameters/optuna_hyp_tuning.py"

# Local scratch
LOCAL_DIR="${CACHE_ROOT}/slurm/${SLURM_JOB_ID:?}/Carbontracker"
REMOTE_DIR="${DATA_ROOT}/Carbontracker"
mkdir -p "${RUN_DIR}"

# Copy data
for split in train val; do
    mkdir -p "${LOCAL_DIR}/${split}"
    for file in carbontracker_latlon5.625_l10_6h.zarr carbontracker_latlon5.625_l10_6h_stats.zarr; do
        echo "Copying $split $file"
        cp -r "${REMOTE_DIR}/${split}/${file}" "${LOCAL_DIR}/${split}/${file}"
    done
done

# Run Optuna hyperparameter tuning
srun uv run python -u "${SCRIPT_PATH}"

# Clean up scratch
rm -rf "${LOCAL_DIR:?}"

echo "Finished hyperparameter tuning run at: $(date)"

