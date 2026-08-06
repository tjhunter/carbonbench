#!/bin/bash
#SBATCH --partition gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240000
#SBATCH --gres=gpu:A100:1
#SBATCH --job-name=flowmatching_pred
#SBATCH --mail-type=END
#SBATCH -o slurm_%A.out

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_ROOT}"

source activate neuraltransport

export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

echo "Starting prediction run at: $(date)"
printenv
echo "TMDIR: $TEMPDIR"

# Paths
DATA_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.data_root)')"
RUNS_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.runs_root)')"
CACHE_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.cache_root)')"
LOCAL_DIR="${CACHE_ROOT}/slurm/${SLURM_JOB_ID:?}/Carbontracker"
REMOTE_DIR="${DATA_ROOT}/Carbontracker"
RUN_DIR="${RUNS_ROOT}/data_assimilation/carbontracker_lowres/05_fm_unet_osse_artificial_3D_mask"
SCRIPT_PATH="${REPO_ROOT}/data_assimilation/carbontracker_lowres/05_fm_unet_osse_artificial_3D_mask/train.py"
mkdir -p "${RUN_DIR}"

# Copy validation data only (no need for train data if only predicting)
mkdir -p "${LOCAL_DIR}/val"
for file in carbontracker_latlon5.625_l10_6h.zarr carbontracker_latlon5.625_l10_6h_stats.zarr
do
    echo "Copying val $file"
    cp -r "${REMOTE_DIR}/val/${file}" "${LOCAL_DIR}/val/${file}"
done

# Run model in prediction-only mode
srun uv run python -u "${SCRIPT_PATH}" --training_data_root "${LOCAL_DIR}" --only_pred # --rollout, --ckpt "best"

# Clean up scratch
rm -rf "${LOCAL_DIR:?}"

echo "Finished prediction run at: $(date)"
