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
RUN_DIR="${RUNS_ROOT}/data_assimilation/carbontracker_lowres/02_fm_swintransformer_training"
SCRIPT_PATH="${REPO_ROOT}/data_assimilation/carbontracker_lowres/02_fm_swintransformer_training/train.py"

# --- Scratch setup ---
# Create a unique local scratch directory per job
mkdir -p "${LOCAL_DIR}" "${RUN_DIR}"

# Cleanup function to remove scratch even on failure/cancel
function clean_up {
    echo "Cleaning up local scratch at $(date)"
    cd "${REPO_ROOT}" || exit
    rm -rf "${LOCAL_DIR:?}"
    echo "Cleanup done."
    exit
}

# Call clean_up on any exit (success, failure, cancel)
trap 'clean_up' EXIT

# Copy data (training and validation)
for split in train val
do
    mkdir -p "${LOCAL_DIR}/${split}"
    for file in carbontracker_latlon5.625_l10_6h.zarr carbontracker_latlon5.625_l10_6h_stats.zarr 
    do
        echo "Copying $split $file"
        cp -r "${REMOTE_DIR}/${split}/${file}" "${LOCAL_DIR}/${split}/${file}"
    done
done

# Run model in prediction-only mode
srun uv run python -u "${SCRIPT_PATH}" --training_data_root "${LOCAL_DIR}" # --rollout, --ckpt "best", --only_pred

echo "Finished run at: $(date)"
