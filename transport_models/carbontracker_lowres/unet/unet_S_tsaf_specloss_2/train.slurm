#!/bin/bash
#SBATCH --partition gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240000
#SBATCH --gres=gpu:A100:1
#SBATCH --job-name unet
#SBATCH --mail-type END
#SBATCH -o slurm_%A.out

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_ROOT}"

source activate neuraltransport

export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

echo "Starting run at: `date`"
printenv
echo $TEMPDIR

DATA_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.data_root)')"
RUNS_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.runs_root)')"
CACHE_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.cache_root)')"
LOCAL_DIR="${CACHE_ROOT}/slurm/${SLURM_JOB_ID:?}/Carbontracker"
REMOTE_DIR="${DATA_ROOT}/Carbontracker"
RUN_DIR="${RUNS_ROOT}/transport_models/carbontracker_lowres/unet/unet_S_tsaf_specloss_2"
SCRIPT_PATH="${REPO_ROOT}/transport_models/carbontracker_lowres/unet/unet_S_tsaf_specloss_2/train.py"
mkdir -p "${RUN_DIR}"

for split in train val
do
    mkdir -p "${LOCAL_DIR}/${split}"
    for file in carbontracker_latlon5.625_l10_6h.zarr carbontracker_latlon5.625_l10_6h_stats.zarr 
    do
        echo "Copying $split $file"
        cp -r "${REMOTE_DIR}/${split}/${file}" "${LOCAL_DIR}/${split}/${file}"
    done
done


srun uv run python -u "${SCRIPT_PATH}" --data_path "${LOCAL_DIR}" # --rollout --only_pred --ckpt "best"

rm -rf "${LOCAL_DIR:?}"
