#!/bin/bash
#SBATCH --partition=work
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240000
#SBATCH --job-name=obspack_create_dataset
#SBATCH --mail-type=END
#SBATCH -o Obspack_create_dataset_%A.out

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_ROOT}"

source activate neuraltransport

export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

echo "Starting Obspack dataset creation job at $(date)"
env -u OBSPACK_URL printenv

# Set variables
DATA_ROOT="$(uv run python -c 'from carbonbench_common.config import load_config; print(load_config().storage.data_root)')"
SAVE_DIR="${DATA_ROOT}"
FREQ="6h"
: "${OBSPACK_URL:?Set OBSPACK_URL to the temporary URL obtained from the ObsPack download form}"
echo "Frequency: $FREQ"

SCRIPT_DIR="${REPO_ROOT}/data"

# Run the pipeline
srun uv run python -u "${SCRIPT_DIR}/create_obspack_dataset.py" \
    --save_dir "$SAVE_DIR" \
    --freq "$FREQ" \
    --obspack-url "$OBSPACK_URL"

echo "Finished Obspack dataset creation at: $(date)"
