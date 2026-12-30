#!/bin/bash
#SBATCH --partition=gpu
#SBATCH -N 1
#SBATCH -J pywork
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=900Gb
#SBATCH -o test.log
#SBATCH -e test.err

set -e
start_ts=$(date +%s)
echo "start time: $(date +'%Y-%m-%d %H:%M:%S')" >> test.log

finish() {
    status=$?
    end_ts=$(date +%s)
    elapsed=$((end_ts - start_ts))
    days=$((elapsed / 86400))
    hh=$((elapsed / 3600 % 24))
    mm=$((elapsed / 60 % 60))
    ss=$((elapsed % 60))
    {
        echo "end time: $(date +'%Y-%m-%d %H:%M:%S')"
        printf "elapsed: %dd %02d:%02d:%02d\n" "$days" "$hh" "$mm" "$ss"
        echo "exit code: $status"
    } >> test.log
    exit "$status"
}
trap finish EXIT

export TMPDIR=/home/cuihx/scratch
export PYSCF_TMPDIR=/home/cuihx/scratch
export HDF5_USE_FILE_LOCKING=FALSE

module load GCC/11.1.0
module load CUDA/11.6

source activate gpu-dmet
export PYTHONPATH="$HOME/software/gpu4pyscf${PYTHONPATH:+:$PYTHONPATH}"
GPU_DIR=/home/cuihx/01LnDoped/02Ln_gpu
export PYTHONPATH="$GPU_DIR/AIMP-main:$GPU_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
python -u "$GPU_DIR/01input/main-aimp-ae.py" -i ./
