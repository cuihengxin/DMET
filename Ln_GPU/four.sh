#!/bin/bash
#SBATCH --partition=GPUPublic
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=run-%j.log
set -e
source activate gpu-dmet-py311
export PYTHONPATH="$PWD/vendor:$PWD/AIMP-main:$PWD:$PYTHONPATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
python -u -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name']);import gpu4pyscf,pyscf;print(gpu4pyscf.__version__,pyscf.__version__);from src import AIMP3_DMET_SCEI"
export AIMP_DEVICE=gpu AIMP_BATCH=16
python -u main-aimp-ae.py "$@"
