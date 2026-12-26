#!/bin/bash
#SBATCH -p cp6bm
#SBATCH -o testall.out
#SBATCH -J pyscf-test
#SBATCH -n 56


start=$(date +%s)
echo "Job started on $(date)"


#Task
python /fs2/home/jiangh/members/ZhangT/AIMP-main/main_AIMP_PT2_SCEI_opt.py -i ./


end=$(date +%s)
echo "Job finished on $(date)"
echo "Elapsed time: $((end - start)) seconds"