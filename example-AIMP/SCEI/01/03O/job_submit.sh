#!/bin/bash
#SBATCH -p cp4
#SBATCH -o testall.out
#SBATCH -J pyscf-test
#SBATCH -n 224

#Task
python /fs2/home/jiangh/members/ZhangT/AIMP-main/SCEI_w.py -i ./

