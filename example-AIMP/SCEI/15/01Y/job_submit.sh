#!/bin/bash
#SBATCH -p cp4
#SBATCH -o testall.out
#SBATCH -J pyscf-test
#SBATCH -n 896

STATE_FILE="JobProcessing.state"
FINISH_FILE="/fs2/home/jiangh/members/ZhangT/JOBSTATE"

# doing job
touch "$STATE_FILE"
echo "Job Running at time" >> "$STATE_FILE"
date >> "$STATE_FILE"

#Task
python /fs2/home/jiangh/members/ZhangT/AIMP-main/SCEI_r_w.py -i ./

# when job finished
{
    echo "Job $SLURM_JOB_ID $SLURM_JOB_NAME Finished !"
    date
    pwd
} >> "$FINISH_FILE"

echo "Job Finished at time" >> "$STATE_FILE"
date >> "$STATE_FILE"