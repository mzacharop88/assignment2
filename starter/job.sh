#!/bin/bash -l
#SBATCH --job-name=readdata
#SBATCH --partition=rome
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# A first job: 16 processes of 2 cores each read their share of the data.
#   sbatch job.sh            then look at readdata-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1     # MPI's progress thread: 1 on, 0 off
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
srun ./readdata /mnt/apps/share/pds-data/mnist.mat
srun ./readdata personal 10000 -o $SCRATCH/knn-format-test.mat   # put your AEM here
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
