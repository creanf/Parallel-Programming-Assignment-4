#!/bin/bash -x
filename=$1
numel=$2
halo=$3

module load xl_r spectrum-mpi cuda 

mpirun -np $SLURM_NPROCS /gpfs/u/home/PCPG/PCPGcrnf/assignment4/$filename "$numel" "$halo"
