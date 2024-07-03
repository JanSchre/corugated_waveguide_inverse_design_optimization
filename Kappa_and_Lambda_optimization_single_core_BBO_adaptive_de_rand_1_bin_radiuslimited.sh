#!/bin/bash
#SBATCH --partition=cfel
#SBATCH --time=03:00:00
#SBATCH --nodes=1
unset LD_PRELOAD
source /etc/profile.d/modules.sh
module purge
module load maxwell julia 
date
julia julia_single_core_setup.jl
mpiexec --mca opal_warn_on_missing_libcuda 0 -n 3 julia Kappa_and_Lambda_optimization_single_core_BBO_adaptive_de_rand_1_bin_radiuslimited.jl
date