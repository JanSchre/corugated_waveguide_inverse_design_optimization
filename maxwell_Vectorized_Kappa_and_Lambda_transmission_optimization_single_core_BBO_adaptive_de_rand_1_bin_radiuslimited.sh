#!/bin/bash
#SBATCH --partition=maxcpu
#SBATCH --time=010:00:00
#SBATCH --nodes=1
unset LD_PRELOAD
source /etc/profile.d/modules.sh
module purge
module load maxwell julia 
date
julia julia_single_core_setup.jl
julia maxwell_Vectorized_Kappa_and_Lambda_transmission_optimization_single_core_BBO_adaptive_de_rand_1_bin_radiuslimited.jl
date