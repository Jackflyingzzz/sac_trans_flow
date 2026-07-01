#!/bin/bash
#PBS -l walltime=72:00:00
#PBS -l select=1:ncpus=64:mem=100gb

# If run no CPU, remove 'ngpus' and 'gpu_type' from above 


cd $PBS_O_WORKDIR

# Cluster Environment Setup
#module load anaconda3/personal
eval "$(~/anaconda3/bin/conda shell.bash hook)"
source activate fenicsproject_tqc


export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# Run the python code
python3 train_flow.py --task cyl2_y3_drag --mode informed --config flow_config_cluster.yml

echo "Launched training!"

exit 0
