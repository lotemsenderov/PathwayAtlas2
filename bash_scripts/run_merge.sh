#!/bin/bash
#SBATCH --job-name=histology_subtype_analysis
#SBATCH --killable
#SBATCH --requeue
#SBATCH --time=48:00:00
#SBATCH --array=0-45
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --output=slurm_out/%x_%A_%a.log
###########SBATCH --gres=gg:g4:1

source /cs/labs/dina/ophirmil12/miniforge3/etc/profile.d/conda.sh

# Activate your specific Conda environment
conda activate project_env
umask 003

echo "Script Starting..."
# python -u p6A_calc_coverage_and_filter.py
# python -u p17_subtype_heatmaps.py
# python -u scatter_s2_vs_delta_means.py
# python -u p16_gene_level_cox.py
# python -u p13_cox_km_analysis.py $SLURM_ARRAY_TASK_ID
python -u p7_fdr_correction.py $SLURM_ARRAY_TASK_ID
# python -u p17_gene_set_permutation.py --n_workers ${SLURM_CPUS_PER_TASK:-16}

echo "Job completed."
