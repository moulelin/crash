#!/bin/bash
# =====================================================================
# sbatch_family3.sbatch
# Dedicated batch job for the ONLY remaining AAAI supplementary experiment:
#   family3 (OLMo-2 1B/7B/13B/32B) -> tab_family3   [+ bootstrap CI refresh]
#
# Why sbatch instead of interactive execution:
#   family3 (gen+hidden+probe over 4 models incl. 32B) needs many hours.
#   This gives it a clean, independent
#   allocation. Fully resumable ([skip] gates + gen_diag sample_id dedup), so
#   if it hits the walltime just resubmit this same file.
#
# SUBMIT WITH:   sbatch sbatch_family3.sbatch
# DOUBLE-CHECK the two lines flagged below (account, --time) before submitting.
# =====================================================================
#SBATCH --job-name=saykno_family3
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/family3_sbatch_%j.out

cd ${REPO_ROOT}/code/part_2_probe

# Run the family3 pipeline INSIDE the vLLM apptainer container.
# run_family3_boot_2gpu.sh sets all env (HF_HOME, TMPDIR, TRITON_CACHE_DIR,
# CUDA_VISIBLE_DEVICES=0,1, ...), runs family3 on the 2 GPUs, and refreshes the
# bootstrap CI on CPU in parallel. It writes slurm_logs/DONE_family3_rc<N> on exit.
apptainer exec --nv \
    --overlay ${CONTAINER_OVERLAY}:ro \
    ${CONTAINER_SIF} \
    bash run_family3_boot_2gpu.sh
