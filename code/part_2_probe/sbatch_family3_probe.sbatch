#!/bin/bash
# =====================================================================
# sbatch_family3_probe.sbatch
# Probe-only tail job: train the OLMo-2 probes alone (gen and hidden are already done).
# SUBMIT WITH:  sbatch sbatch_family3_probe.sbatch
# Resumable (train_probes has [skip]); on timeout just resubmit the same file.
# =====================================================================
#SBATCH --job-name=saykno_f3probe
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/family3_probe_sbatch_%j.out

cd ${REPO_ROOT}/code/part_2_probe
apptainer exec --nv \
    --overlay ${CONTAINER_OVERLAY}:ro \
    ${CONTAINER_SIF} \
    bash run_family3_probe_only.sh
