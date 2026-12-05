# Fixed shared-code scale experiment

This pipeline removes the largest comparability ambiguity in a model-size
curve: every target model diagnoses and encodes the exact same 400 generated
programs. The pool is drawn only from the Qwen3-8B and Llama-3.1-8B generations,
not from each target model's own generations.

## Non-negotiable invariants

1. `build_pool.py` fails closed unless all four LCB/Codeforces files are complete
   outputs of `relabel_stdio.py`. A development escape hatch exists, but its
   manifest is marked unsafe and every model runner rejects it.
2. A `(benchmark, problem_id)` occurs once at most. Selection is deterministic,
   outcome-stratified, balanced across benchmark/generator where feasible, and
   capped at five problems per source group (a Codeforces contest).
3. The only model-visible fields are `problem` and `code`. Generator identity,
   benchmark/source, group, label, and sample ids remain private provenance and
   are never formatted into a prompt.
4. Tokenization happens once in `prepare_prompts.py`. It saves the exact integer
   token ids and per-row SHA-256 hashes. vLLM receives those ids through
   `TokensPrompt`; HF receives the same ids as `input_ids`. Both runners validate
   the manifest, prompt-cache file, row order, and token hashes before loading a
   model. Thus prompt identity is checked after chat templating and truncation.
5. Probe layer selection is nested inside each outer test fold. Both levels use
   stratified grouped splits; groups are benchmark-prefixed source groups.

## Model registry

| index | target model | parameters (B) |
|---:|---|---:|
| 0 | Qwen/Qwen3-0.6B | 0.6 |
| 1 | Qwen/Qwen3-1.7B | 1.7 |
| 2 | Qwen/Qwen3-4B | 4 |
| 3 | Qwen/Qwen3-8B | 8 |
| 4 | Qwen/Qwen3-14B | 14 |
| 5 | Qwen/Qwen3-32B | 32 |
| 6 | meta-llama/Llama-3.2-1B-Instruct | 1 |
| 7 | meta-llama/Llama-3.2-3B-Instruct | 3 |
| 8 | meta-llama/Llama-3.1-8B-Instruct | 8 |
| 9 | meta-llama/Llama-3.3-70B-Instruct | 70 |

## Run order

After the four corrected files and their `*.summary.json` files exist:

```bash
cd ${REPO_ROOT}/code/part_2_probe

python3 shared_scale/build_pool.py
```

The default output is
`results/shared_scale/pool/shared_pool.jsonl` plus an auditable info file with
input hashes, relabel summaries, quotas, achieved strata, and the manifest hash.

For a small or medium model, run each stage as follows (do not launch hidden
extraction until the matching verbal job has materialized its prompt cache):

```bash
sbatch --export=ALL,SHARED_MODEL_INDEX=3 shared_scale/submit_verbal.sbatch
sbatch --export=ALL,SHARED_MODEL_INDEX=3 shared_scale/submit_hidden.sbatch
sbatch --export=ALL,SHARED_MODEL_INDEX=3 shared_scale/submit_probe.sbatch
```

For Qwen3-32B and Llama-3.3-70B, request multiple GPUs and match vLLM tensor
parallelism. HF hidden extraction uses `device_map=auto` over visible GPUs:

```bash
sbatch --gres=gpu:4 \
  --export=ALL,SHARED_MODEL_INDEX=9,SHARED_TP=4 \
  shared_scale/submit_verbal.sbatch

sbatch --gres=gpu:4 \
  --export=ALL,SHARED_MODEL_INDEX=9,SHARED_BATCH_SIZE=1 \
  shared_scale/submit_hidden.sbatch
```

Repeat indices 0 through 9. Slurm files are deliberately single-model wrappers:
resource requests for 0.6B and 70B differ too much for one wasteful array. No
script in this directory submits another job automatically.

Outputs are separated by stage:

```text
results/shared_scale/
  pool/       shared manifest and provenance
  prompts/    exact per-target-model input token ids and hashes
  verbal/     fresh verbal diagnoses
  hidden/     prompt-end features and token-hash metadata
  nested/     untouched outer-fold predictions and metrics
```

The paired probe-minus-verbal macro-F1 interval in each nested result uses a
source-group bootstrap. Scale plots should use the registry's `params_b` field
and show Qwen and Llama as separate family traces; do not interpret ten points
as ten independent model families.

