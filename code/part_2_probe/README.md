# Part 2: the Say-Know Gap probe pipeline

The headline number is the probe macro-F1 minus the verbal self-diagnosis macro-F1.

```
gen_diag.py        Stage 1 (GPU/vLLM)   k code samples + sandbox execution + verbal self-diagnosis -> full-field records
extract_hidden.py  Stage 2 (GPU/HF)     the same diagnostic prompt, forward pass only, all layers -> fp16 npy
train_probes.py    Stage 3 (CPU)        linear probe + every baseline + confound controls -> probe.json
cross_diag.py      RQ2   (GPU/vLLM)     model A verbally diagnoses model B's code
rq4_apply.py       RQ4   (CPU)          best-of-n pass@1 + the sandbox admission budget curve
plots.py           figures (CPU)        fig1-4 + the baseline table
prompts.py         shared prompt layer  verbal diagnosis and hidden-state extraction use one string (the key constraint)
run_2xh100.sh      pipeline driver      bash run_2xh100.sh [gen|hidden|probe|rq2|rq4|plot|all]
```

## Dependencies

GPU environment: `vllm`, `transformers`, `torch`, `datasets`
CPU environment: `scikit-learn`, `scipy`, `numpy`, `matplotlib`

## Data flow and artifacts

```
results/records/{model}__{data}.records.jsonl     sample level, all fields (source code, problem statement, reasoning,
                                                  finish_reason, avg_logprob, truncated)
${SCRATCH_ROOT}/hidden/             hidden states (fp16, about 0.5-3 GB per model and dataset)
  {enc}__{rec}.last.f16.npy        [N, n_layers, d]  last prompt token (main experiment)
  {enc}__{rec}.codemean.f16.npy    [N, n_layers, d]  mean pooling over the code block (robustness)
  {enc}__{rec}.promptmean.f16.npy  [N, n_layers, d]  mean pooling over the whole prompt (robustness)
  {enc}__{rec}.problemonly.f16.npy [P, n_layers, d]  difficulty floor (code hidden)
results/probes/{tag}.{pool}.probe.json            per-layer curve, gap, per-class gap, baselines
results/probes/{tag}.{pool}.oof.jsonl             out-of-fold p_pass of T2 (feeds RQ4)
results/cross/                                    RQ2 cross diagnosis
results/rq4/                                      RQ4 results
results/figures/                                  fig1-4 + table_baselines.md
```

## Design requirements mapped to implementations

| Requirement | Implementation |
|---|---|
| k>=5 samples per problem, temperature>0 | gen_diag `--k 5 --temperature 0.8`, one prompt with n=k |
| store code, reasoning, finish_reason | records carry every field including the problem statement, so downstream stages are self-contained |
| truncation confound | `--gen-max-tokens 4096`, finish_reason=length is marked truncated, and every downstream stage drops it by default |
| macro-F1 as the main metric | reported by gen_diag and by every task in train_probes |
| the diagnostic moment, one prompt | prompts.build_diag_prompt is the only construction point, shared by both stages |
| last token + code pooling, all layers | the last / codemean / promptmean of extract_hidden, with `--layer-stride`; one probe per layer, and the per-layer curve is fig3 |
| linear LR on T1/T2/T3 | train_probes, StandardScaler + LogisticRegression(balanced); `--backend torch` runs the same objective as LBFGS on GPU, an order of magnitude faster |
| GroupKFold by contest or problem | prompts.group_key, 5 folds, every metric out of fold |
| control 1, difficulty confound | the problemonly probe (floor) plus within-problem AUC (the gold version) |
| control 2, surface features | the same LR over code_len, line count, and TF-IDF |
| control 3, noise | the shuffled-label control |
| required baselines | ast.parse, avg_logprob, and verbal-confidence AUC, all in probe.json |
| RQ2 | cross_diag.py; the cross-model probe is extract_hidden --model A --records B followed by train_probes |
| RQ4 | rq4_apply.py, best-of-n (probe/conf/logprob/random/oracle) plus the sandbox budget curve |
| figures 1-4 and the table | plots.py |

## How to run (on 2x H100)

```bash
cd ${REPO_ROOT}/code/part_2_probe
bash run_2xh100.sh gen      # one night: 7 models x 2 datasets x 450 problems x k=5
bash run_2xh100.sh hidden   # half a day to a day
bash run_2xh100.sh probe    # CPU, a few hours (per layer x 5 folds x 3 tasks)
bash run_2xh100.sh rq2
bash run_2xh100.sh rq4
bash run_2xh100.sh plot
```

A small smoke test first is recommended, about 20 minutes:

```bash
python gen_diag.py --model Qwen/Qwen3-0.6B --data lcb --n 20 --k 3 --tp 1
python extract_hidden.py --model Qwen/Qwen3-0.6B \
  --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl --batch-size 4
python train_probes.py --tag Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__lcb \
  --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl --folds 3
python rq4_apply.py --oof results/probes/Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__lcb.last.oof.jsonl \
  --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl
python plots.py
```

## Notes

- Probe training defaults to sklearn on CPU; on a GPU node add `--backend torch`, whose objective is identical.
  On first use, run both backends over the smoke-test data and confirm the macro-F1 differs by less than 0.01.
  Note that the torch backend still needs sklearn, which supplies the CV splits, the metrics, and the TF-IDF baseline.
- gen_diag resumes by sample_id, so it can be interrupted with Ctrl-C and restarted at any time.
- The sandbox runs in parallel on CPU (`--sandbox-workers 16`), and k=5 makes the sample count 5 times that of part_1.
- extract_hidden uses left padding and left truncation, which keeps the last token aligned within a batch and never loses the moment before speaking.
- 32B: extract_hidden should use `--device-map auto --batch-size 2 --layer-stride 2`.
  The memory is dominated by output_hidden_states itself, so lower `--token-budget` further if it still does not fit.
- Preregistered hypotheses (for the write-up): (a) the per-class gap is largest on CE and RE (see fig2);
  (b) the trend of the gap against scale (see fig4).
- The bonus generation-time probe is not implemented and can be added when needed, by running a forward pass over
  the generated text (prompt+code) and reading the last code token, which is a very small change to extract_hidden.
