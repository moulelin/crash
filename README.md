# A Runtime-Error Rank–Decision Gap in Code LLMs

Code for the AAAI-27 paper.

## Layout

```
code/part_1/          verbal diagnosis, one backend per directory
code/part_2_probe/    generation, hidden states, probes, analyses (see its README)
code/datasets_1/      local benchmark files go here (see its README)
env.sh                paths, edit and source it first
```

## Setup

```bash
pip install -r requirements.txt
source env.sh
```

Llama and Gemma need `HF_TOKEN`. Codeforces and BigCodeBench load from Hugging Face; LiveCodeBench v6
is a local file, described in `code/datasets_1/README.md`.

## Run

Smoke test, about 20 minutes on one GPU:

```bash
cd code/part_2_probe
python gen_diag.py --model Qwen/Qwen3-0.6B --data lcb --n 20 --k 3 --tp 1
python extract_hidden.py --model Qwen/Qwen3-0.6B \
  --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl --batch-size 4
python train_probes.py --tag Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__lcb \
  --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl --folds 3
```

Full pipeline:

```bash
bash run_qwen_scale.sh gen      # programs + sandbox labels + verbal diagnosis
bash run_qwen_scale.sh hidden   # hidden states
bash run_qwen_scale.sh probe    # probes and baselines
bash run_qwen_scale.sh scale    # aggregation
```

Use `run_llama_scale.sh` for Llama and `run_family3_scale.sh` for OLMo-2 and Gemma. Interrupted runs
resume. For SLURM, set `--account` and `--partition` in the `sbatch_*` / `submit_*` files.

## Notes

- Results, logs, and hidden states are not included; the scripts regenerate them.
- The script that built the original rewrite / crash-mutation pairs is not included. The
  edit-distance-matched control (`mut_build.py`, `mut_probe.py`) is.

## License

MIT, see `LICENSE`.
