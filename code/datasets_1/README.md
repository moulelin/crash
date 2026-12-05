# Local benchmark files

These files are not tracked in git because of their size (about 200 MB and 100 MB).

```
datasets_1/
  lcb_v6/test.json                 LiveCodeBench release v6, stdin/stdout problems
  codeforces_test/test.parquet     test split of open-r1/codeforces
```

## `lcb_v6/test.json`

Read by every stage that takes `--data lcb`. It is a JSON Lines file with one problem per line (131
problems). The loader (`code/part_1/common/data_loaders.py`, `load_lcb`) uses three fields:

| Field | Content |
| --- | --- |
| `idx` | integer problem index, the problem id becomes `lcb_{idx}` |
| `description` | problem statement |
| `tests` | JSON string holding `inputs`, `outputs` (lists of strings) and `time_limit` (seconds) |

Problems without `inputs` or `outputs` are skipped. A different path can be passed with `lcb_path`.

## `codeforces_test/test.parquet`

Only needed by `code/part_2_probe/relabel_stdio.py`, which relabels offline. The main pipeline loads
Codeforces from Hugging Face directly. To create the file:

```python
from datasets import load_dataset
load_dataset("open-r1/codeforces", split="test").to_parquet("codeforces_test/test.parquet")
```
