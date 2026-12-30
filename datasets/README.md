# Dataset layout

Run `python -m preprocess.language gsm8k` from the repository root, or supply a local file with `--source path/to/test.jsonl`. Use UTF-8 and one example per line. The input order determines the example index.

| File | Required fields |
| --- | --- |
| `gsm8k_test.jsonl`, `gsm8k_train.jsonl` | `q`, `gold` or the original `question`, `answer` before conversion |
| `svamp.jsonl` | `id`, `q`, `gold` in train-then-test order |
| `chartqa/val.parquet` | Official validation rows with image bytes, query and labels in their original order |
| `math500.jsonl` | `problem`, `answer`, `level` |
| `humaneval.jsonl` | `task_id`, `prompt`, `entry_point`, `test` |
| `mbpp.jsonl` | `task_id`, `prompt`, `test_list`, optional `test_imports` |
| `tabmwp/problems_test.json`, `tabmwp/problems_dev.json` | Official PromptPG question dictionaries |
| `uncode/reference_corpus_llada.json`, `uncode/reference_corpus_dream.json` | `num_token` and either `p_baseline_dict` or `token_frequency_dict` |

Use the sanitized MBPP test split. The first test is included in the prompt and all tests are used for scoring. HumanEval accepts a full function or a completion of the supplied prompt. Each program is evaluated once.

The TabMWP runner downloads missing question files from [PromptPG](https://github.com/lupantech/PromptPG/tree/5a1a52214521590b075f545b76a4f5ce666345e3/data/tabmwp) and verifies their Git blob IDs. For offline runs, place the official PNGs in `tabmwp/tables/` alongside the question files listed above. Online runs fetch missing images as needed. The split hashes and selection rules are in [preprocess/tabmwp.py](../preprocess/tabmwp.py). Selection uses the annotated solution to identify numeric question families. Only table content, title and question enter the prompt.

LEVIR-CC uses a separate working directory described in the [captioning guide](../runners/captioning/README.md).
