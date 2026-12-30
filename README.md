# Which Tokens Should Wait? Commitment Fragility in Parallel Diffusion Decoding

[Datasets](datasets/README.md) · [Configurations](configs) · [Decoding](models/ftg.py) · [Change captioning](runners/captioning/README.md)

![Fragile-Token Gate applied to the proposals of an entropy-bounded sampler](figures/framework.png)

## Abstract

A diffusion language model can fill several masked positions in one forward pass. A digit or a repeated token may look plausible in isolation and change once its neighbors are visible. The **Fragile-Token Gate (FTG)** lets those positions wait for more context.

- **Language decoding.** FTG filters the positions proposed by an entropy-bounded sampler. A digit or an adjacent repetition waits if its confidence is below the threshold. If every proposal is deferred, the most confident masked position is committed.
- **Visual reasoning.** For numerical questions, a single preview checks whether a weak digit changes after the other proposals become visible. For change captioning, a scene-level gate selects image pairs for additional visual evidence.

## A. Preparations

### 1. Datasets

| Benchmark | Evaluation split | Input |
| --- | --- | --- |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 1,319 test questions | Text |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 500 test questions | Text |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | 257 sanitized test problems | Python |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | 164 tasks | Python |
| [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) | 700 train + 300 test questions | Text |
| [TabMWP](https://github.com/lupantech/PromptPG) | 1,611 selected test questions | Text and image |
| [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) | 200 numerical validation questions | Image |
| [LEVIR-CC](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI) | 1,929 test pairs, including 964 changed pairs | Before and after images |

The supplementary GSM8K experiments use 1,319 examples sampled from the training split. Use `--split heldout` for this subset and `--split test` for the official test set. ChartQA is a validation study. See the [data guide](datasets/README.md) for input formats.

### 2. Create and activate the environment

Run the commands from the repository root. Model inference uses Linux and an NVIDIA GPU. The configuration preview and unit tests run on CPU.

```bash
conda create -n ftg python=3.11 pip -y
conda activate ftg
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -v
```

For TabMWP, ChartQA or captioning, also install `python -m pip install -r configs/vision-requirements.txt`. Caption scoring requires Java and the METEOR resources from `pycocoevalcap`.

### 3. Pretrained weights

Place the full model directories under `checkpoints/`, including the tokenizer, configuration and model code. The loaders use `trust_remote_code=True`. Use reviewed checkpoint revisions.

| Model directory | Configuration | Source |
| --- | --- | --- |
| `LLaDA-8B-Instruct` | [llada.json](configs/llada.json) | [GSAI-ML](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) |
| `Dream-v0-Instruct-7B` | [dream.json](configs/dream.json) | [Dream](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) |
| `LLaDA-1.5` | [llada15.json](configs/llada15.json) | [GSAI-ML](https://huggingface.co/GSAI-ML/LLaDA-1.5) |
| `SDAR-VL-Instruct-4B` | [tabmwp.json](configs/tabmwp.json), [chartqa.json](configs/chartqa.json) | [JetLM](https://huggingface.co/JetLM/SDAR-VL-Instruct-4B) |
| `Qwen3.5-4B` | [Captioning](runners/captioning/README.md) | [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B) |

Set `FTG_MODELS` to change the checkpoint root or pass `--checkpoint` for a single run. LLaDA automatically switches to 8-bit loading below 30 GB of GPU memory. Use BF16 for comparisons with BF16 runs.

## B. Run the experiments

### 1. Language decoding

Preview the configuration without weights or data. Then prepare GSM8K and compare EB-Sampler with FTG on the same questions.

```bash
python main.py --config configs/llada.json --dry-run
python -m preprocess.language gsm8k
python main.py --config configs/llada.json --task gsm8k --method eb --gamma 1
python main.py --config configs/llada.json --task gsm8k --method ftg --gamma 1 --tau 0.8
```

Use `--limit 5` for a short run and `--trace` to record per-step positions, tokens and confidence. Change the backbone or dataset independently.

```bash
python -m preprocess.language math500
python main.py --config configs/dream.json --task math500 --method ftg --gamma 3
python -m preprocess.language svamp
python main.py --config configs/llada15.json --task svamp --method ftg --gamma 10
python -m preprocess.language gsm8k --split train
python main.py --config configs/llada15.json --task gsm8k --split heldout
```

| Option | Meaning |
| --- | --- |
| `--gamma` | Entropy budget. The sampler stops before the sum of selected entropies minus their maximum exceeds this value. |
| `--tau` | FTG confidence cutoff. A token at the cutoff is retained. |
| `--method digit`, `repetition` | Use one fragility cue at a time. |
| `--method random`, `low` | Match the number of deferrals with random or lowest-confidence positions. |
| `--method fixed`, `threshold` | Commit four positions or use a confidence cutoff of 0.9. |
| `--method adas`, `uncode`, `pact` | Attention, frequency and set-level baselines. UNCODE requires [reference frequencies](datasets/README.md). PACT uses `--pact-tau` and a gap of eight. |
| `--method tacg`, `tacg_default`, `eb_tacg` | Task-specific TACG, default TACG and the EB history-gate adaptation, respectively. |

### 2. Code generation

MBPP and HumanEval execute generated Python. Use a dedicated, disposable evaluation host with Docker. Each program runs in a fresh container with networking disabled, a read-only filesystem and resource limits.

```bash
docker build -t ftg-eval -f configs/Dockerfile .
python -m preprocess.language mbpp
python -m preprocess.language humaneval
python main.py --config configs/llada.json --task mbpp
python main.py --config configs/dream.json --task humaneval
```

### 3. Tabular and visual reasoning

Use the [pinned TabMWP files](datasets/README.md) and place the ChartQA validation parquet file in `datasets/chartqa/val.parquet`. Each command pairs a parent policy with its FTG variant. Select `native`, `s2d2` or `tacg` as the parent.

```bash
python main.py --config configs/tabmwp.json --mode text
python main.py --config configs/tabmwp.json --mode image
python main.py --config configs/tabmwp.json --mode image --method s2d2
python main.py --config configs/chartqa.json --method tacg
```

FTG previews at most one numeric position per response. On verified S2D2 spans, only the last accepted token can wait. The default cutoff is 0.8. Use `--tau 0.95` to run the separate TACG sensitivity experiment.

### 4. Change captioning

```bash
python -m runners.captioning.grounding.prepare_data
python -m runners.captioning.grounding.train smoke
python -m runners.captioning.grounding.train grounded --epochs 5 --batch 4 --accum 2
python -m runners.captioning.grounding.evaluate grounded
```

The [captioning guide](runners/captioning/README.md) covers LoRA, the temporal adapter, scene review, Qwen transfer and common scoring. The captioning models require training. Language and table decoding use frozen checkpoints.

## C. Evaluation

Each run of `main.py` writes `config.json`, `predictions.jsonl` and `summary.json` under `outputs/`. Pass a fresh `--output` directory when repeating a run. Model weights, datasets, generated captions and experiment caches are excluded from the repository.

- Language runs report accuracy or pass@1 in percent and the mean number of forward evaluations (NFE).
- Table runs report paired scores, wins, losses, preview counts and NFE. SDAR counts prefill, cache writes and verification passes. The fields `off` and `on` denote the parent and parent with FTG.
- Captioning reports BLEU-4, ROUGE-L, METEOR and CIDEr on the full test set, the changed subset and the unchanged subset.

The [experiment matrix](configs/experiments.json) preserves the language runs across five suites. Each row specifies a configuration, task, method and optional budget or PACT threshold. The launcher prints commands by default. Add `--run` to execute them sequentially.

```bash
python -m runners.experiments main --model llada --task gsm8k
python -m runners.experiments hybrid --model dream --task math500
python -m runners.experiments llada15 --task svamp
```

The [diagnostic guide](runners/diagnostics/README.md) covers answer fields, counterfactual deferrals, value prediction and BBH arithmetic.

## Acknowledgments

We thank the authors of [ADAS](https://github.com/yusufsahin99/ADAS), [UNCODE](https://github.com/NEUIR/Uncode), [TACG](https://github.com/Clarence-CV/TACG-DLLM), [S2D2](https://github.com/phymhan/S2D2), PACT and SDAR-VL. See [third-party notices](third_party/README.md) for the code used here.
