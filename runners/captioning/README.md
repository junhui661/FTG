# Change captioning on LEVIR-CC

Run all commands from the repository root. Set `FTG_MODELS` to the directory containing `SDAR-VL-Instruct-4B` and, for transfer, `Qwen3.5-4B`. Intermediate data, predictions and checkpoints go to `outputs/captioning/`. Set `FTG_CAPTIONS` to use a different directory.

## 1. Prepare the data

```bash
python -m pip install -r configs/vision-requirements.txt
python -m nltk.downloader wordnet
python -m runners.captioning.grounding.prepare_data
```

The preparation script uses `curl` to fetch the official LEVIR-MCI archive and checks its size and SHA-256 digest. For an offline installation, put the original ZIP at `grounding/data/levir.zip` under the captioning directory. The loader expects 6,815 training, 1,333 validation and 1,929 test pairs with five captions per pair.

## 2. Train and evaluate SDAR-VL

| Arm | Language LoRA | Temporal adapter | Grounding supervision |
| --- | :---: | :---: | :---: |
| `baseline` | Yes | No | No |
| `adapter_only` | Yes | Yes | No |
| `grounded` | Yes | Yes | Yes |

```bash
python -m runners.captioning.grounding.train smoke
for arm in baseline grounded adapter_only; do
  python -m runners.captioning.grounding.train "$arm" --epochs 5 --batch 4 --accum 2
  python -m runners.captioning.grounding.evaluate "$arm"
done
```

The smoke run checks gradients and generation on a synthetic image pair. Each training run selects `best.pt` by validation caption loss. For one registered image pair, use the earlier image first.

```bash
python -m runners.captioning.grounding.predict \
  outputs/captioning/grounding/grounded/best.pt before.png after.png --mask-out mask.png
```

## 3. Scene review and transfer

The [scene router](routing/scene_ftg.py) decides which pairs receive additional visual evidence. The [caption gate](gate/evaluate_gate.py) ranks alternatives from a frozen candidate pool. These are separate experiments from the adapter comparison above.

| Stage | Inputs and outputs |
| --- | --- |
| [Feature extraction](facts/features.py) | The grounded checkpoint produces ordered visual features for train, validation and test. |
| [Paired captions](crossfit/paired.py) | Reference splits, native captions and fact scores produce alternatives for train, calibration, validation and test. |
| [Local evidence](events/tiles.py) | Pair records and full-scene features produce coarse and zoomed tiles. |
| [Ranking](ranking/candidate_pool.py) | Candidate captions, event priors and visual scores populate the review pool. |
| [Transfer](transfer/apply_gate.py) | The frozen scene rule and caption gate review Qwen predictions. |

The source release excludes the original split manifests, caption pools, learned priors and feature caches. In particular, the validation selection reads `evidence/protocol.json`, and non-training tile extraction reads `crossfit/<split>_pairs/`. The following commands assume the corresponding upstream artifacts are available. Training the adapter alone does not create them.

```bash
python -m runners.captioning.facts.features train val test
python -m runners.captioning.routing.run_scene all
python -m runners.captioning.gate.candidate_data
python -m runners.captioning.gate.train_evidence prepare
python -m runners.captioning.gate.train_evidence train --kind zoom --objective caption --seed 1987 --fold 0
python -m runners.captioning.gate.evaluate_gate zoom caption 1987 0 test --primary
```

For Qwen, train and predict all three arms before running the comparison. Applying the frozen gate additionally requires the scene rule, event heads and candidate caches.

```bash
for arm in baseline adapter_only grounded; do
  python -m runners.captioning.qwen.run train "$arm"
  python -m runners.captioning.qwen.run predict "$arm"
done
python -m runners.captioning.qwen.score
python -m runners.captioning.transfer.apply_gate
```

## 4. Compare caption systems

Use a directory of per-image JSON files with `name` and `text` fields, a JSON mapping from filename to caption, or a JSONL file containing one record per pair. Append `#field` to select an arm, for example `'test_captions.json#Qwen'` or `'paired_captions.jsonl#baseline'`.

```bash
root=${FTG_CAPTIONS:-outputs/captioning}/grounding
refs=$(find "$root/data" -iname LevirCCcaptions.json -print -quit)
python -m runners.score_captions --references "$refs" \
  --system LoRA "$root"/baseline/predictions_* \
  --system Grounded "$root"/grounded/predictions_* \
  --output outputs/caption_scores.json
```

Use one prediction directory per system. If several checkpoints have been evaluated, specify the exact directory instead of the wildcard. The scorer checks coverage of all 1,929 filenames and reports the 964 changed pairs, 965 unchanged pairs and full test set. The common scorer uses the Java METEOR implementation. Training diagnostics use `NLTK_METEOR`, which has a different scoring procedure.
