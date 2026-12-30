# Decoding diagnostics

Prepare the complete GSM8K training split once with `python -m preprocess.language gsm8k --split train`. The development sample uses 500 sorted indices from a seed-zero permutation. The 1,319 held-out indices start at offset 1,000 of that permutation.

## Answer fields

These commands use the default output names for the EB trajectories. The consistency probe uses a 150-question subset. The calibration probe defaults to 100 questions.

```bash
for config in llada dream; do
  python main.py --config "configs/$config.json" --split train --method eb --gamma 1
done
for model in llada8b dream7b; do
  python -m runners.diagnostics.probe --model "$model" --mode cons --gamma 1
  python -m runners.diagnostics.probe --model "$model" --mode calib --gamma 10
done
python -m runners.diagnostics.answer_field
```

The report in `outputs/answer_field.json` includes replay mismatches and counts for tokens inside and outside the final boxed answer.

## Counterfactual deferrals

```bash
python -m runners.diagnostics.counterfactuals --model llada8b \
  --train datasets/gsm8k_train.jsonl --out outputs/forks
python -m runners.diagnostics.summarize_forks outputs/forks
```

## Value prediction

The value study first reads the FTG development trajectories. It fits the predictor on 400 development questions and evaluates on a disjoint set of 300 training questions.

```bash
python main.py --config configs/llada.json --split train --method ftg --gamma 10
python -m runners.diagnostics.value_prediction \
  --train datasets/gsm8k_train.jsonl --out outputs/value
```

## Additional arithmetic evaluation

The BBH runner expects the original 250-question arithmetic file at `datasets/bbh.json` and checks its digest before inference. The summary uses paired bootstrap resampling and interpolates only within the observed NFE range.

```bash
python -m runners.diagnostics.bbh llada8b
python -m runners.diagnostics.bbh dream7b
python -m runners.diagnostics.summarize_bbh
```
