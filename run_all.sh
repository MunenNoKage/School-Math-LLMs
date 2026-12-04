#!/bin/bash
# All experiments in order. Run from the repository root, competition files in data/.
# About 12 hours on one RTX 4060 Laptop (8 GB). Every result is saved to outputs/.

set -e
export USE_HUB_KERNELS=NO PYTHONIOENCODING=utf-8
P=outputs/preds

# 1. Synthetic problems and few-shot source problems
python src/synth.py --per_skill 150 --use_per_skill 60
python src/data.py

# 2. Teacher programs and solutions (Qwen3-4B, no thinking), only checked ones are kept
python src/infer.py --model qwen4 --strategies code --split train extra --extra outputs/synth60.csv --max_tokens 512
python src/infer.py --model qwen4 --name qwen4fs --strategies cot code --split extra --extra outputs/fewshot_src.csv --max_tokens 768
python src/make_sft_data.py --preds $P/qwen4__code__train.parquet --out outputs/sft_train.csv
python src/make_sft_data.py --preds $P/qwen4__code__extra.parquet --out outputs/sft_synth.csv
python src/make_sft_data.py --preds $P/qwen4fs__cot__extra.parquet --out outputs/shots_cot.csv
python src/make_sft_data.py --preds $P/qwen4fs__code__extra.parquet --out outputs/shots_code.csv

# 3. Prompting on validation, both models
for M in mamay gemma; do
  python src/infer.py --model $M --strategies direct code cot plan --split val --max_tokens 512
  python src/infer.py --model $M --strategies code_fs --shots outputs/shots_code.csv --split val --max_tokens 512
  python src/infer.py --model $M --strategies cot_fs --shots outputs/shots_cot.csv --split val --max_tokens 512
done
python src/infer.py --model mamay --strategies code_fs --shots outputs/shots_code.csv --split val --n 5 --temperature 0.7 --max_tokens 384

# 4. LoRA fine-tuning of MamayLM: train part only, then train part + synthetic problems
python src/train_lora.py --model mamay --data outputs/sft_train.csv --out outputs/lora/mamay_sft
python src/train_lora.py --model mamay --data outputs/sft_train.csv outputs/sft_synth.csv --out outputs/lora/mamay_sft_synth

# Third adapter: unused synthetic unit conversions, the skills with most wrong samples
python src/synth.py --per_skill 150 --use_per_skill 60 --extra_skills U-MASS U-TIME U-LEN
python src/infer.py --model qwen4 --name qwen4units --strategies code --split extra --extra outputs/synth_extra.csv --max_tokens 512
python src/make_sft_data.py --preds $P/qwen4units__code__extra.parquet --out outputs/sft_units.csv
python src/train_lora.py --model mamay --data outputs/sft_train.csv outputs/sft_synth.csv outputs/sft_units.csv --out outputs/lora/mamay_sft_units

for A in mamay_sft mamay_sft_synth mamay_sft_units; do
  python src/infer.py --model mamay --name $A --adapter outputs/lora/$A --strategies code --split val
  python src/infer.py --model mamay --name $A --adapter outputs/lora/$A --strategies code --split val --n 5 --temperature 0.7 --max_tokens 256
done
python src/retry.py --tag mamay_sft_units__code__val --adapter outputs/lora/mamay_sft_units

# 5. Test predictions and submissions; failed programs are asked again with sampling
python src/infer.py --model mamay --name mamay_sft_units --adapter outputs/lora/mamay_sft_units --strategies code --split test --max_tokens 384
python src/retry.py --tag mamay_sft_units__code__test --adapter outputs/lora/mamay_sft_units
python src/make_submission.py --tag mamay_sft_units__code_retry__test --out submissions/03_mamay_sft_units_code.csv
python src/infer.py --model mamay --name mamay_sft_synth --adapter outputs/lora/mamay_sft_synth --strategies code --split test --max_tokens 384
python src/make_submission.py --tag mamay_sft_synth__code__test --out submissions/01_mamay_sft_synth_code.csv
python src/infer.py --model mamay --name mamay_sft --adapter outputs/lora/mamay_sft --strategies code --split test --max_tokens 384
python src/make_submission.py --tag mamay_sft__code__test --out submissions/02_mamay_sft_code.csv

# Self-consistency of the fine-tuned model on test (changed no answer, not used)
python src/infer.py --model mamay --name mamay_sft_synth --adapter outputs/lora/mamay_sft_synth --strategies code --split test --n 5 --temperature 0.7 --max_tokens 256
