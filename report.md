---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Roman Prokhorov
course: Artificial Intelligence · UCU
date: 2026-12-03
---

## Setup

**Validation.** 30% of every skill from `train.csv` (457 problems, seed 42) is the validation split, and every number below is measured on it. The other 1,069 problems are used only for few-shot examples and training data. No statement is shared between train, validation and test.

**Hardware.** Kaggle GPUs were not available for my account (phone verification), so everything ran on a laptop RTX 4060 with 8 GB. A 4B model in 16-bit does not fit, so the weights are loaded in 4-bit (NF4) with bf16 compute, which also avoids the float16 overflow of Gemma. Generation is batched greedy decoding with `transformers`. The reference numbers in the task are in full precision, so my text-only baselines are a bit lower.

**Answer format.** The model output is turned into an exact fraction and written back in the canonical format. A non-integer answer is a decimal when the statement contains a decimal number, otherwise a fraction (`926 : 1000` → `463/500`, but `1,012 : 1000` → `0.001012`). This rule rebuilds all 1,526 train answers from their values.

## Prompting

| Strategy | Gemma-3-4B | MamayLM-4B |
| --- | --- | --- |
| direct answer | 62.6% | 68.5% |
| chain-of-thought (CoT) | 79.0% | 77.7% |
| plan-then-solve | 74.2% | 79.2% |
| CoT, 3-shot | 89.7% | 89.7% |
| code (tool use) | 92.6% | 94.1% |
| code, 3-shot | 98.2% | **98.7%** |
| code, 3-shot, self-consistency (5 samples, T=0.7) | – | 98.7% |
| vote of code + CoT + plan answers | 95.8% | 94.1% |

**CoT** asks to think step by step and to finish with `Відповідь: <число>`. **Plan-then-solve** asks for a plan first, then one action per line. **3-shot** adds 3 solved problems of the *same skill* (the skill is given in test too) as earlier chat turns; their solutions were written by Qwen3-4B for train-part problems and checked against the answers. In **code** mode the model writes a short Python program, we run it in a separate process (5 s limit) and read the last printed number. The model only gives the orders, and Python carries them out.

**Analysis.** In text mode both models fail where the task says: long subtraction and division, decimals, GCD/LCM, rounding, reducing fractions (MamayLM CoT: 17% on decimal subtraction, 39% on column subtraction). Step-by-step text even hurts one-step skills: on `D-SUB` the direct answer is right in 67% of cases and CoT only in 17%, with reasoning like "9,2 + 6,8: 9 + 6 = 15, 2 + 8 = 10, so 15,10". Direct answers, in turn, fail on multi-step skills (averages 28%, order of operations 11%). Plan-then-solve did not go "just as planned": it helps MamayLM a little and hurts Gemma.

With code all arithmetic skills reach 100%. The remaining errors are about understanding: `round(x)` without the place, `1 т = 100 ц`, numerator vs denominator. Only 16 of 102 CoT errors are among the `typical_errors` of the data (the rest are arithmetic slips), but 14 of 27 code errors are, mostly `cut_off` in rounding. Three examples of the same skill fix almost all of them. Different prompts make different mistakes, so for Gemma a vote of code, CoT and plan answers beats every single zero-shot prompt (95.8%); for MamayLM it only equals code alone.

## Fine-tuning

**Data.** The teacher Qwen3-4B (no thinking) wrote a program with the same `code` prompt for every train-part problem and for 1,740 synthetic problems. A program is kept only if it prints the correct answer: 1,058 of 1,069 (99.0%) and 1,726 of 1,740 (99.2%). The synthetic problems come from my own generators (`src/synth.py`, 60 per skill): the same kinds of statements with new numbers, plus a few new templates. Their answers are computed exactly, and a problem is dropped if its text equals a validation or test statement. The teacher never sees validation or test problems.

**Training.** QLoRA on MamayLM (better than Gemma in code mode): 4-bit base, LoRA rank 16 (alpha 32) on all attention and MLP projections, 2 epochs, lr 2e-4 with a cosine schedule, effective batch 16, loss only on the answer tokens. Training and inference use the zero-shot `code` prompt, so no examples are needed.

| MamayLM, code prompt | Training data | Greedy | One sample, T=0.7 |
| --- | --- | --- | --- |
| best prompting (3-shot) | – | 98.7% | 98.51% |
| + LoRA | 1,058 train-part programs | **100.0%** | 99.69% |
| + LoRA | + 1,726 synthetic programs | **100.0%** | 99.87% |
| + LoRA | + 258 more unit conversions | **100.0%** | **99.91%** |

All adapters solve every validation problem with the short prompt, so fine-tuning beats the best prompting result, and the last few-shot errors (tonnes vs centners, minutes turned into seconds) are gone. With 457 problems a 95% interval for 100% still goes down to 99.2%. Greedy accuracy cannot separate the adapters, so I also counted wrong single sampled programs (temperature 0.7, 5 per problem). Synthetic data cuts them from 7 to 3 of 2,285, and the public leaderboard agrees: 2 mistakes instead of 3. Most of these wrong samples were unit conversions, so the third adapter got 270 more synthetic unit problems (`U-MASS`, `U-TIME`, `U-LEN`) that were generated but not used before; the teacher solved 258 of them. Its 2 wrong samples are in rounding and an equation, none in units.

Adapter with model card: [MunenNoKage/MamayLM-4B-uk-school-math-lora](https://huggingface.co/MunenNoKage/MamayLM-4B-uk-school-math-lora).

## Final model and submissions

The final model is MamayLM-4B + the third adapter: zero-shot `code` prompt, greedy decoding, 4-bit weights, the printed number written in the canonical format. On 3 test problems ("Запиши в центнерах: 1 т 8 ц") it wrote no program at all and repeated the comment "1 тонна = 10 центнерів" until the token limit. So when a program gives no number, `src/retry.py` asks the model again with sampling (5 programs, T = 0.7), and the programs that ran vote. Here all 5 agreed every time. No validation problem needed a retry, and every test problem got an answer from a program.

| Submission | Model | Validation | Public LB |
| --- | --- | --- | --- |
| `submissions/03_mamay_sft_units_code.csv` (selected, final) | LoRA with unit conversions, retry | 100.0% | – |
| `submissions/01_mamay_sft_synth_code.csv` (selected) | LoRA with synthetic data | 100.0% | 0.99812 |
| `submissions/02_mamay_sft_code.csv` | LoRA, train part only | 100.0% | 0.99719 |

Files 01 and 03 differ in one answer, the "1 т 8 ц" problem above.

## What did not work

- **The first code prompt** said "use Fraction for fractions". The models then used `Fraction` everywhere: `Fraction(96, 52)` for 96 × 52, `.quantize()` for rounding. Qwen3-4B solved only 85.5% of the train part. Asking for plain arithmetic and `math.gcd`/`math.lcm` gave 99.0%.
- **Self-consistency** on top of 3-shot code: the vote of 5 sampled programs gives 98.7%, the same as greedy decoding, for 5× the time. With the fine-tuned model on test the vote did not change a single answer: where the model is unsure, it is unsure in every sample.
- **Zero-shot CoT and plan-then-solve** stayed below 80%: the models know *what* to do, but lose borrows in long arithmetic, like 1000 − 7 done in the head.
- **Memory.** Long generation runs and the first LoRA training ran out of the 8 GB and had to be restarted with smaller batches and a lighter loss computation.

## How to run

Python 3.12, a CUDA GPU with 8 GB, `pip install -r requirements.txt`, competition files in `data/`. `bash run_all.sh` runs every step in order (about 12 hours on an RTX 4060). The final model alone (the adapter path can also be the Hugging Face id):

```bash
python src/infer.py --model mamay --name mamay_sft_units --adapter outputs/lora/mamay_sft_units --strategies code --split test --max_tokens 384
python src/retry.py --tag mamay_sft_units__code__test --adapter outputs/lora/mamay_sft_units
python src/make_submission.py --tag mamay_sft_units__code_retry__test --out submissions/03_mamay_sft_units_code.csv
```

Notebooks: `01_eda` (data, answer format, split), `02_prompting` (results, per-skill accuracy, errors), `03_finetuning` (teacher data, training, comparison, retry, figures).

## Appendix

![Validation accuracy of all strategies](images/strategies.png)

![Accuracy per skill](images/skills.png)
