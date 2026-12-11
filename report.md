---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Roman Prokhorov
course: Artificial Intelligence · UCU
date: 2026-12-10
---

## Setup

I took 30% of every skill from `train.csv` as a validation split (457 problems, seed 42), and all numbers in this report are accuracy on it. The other 1,069 problems were used only as few-shot examples and as training data. No statement appears in more than one of train, validation and test.

Kaggle GPUs did not work for my account because phone verification failed, so everything ran on a laptop RTX 4060 with 8 GB of memory. A 4B model in 16-bit does not fit there. I loaded the weights in 4-bit (NF4) with bf16 compute, which also avoids the float16 overflow of Gemma. The reference numbers in the task were measured in full precision, so my text-only baselines are a little lower.

The model's number is turned into an exact fraction and written in the canonical format. In `train.csv` a non-integer answer is a decimal when the statement has a decimal number in it, and a fraction otherwise: `926 : 1000` gives `463/500`, but `1,012 : 1000` gives `0.001012`. With this rule all 1,526 train answers can be rebuilt from their values.

## Prompting

| Strategy | Gemma-3-4B | MamayLM-4B |
| --- | --- | --- |
| direct answer | 62.6% | 68.5% |
| chain-of-thought (CoT) | 79.0% | 77.7% |
| plan-then-solve | 74.2% | 79.2% |
| CoT, 3-shot | 89.7% | 89.7% |
| code (tool use) | 92.6% | 94.1% |
| code, 3-shot | 98.2% | 98.7% |
| code, 3-shot, self-consistency (5 samples, T=0.7) | – | 98.7% |
| vote of code + CoT + plan answers | 95.8% | 94.1% |

The CoT prompt asks the model to think step by step and to end with `Відповідь: <число>`. Plan-then-solve asks for a plan first and then one action per line. With the code prompt the model writes a short Python program, which I run in a separate process with a 5 second limit, and the last printed number is the answer. Here the model only gives the orders and Python carries them out. The 3-shot versions add three solved train-part problems of the same skill as earlier chat turns (the skill is given in test as well). Their solutions were written by Qwen3-4B and checked against the answers.

In text mode both models fail on the skills named in the task: long subtraction and division, decimals, GCD and LCM, rounding and reducing fractions. Writing the steps out can even make one-step problems worse. On `D-SUB` the direct answer is right in 67% of cases and CoT in 17%, with reasoning like "9,2 + 6,8: 9 + 6 = 15, 2 + 8 = 10, so 15,10". Direct answers in turn fail on problems with several steps (averages 28%, order of operations 11%). Plan-then-solve did not go "just as planned": it helps MamayLM a little and hurts Gemma.

With code, every arithmetic skill reaches 100%. The errors that are left come from reading the problem wrong, like `round(x)` without the place or `1 т = 100 ц`. Only 16 of the 102 CoT errors match the `typical_errors` from the data (the rest are slips in arithmetic), but 14 of 27 code errors do, mostly `cut_off` in rounding. Three examples of the same skill fix almost all of these. Different prompts make different mistakes, so for Gemma a vote of the code, CoT and plan answers (95.8%) is better than any single zero-shot prompt. For MamayLM the vote only equals code alone.

## Fine-tuning

The teacher model Qwen3-4B, with thinking turned off, wrote a program with the same code prompt for every train-part problem and for 1,740 synthetic problems. I kept a program only if it printed the correct answer: 1,058 of 1,069 (99.0%) and 1,726 of 1,740 (99.2%). The synthetic problems come from my own generators in `src/synth.py` (60 per skill, same kinds of statements with new numbers). Their answers are computed exactly, and a problem is dropped if its text is equal to a validation or test statement. The teacher never saw validation or test problems.

I fine-tuned MamayLM because it was better than Gemma with code. The method is QLoRA: the base model stays in 4-bit, and LoRA with rank 16 and alpha 32 is added to all attention and MLP projections. Training took 2 epochs with lr 2e-4 and a cosine schedule, the effective batch was 16, and the loss is counted only on the answer tokens. Training and inference use the zero-shot code prompt.

| MamayLM, code prompt | Training data | Greedy | One sample, T=0.7 |
| --- | --- | --- | --- |
| best prompting (3-shot) | – | 98.7% | 98.51% |
| + LoRA | 1,058 train-part programs | 100.0% | 99.69% |
| + LoRA | + 1,726 synthetic programs | 100.0% | 99.87% |
| + LoRA | + 258 more unit conversions | 100.0% | 99.91% |

All three adapters solve every validation problem, so fine-tuning beats the best prompting result. With 457 problems the 95% interval for 100% still goes down to 99.2%. Greedy accuracy cannot tell the adapters apart, so I also sampled 5 programs per problem at temperature 0.7 and counted the wrong ones. Synthetic data cuts them from 7 to 3 of 2,285, and the public leaderboard shows the same thing: 2 mistakes instead of 3. Most of these wrong samples were unit conversions. For the third adapter I took 270 more synthetic unit problems (`U-MASS`, `U-TIME`, `U-LEN`) that had been generated before but not used, and the teacher solved 258 of them. This adapter has 2 wrong samples, one in rounding and one in an equation, and none in units.

The adapter and its model card are on Hugging Face: [MunenNoKage/MamayLM-4B-uk-school-math-lora](https://huggingface.co/MunenNoKage/MamayLM-4B-uk-school-math-lora).

## Final model and submissions

The final model is MamayLM-4B with the third adapter, run on 4-bit weights with the zero-shot code prompt and greedy decoding. On 3 test problems like "Запиши в центнерах: 1 т 8 ц" it wrote no program and repeated the comment "1 тонна = 10 центнерів" until the token limit. So when a program gives no number, `src/retry.py` asks the model again with sampling (5 programs, T = 0.7), and the programs that ran vote. For these 3 problems all 5 samples agreed. No validation problem needed a retry.

| Submission | Model | Validation | Public LB |
| --- | --- | --- | --- |
| `submissions/03_mamay_sft_units_code.csv` | LoRA with unit conversions, retry | 100.0% | 0.99812 |
| `submissions/01_mamay_sft_synth_code.csv` | LoRA with synthetic data | 100.0% | 0.99812 |
| `submissions/02_mamay_sft_code.csv` | LoRA, train part only | 100.0% | 0.99719 |

I selected 03 as the final submission and 01 as the second one. They differ in one answer, the "1 т 8 ц" problem above. Their public scores are the same, so this problem must be in the private part of the test set.

## What did not work

My first code prompt told the model to use `Fraction` for fractions. After that the models used `Fraction` for everything, for example `Fraction(96, 52)` for 96 × 52 and `.quantize()` for rounding, and Qwen3-4B solved only 85.5% of the train part. When I asked for plain arithmetic with `math.gcd` and `math.lcm`, it went up to 99.0%.

Self-consistency did not help. A vote of 5 sampled programs with 3-shot code gives 98.7%, the same as greedy decoding, and it takes 5 times longer. With the fine-tuned model on test the vote did not change a single answer, because where the model is unsure, it is unsure in every sample.

Zero-shot CoT and plan-then-solve stayed under 80%. The models usually choose the right operations but lose a borrow in long arithmetic, a bit like counting 1000 − 7 in the head. The first LoRA training also ran out of the 8 GB, and I had to compute the loss only on answer positions to make it fit.

## How to run

Install with `pip install -r requirements.txt` (Python 3.12, CUDA GPU with 8 GB) and put the competition files in `data/`. `bash run_all.sh` runs every step in about 12 hours on an RTX 4060. Only the final model (the adapter path can also be the Hugging Face id):

```bash
python src/infer.py --model mamay --name mamay_sft_units --adapter outputs/lora/mamay_sft_units --strategies code --split test --max_tokens 384
python src/retry.py --tag mamay_sft_units__code__test --adapter outputs/lora/mamay_sft_units
python src/make_submission.py --tag mamay_sft_units__code_retry__test --out submissions/03_mamay_sft_units_code.csv
```

The notebooks are `01_eda` (data, answer format, split), `02_prompting` (results, accuracy per skill, errors) and `03_finetuning` (teacher data, training, comparison, retry, figures).

## Appendix

![Validation accuracy of all strategies](images/strategies.png)

![Accuracy per skill](images/skills.png)
