---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
license: gemma
language:
- uk
tags:
- lora
- math
- tool-use
---

# MamayLM-4B LoRA for grade-5 math in Ukrainian (program-of-thought)

A LoRA adapter for [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0).
Given a grade-5 math word problem in Ukrainian, the model writes a short Python program;
the program is executed and its printed number is the answer.
Made for the UCU AI 2026 homework "Ukrainian School Math with Small LLMs" (Kaggle).

## Training data

- **Problems**: 1,069 problems of the train part of the competition data (the other 457 are kept for validation)
  and {N_SYNTH} synthetic problems made by our own generators for the 29 skills (exact answers computed by code,
  statements that repeat validation or test problems are removed).
- **Solutions**: written by the teacher model Qwen3-4B (no thinking mode) with the same prompt.
  Every program was executed and kept only if it printed the correct answer
  ({N_TRAIN} train-part programs, {N_SYNTH_OK} synthetic programs).

## Training setup

- QLoRA: base model in 4-bit NF4, bf16 compute, LoRA rank 16, alpha 32, dropout 0.05,
  on q, k, v, o, gate, up, down projections of the language model.
- 2 epochs, AdamW, learning rate 2e-4 with cosine schedule, effective batch 16, max length 768 tokens.
- Loss only on the assistant answer. One RTX 4060 Laptop GPU (8 GB), {MINUTES} minutes.

## Validation accuracy (457 problems from train.csv, same split for all runs)

{RESULTS}

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16", device_map="cuda")
model = PeftModel.from_pretrained(model, "{REPO}")
tokenizer = AutoTokenizer.from_pretrained(base)
```

The prompt template, code execution and answer formatting are in the repository: {GITHUB}
