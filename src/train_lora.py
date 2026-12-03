"""LoRA fine-tuning (SFT) of Gemma-3-4B / MamayLM on verified teacher solutions.

The base model is loaded in 4 bits (QLoRA), so training fits an 8 GB GPU.
Loss is computed only on the answer of the assistant, not on the prompt.

Usage:
    python src/train_lora.py --model mamay --data outputs/sft_train.csv --out outputs/lora/mamay_sft
    python src/train_lora.py --model mamay --data outputs/sft_train.csv outputs/sft_synth.csv --out outputs/lora/mamay_sft_synth
"""

import argparse
import json
import math
import random
import time
from collections.abc import Iterator

import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from engine import GPU_MEMORY_SHARE, MODELS
from prompts import build_chat


def encode(tokenizer, statement: str, solution: str, strategy: str, max_len: int) -> dict:
    """Token ids of prompt + solution, labels are -100 on the prompt part."""
    chat = build_chat(statement, strategy)
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        chat + [{"role": "assistant", "content": solution}], tokenize=False
    )

    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = tokenizer(full, add_special_tokens=False).input_ids[:max_len]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels[:len(full_ids)]}


def answer_loss(model, ids: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the answer tokens only.

    The vocabulary of Gemma has 262k tokens, so logits for every position of a batch take
    almost 1 GB. Here the head is applied only where the label is known.
    """
    base = model.get_base_model()
    hidden = base.model(
        input_ids=ids,
        attention_mask=mask,
        token_type_ids=torch.zeros_like(ids),
    ).last_hidden_state

    targets = labels[:, 1:]
    keep = targets != -100
    logits = base.lm_head(hidden[:, :-1][keep]).float()
    return F.cross_entropy(logits, targets[keep])


def batches(examples: list[dict], batch_size: int, pad_id: int, seed: int) -> Iterator[tuple[torch.Tensor, ...]]:
    """Shuffle, pad on the right and yield tensors."""
    random.Random(seed).shuffle(examples)
    for i in range(0, len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        width = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), width), pad_id)
        labels = torch.full((len(chunk), width), -100)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, e in enumerate(chunk):
            n = len(e["input_ids"])
            ids[j, :n] = torch.tensor(e["input_ids"])
            labels[j, :n] = torch.tensor(e["labels"])
            mask[j, :n] = 1
        yield ids, labels, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mamay")
    parser.add_argument("--data", nargs="+", required=True, help="csv files with statement, solution")
    parser.add_argument("--strategy", default="code", help="prompt template used in training and inference")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_SHARE)
    path = MODELS.get(args.model, args.model)

    # Data
    tokenizer = AutoTokenizer.from_pretrained(path)
    data = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in args.data])
    examples = [encode(tokenizer, s, sol, args.strategy, args.max_len)
                for s, sol in zip(data["statement"], data["solution"])]
    print(f"{len(examples)} examples, mean length {sum(len(e['input_ids']) for e in examples) / len(examples):.0f} tokens")

    # Model: 4-bit base + LoRA on the attention and MLP layers of the language model
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        ),
        device_map="cuda:0",
        attn_implementation="eager",
    )
    # Gradient checkpointing saves memory; the other weights stay in bf16 (no upcast to fp32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Optimization
    steps_per_epoch = math.ceil(len(examples) / (args.batch * args.accum))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)

    log = []
    step, start = 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        running, count = 0.0, 0
        for i, (ids, labels, mask) in enumerate(batches(examples, args.batch, tokenizer.pad_token_id, args.seed + epoch)):
            loss = answer_loss(model, ids.cuda(), labels.cuda(), mask.cuda())
            (loss / args.accum).backward()
            running += loss.item()
            count += 1

            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                if step % 10 == 0:
                    loss = running / count
                    log.append({"step": step, "epoch": epoch, "loss": loss})
                    print(f"step {step}/{total_steps} loss {loss:.4f} {time.time() - start:.0f} s", flush=True)
                    running, count = 0.0, 0

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    with open(f"{args.out}/train_log.json", "w") as f:
        json.dump({"args": vars(args), "examples": len(examples), "log": log,
                   "minutes": (time.time() - start) / 60}, f, indent=1)
    print(f"saved to {args.out}, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
