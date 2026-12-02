"""Run a model with one or more prompting strategies and save the answers.

Examples:
    python src/infer.py --model mamay --strategies direct cot code --split val
    python src/infer.py --model gemma --strategies code_fs --shots outputs/teacher_code.csv --split val
    python src/infer.py --model mamay --strategies code_fs --n 8 --temperature 0.7 --split val test
    python src/infer.py --model mamay --adapter outputs/lora/mamay_code --strategies code --split val test

Output: outputs/preds/<name>__<strategy>__<split>.parquet with the raw replies and the voted answer.
"""

import argparse
import json
import time
from collections import Counter

import pandas as pd

from data import OUT_DIR, accuracy, extract_answer, format_answer, load_split, to_fraction
from prompts import build_chat, is_code_strategy, pick_shots
from engine import make_engine
from tools import extract_code, printed_to_fraction, run_many


def answers_for_replies(replies: list[list[str]], statements: list[str], code_strategy: bool) -> list[list[str | None]]:
    """Answers for every reply; programs of all replies are run in parallel."""
    flat = [(i, rep) for i, reps in enumerate(replies) for rep in reps]
    values = [None] * len(flat)

    if code_strategy:
        codes = [extract_code(rep) for _, rep in flat]
        printed = run_many(codes)
        values = [printed_to_fraction(p) for p in printed]

    answers = [[] for _ in replies]
    for (i, rep), value in zip(flat, values):
        if value is None:
            raw = extract_answer(rep.split("</think>")[-1])
            value = to_fraction(raw) if raw else None
        answers[i].append(format_answer(value, statements[i]) if value is not None else None)
    return answers


def vote(answers: list[str | None]) -> str:
    """Self-consistency: the most frequent answer among the samples ("0" if none)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return "0"
    return Counter(valid).most_common(1)[0][0]


def make_chats(df: pd.DataFrame, strategy: str, shots_pool: pd.DataFrame | None, k: int) -> list[list[dict]]:
    """Chats for every problem; few-shot strategies take k solved problems of the same skill."""
    chats = []
    for i, row in enumerate(df.itertuples()):
        shots = None
        if strategy.endswith("_fs"):
            shots = pick_shots(shots_pool, row.skill, k, seed=i, exclude_id=row.id)
        chats.append(build_chat(row.statement, strategy, shots))
    return chats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", default=None, help="name in output files, model name by default")
    parser.add_argument("--strategies", nargs="+", required=True)
    parser.add_argument("--split", nargs="+", default=["val"], help="val, test, train")
    parser.add_argument("--shots", default=None, help="csv with solved train problems for few-shot")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder")
    parser.add_argument("--backend", default="hf", help="hf (transformers) or vllm")
    parser.add_argument("--quant", default="4bit", help="4bit or none, for the hf backend")
    parser.add_argument("--extra", default=None, help="csv with extra problems, used as split 'extra'")
    parser.add_argument("--limit", type=int, default=None, help="only the first rows, for a quick check")
    args = parser.parse_args()

    name = args.name or args.model.split("/")[-1]
    train, val, test = load_split()
    splits = {"train": train, "val": val, "test": test}
    shots_pool = pd.read_csv(args.shots, dtype=str, keep_default_na=False) if args.shots else None

    if args.extra:
        splits["extra"] = pd.read_csv(args.extra, dtype=str, keep_default_na=False)

    options = {"quant": args.quant} if args.backend == "hf" else {}
    engine = make_engine(args.backend, args.model, args.adapter, **options)
    out_dir = OUT_DIR / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.split:
        df = splits[split].head(args.limit) if args.limit else splits[split]

        for strategy in args.strategies:
            start = time.time()
            chats = make_chats(df, strategy, shots_pool, args.k)
            code = is_code_strategy(strategy)
            replies = engine.generate(chats, args.n, args.temperature, args.max_tokens, args.thinking,
                                      stop=["```\n"] if code else None)
            answers = answers_for_replies(replies, df["statement"].tolist(), code)

            result = df[["id", "skill", "statement"] + (["answer"] if "answer" in df else [])].copy()
            result["replies"] = [json.dumps(r, ensure_ascii=False) for r in replies]
            result["answers"] = [json.dumps(a, ensure_ascii=False) for a in answers]
            result["pred"] = [vote(a) for a in answers]

            tag = f"{name}__{strategy}" + (f"_sc{args.n}" if args.n > 1 else "") + f"__{split}"
            result.to_parquet(out_dir / f"{tag}.parquet", index=False)

            minutes = (time.time() - start) / 60
            if "answer" in result:
                acc = accuracy(result["pred"], result["answer"])
                print(f"{tag}: accuracy {acc:.4f} on {len(result)} rows, {minutes:.1f} min", flush=True)
            else:
                print(f"{tag}: {len(result)} rows, {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
