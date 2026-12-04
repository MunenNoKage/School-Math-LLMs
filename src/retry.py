"""Ask the model again where its program did not give a number.

Sometimes a greedy reply has no working program: the code crashes, prints nothing,
or the model repeats one comment until the token limit and never writes code.
For these problems the model gets the same prompt again with sampling, and the
answers of the programs that ran are voted. If no program runs, the old answer stays.

Usage: python src/retry.py --tag mamay_sft_units__code__test --adapter outputs/lora/mamay_sft_units
Output: outputs/preds/<name>__<strategy>_retry__<split>.parquet
"""

import argparse
import json
from collections import Counter
from fractions import Fraction

import pandas as pd
import torch

from analysis import PRED_DIR, load_run
from data import accuracy, format_answer
from engine import HFEngine
from infer import make_chats
from tools import extract_code, printed_to_fraction, run_many


def program_values(replies: list[str]) -> list[Fraction | None]:
    """Number printed by the program of every reply, None if there is none."""
    printed = run_many([extract_code(reply) for reply in replies])
    return [printed_to_fraction(p) for p in printed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="greedy run, e.g. mamay_sft_units__code__test")
    parser.add_argument("--model", default="mamay")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--shots", default=None, help="csv with solved problems for few-shot strategies")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name, strategy, split = args.tag.split("__")
    run = load_run(args.tag)
    values = program_values([json.loads(r)[0] for r in run["replies"]])
    failed = [i for i, value in enumerate(values) if value is None]
    print(f"{len(failed)} of {len(run)} programs gave no number", flush=True)

    run["retry_answers"] = json.dumps([])
    if failed:
        torch.manual_seed(args.seed)
        shots = pd.read_csv(args.shots, dtype=str, keep_default_na=False) if args.shots else None
        engine = HFEngine(args.model, adapter=args.adapter)

        problems = run.iloc[failed]
        chats = make_chats(problems, strategy, shots, k=3)
        replies = engine.generate(chats, args.n, args.temperature, args.max_tokens, stop=["```\n"])

        for i, row_replies in zip(failed, replies):
            statement = run.at[i, "statement"]
            answers = [format_answer(v, statement) for v in program_values(row_replies) if v is not None]
            run.at[i, "retry_answers"] = json.dumps(answers, ensure_ascii=False)
            if answers:
                run.at[i, "pred"] = Counter(answers).most_common(1)[0][0]
            print(f"  {run.at[i, 'id']}: {answers} -> {run.at[i, 'pred']}", flush=True)

    out = PRED_DIR / f"{name}__{strategy}_retry__{split}.parquet"
    run.to_parquet(out, index=False)
    if "answer" in run:
        print(f"accuracy {accuracy(run['pred'], run['answer']):.4f} on {len(run)} rows", flush=True)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
