"""Collect teacher solutions that give the right answer.

Reads the teacher predictions made by infer.py (several replies per problem) and keeps
for every problem one reply whose answer equals the known answer.

Usage:
    python src/make_sft_data.py --preds outputs/preds/qwen4__code_sc4__train.parquet outputs/preds/qwen4__code_sc4__extra.parquet --out outputs/teacher_code.csv
"""

import argparse
import json
import re

import pandas as pd


def clean_reply(reply: str) -> str:
    """Remove the empty thinking block of Qwen3 and close a code block cut by the stop string."""
    reply = re.sub(r"^\s*<think>.*?</think>\s*", "", reply, flags=re.S).strip()
    if reply.count("```") % 2 == 1:
        reply = reply.rstrip() + "\n```"
    return reply


def pick_correct(preds: pd.DataFrame) -> pd.DataFrame:
    """One correct reply per problem: the shortest one, short solutions are easier to learn."""
    rows = []
    for row in preds.itertuples():
        replies = json.loads(row.replies)
        answers = json.loads(row.answers)
        good = [clean_reply(r) for r, a in zip(replies, answers) if a == row.answer]
        if good:
            rows.append({
                "id": row.id,
                "skill": row.skill,
                "statement": row.statement,
                "answer": row.answer,
                "solution": min(good, key=len),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    preds = pd.concat([pd.read_parquet(p) for p in args.preds], ignore_index=True)
    data = pick_correct(preds)
    data.to_csv(args.out, index=False)

    share = len(data) / len(preds)
    print(f"{len(data)} of {len(preds)} problems have a correct teacher solution ({share:.1%})")
    print(data["skill"].value_counts().sort_index().to_string())
