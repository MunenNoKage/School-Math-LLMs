"""Recompute answers of saved runs from the stored replies (after a change in answer parsing).

Usage: python src/rescore.py
"""

import json

import pandas as pd

from analysis import PRED_DIR
from infer import answers_for_replies, vote
from prompts import is_code_strategy


if __name__ == "__main__":
    for path in sorted(PRED_DIR.glob("*.parquet")):
        df = pd.read_parquet(path)
        strategy = path.stem.split("__")[1]

        replies = [json.loads(r) for r in df["replies"]]
        answers = answers_for_replies(replies, df["statement"].tolist(), is_code_strategy(strategy))
        df["answers"] = [json.dumps(a, ensure_ascii=False) for a in answers]
        df["pred"] = [vote(a) for a in answers]
        df.to_parquet(path, index=False)

        if "answer" in df:
            print(f"{path.stem}: {(df['pred'] == df['answer']).mean():.4f}")
