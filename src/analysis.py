"""Tables for the notebooks: accuracy of every run, per-skill accuracy and error types."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from data import OUT_DIR, load_data
from tools import extract_code


PRED_DIR = OUT_DIR / "preds"


def load_run(tag: str) -> pd.DataFrame:
    """Predictions of one run, e.g. "mamay__code__val"."""
    return pd.read_parquet(PRED_DIR / f"{tag}.parquet")


def results_table(split: str = "val") -> pd.DataFrame:
    """Accuracy of every saved run on a split with known answers."""
    rows = []
    for path in sorted(PRED_DIR.glob(f"*__{split}.parquet")):
        model, strategy, _ = path.stem.split("__")
        df = pd.read_parquet(path)
        rows.append({
            "model": model,
            "strategy": strategy,
            "accuracy": (df["pred"] == df["answer"]).mean(),
            "no_answer": (df["pred"] == "0").mean() - (df["answer"] == "0").mean(),
            "rows": len(df),
        })
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)


def per_skill(tags: list[str]) -> pd.DataFrame:
    """Accuracy per skill (rows) for several runs (columns)."""
    columns = {}
    for tag in tags:
        df = load_run(tag)
        columns[tag] = (df["pred"] == df["answer"]).groupby(df["skill"]).mean()
    return pd.DataFrame(columns)


def vote_runs(tags: list[str]) -> pd.DataFrame:
    """Majority vote over the answers of several runs; on a tie the first run wins."""
    runs = [load_run(tag).set_index("id") for tag in tags]
    result = runs[0][["skill", "answer"]].copy()

    preds = []
    for problem_id in result.index:
        counts = Counter(run.loc[problem_id, "pred"] for run in runs).most_common()
        best = counts[0][0]
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            best = runs[0].loc[problem_id, "pred"]
        preds.append(best)

    result["pred"] = preds
    return result


def vote_with_samples(greedy_tag: str, sampled_tag: str) -> pd.DataFrame:
    """Vote over the greedy answer and all sampled answers; on a tie the greedy answer wins."""
    greedy = load_run(greedy_tag)
    sampled = load_run(sampled_tag).set_index("id")

    preds = []
    for row in greedy.itertuples():
        samples = [a for a in json.loads(sampled.loc[row.id, "answers"]) if a is not None]
        counts = Counter([row.pred] + samples)
        top = max(counts.values())
        preds.append(row.pred if counts[row.pred] == top else counts.most_common(1)[0][0])

    result = greedy.drop(columns=["replies", "answers"])
    result["pred"] = preds
    return result


def typical_error_values() -> dict[str, dict[str, str]]:
    """For every train problem: {wrong value: misconception id} from `typical_errors`."""
    train, _ = load_data()
    result = {}
    for row in train.itertuples():
        errors = json.loads(row.typical_errors) if row.typical_errors else []
        result[row.id] = {e["value"]: e["id"] for e in errors}
    return result


def error_types(tag: str) -> pd.DataFrame:
    """Sort every wrong answer of a run into a few simple groups.

    - no answer: nothing could be read from the reply
    - code failed: the program did not print a number (code strategies)
    - typical error: the wrong value is one of the known misconceptions of this problem
    - other: any other wrong number
    """
    df = load_run(tag)
    known = typical_error_values()
    code_strategy = "__code" in tag

    rows = []
    for row in df[df["pred"] != df["answer"]].itertuples():
        reply = json.loads(row.replies)[0]
        if row.pred == "0" and row.answer != "0":
            kind = "no answer"
        elif code_strategy and extract_code(reply) is None:
            kind = "no code"
        elif row.pred in known.get(row.id, {}):
            kind = "typical error: " + known[row.id][row.pred]
        else:
            kind = "other"
        rows.append({"id": row.id, "skill": row.skill, "statement": row.statement,
                     "answer": row.answer, "pred": row.pred, "kind": kind})
    columns = ["id", "skill", "statement", "answer", "pred", "kind"]
    return pd.DataFrame(rows, columns=columns)


def show_reply(tag: str, problem_id: str, max_chars: int = 1200) -> None:
    """Print the first reply of a run for one problem (shortened)."""
    df = load_run(tag)
    row = df[df["id"] == problem_id].iloc[0]
    reply = json.loads(row["replies"])[0]
    print(f"{row['statement']}\nanswer: {row['answer']}, predicted: {row['pred']}\n")
    print(reply[:max_chars] + (" ..." if len(reply) > max_chars else ""))


def save_submission(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Write test predictions in the order of sample_submission.csv."""
    _, test = load_data()
    sub = test[["id"]].merge(df[["id", "pred"]], on="id", how="left")
    sub["answer"] = sub["pred"].fillna("0")
    sub[["id", "answer"]].to_csv(path, index=False)
    return sub[["id", "answer"]]
