"""Write a Kaggle submission from a saved test run.

Usage:
    python src/make_submission.py --tag mamay_sft_synth__code__test --out submissions/01_sft_synth_code.csv
    python src/make_submission.py --tag mamay_sft_synth__code__test --sampled mamay_sft_synth__code_sc5__test --out submissions/03.csv

With --sampled the answer is the vote of the greedy answer and the sampled ones.
"""

import argparse
from pathlib import Path

from analysis import load_run, save_submission, vote_with_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="greedy test run")
    parser.add_argument("--sampled", default=None, help="test run with several samples per problem")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    preds = vote_with_samples(args.tag, args.sampled) if args.sampled else load_run(args.tag)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = save_submission(preds, out)

    print(f"{len(sub)} rows written to {out}")
    print(f"rows without an answer: {(sub['answer'] == '0').sum()}")
