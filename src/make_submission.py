"""Write a Kaggle submission from a saved test run.

Usage: python src/make_submission.py --tag mamay_sft_synth__code__test --out submissions/01_sft_synth_code.csv
"""

import argparse
from pathlib import Path

from analysis import save_submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = save_submission(args.tag, out)

    print(f"{len(sub)} rows written to {out}")
    print(f"rows without an answer: {(sub['answer'] == '0').sum()}")
