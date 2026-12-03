"""Data loading, the fixed validation split and answer normalization."""

import re
from fractions import Fraction
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

SEED = 42
VAL_SHARE = 0.3

# A number in a statement written with a decimal comma, e.g. "8,586"
DECIMAL_IN_TEXT = re.compile(r"\d+,\d+")

# Numbers the model can write: 1 220, -3, 17,7, 17.7, 9/10
NUMBER = re.compile(r"-?(?:\d{1,3}(?:[  ]\d{3})+|\d+)(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def find_data_dir() -> Path:
    """Return the folder with train.csv (local repo or a Kaggle input folder)."""
    if (DATA_DIR / "train.csv").exists():
        return DATA_DIR

    for path in Path("/kaggle/input").rglob("train.csv"):
        return path.parent

    raise FileNotFoundError("train.csv not found, put the competition files into data/")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train.csv and test.csv with every column as a string."""
    data_dir = find_data_dir()
    train = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    return train, test


def make_split(train: pd.DataFrame) -> pd.DataFrame:
    """Add a `fold` column: 30% of every skill goes to `val`, the rest to `train`.

    The split depends only on the seed, so every experiment uses the same rows.
    """
    train = train.copy()
    val_ids = (
        train.groupby("skill", group_keys=False)
        .sample(frac=VAL_SHARE, random_state=SEED)["id"]
    )
    train["fold"] = "train"
    train.loc[train["id"].isin(val_ids), "fold"] = "val"
    return train


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train part, validation part, test)."""
    train, test = load_data()
    train = make_split(train)
    return (
        train[train["fold"] == "train"].reset_index(drop=True),
        train[train["fold"] == "val"].reset_index(drop=True),
        test,
    )


def to_fraction(text: str) -> Fraction | None:
    """Turn one written number ("1 220", "17,7", "9/10", "0.5") into an exact Fraction."""
    text = str(text).strip().replace(" ", "").replace(" ", "").replace(",", ".")
    text = text.rstrip(".")
    if not text:
        return None

    try:
        if "/" in text:
            num, den = text.split("/")
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def format_answer(value: Fraction, statement: str) -> str:
    """Write a value in the canonical format of the competition.

    Integers are written as they are. A non-integer is written as a decimal
    when the statement itself has decimals, otherwise as a fraction a/b.
    In train.csv "926 : 1000" has the answer 463/500, while "1,012 : 1000" has 0.001012.
    """
    if value.denominator == 1:
        return str(value.numerator)

    if DECIMAL_IN_TEXT.search(statement) and is_finite_decimal(value):
        return decimal_string(value)

    return f"{value.numerator}/{value.denominator}"


def is_finite_decimal(value: Fraction) -> bool:
    """Check that a fraction has a finite decimal form (denominator is 2^a * 5^b)."""
    den = value.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    return den == 1


def decimal_string(value: Fraction) -> str:
    """Exact decimal form of a fraction with a finite decimal expansion."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    whole, rest = divmod(value.numerator, value.denominator)

    digits = ""
    while rest:
        rest *= 10
        digits += str(rest // value.denominator)
        rest %= value.denominator

    return f"{sign}{whole}.{digits}" if digits else f"{sign}{whole}"


def extract_answer(text: str) -> str | None:
    """Find the final number in a model reply.

    The number after the last "Відповідь:" is preferred, otherwise the last number in the text.
    """
    if not text:
        return None

    text = text.replace("**", "").replace("$", "").replace("\\frac{", "").replace("}{", "/")
    tail = re.split(r"[Вв]ідповідь\s*:?", text)
    part = tail[-1] if len(tail) > 1 else text

    numbers = NUMBER.findall(part)
    if not numbers and len(tail) > 1:
        numbers = NUMBER.findall(text)
    if not numbers:
        return None

    # Right after "Відповідь:" the first number is the answer, in a free text the last one
    return numbers[0] if len(tail) > 1 and NUMBER.findall(part) else numbers[-1]


def normalize(raw: str | None, statement: str) -> str:
    """Model output -> canonical answer string, "0" when nothing could be read."""
    if raw is None:
        return "0"

    value = to_fraction(raw)
    if value is None:
        return "0"

    return format_answer(value, statement)


def accuracy(pred: pd.Series, gold: pd.Series) -> float:
    """Share of exact matches between canonical answers."""
    return float((pred.astype(str).values == gold.astype(str).values).mean())


def fewshot_source(per_skill: int = 8) -> pd.DataFrame:
    """Train-part problems that get teacher solutions for few-shot prompts."""
    train, _, _ = load_split()
    pool = train.groupby("skill", group_keys=False).sample(n=per_skill, random_state=SEED)
    return pool[["id", "skill", "statement", "answer"]]


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    fewshot_source().to_csv(OUT_DIR / "fewshot_src.csv", index=False)
    print(f"few-shot source problems saved to {OUT_DIR / 'fewshot_src.csv'}")
