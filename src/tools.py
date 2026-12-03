"""Running Python code written by the model (tool use)."""

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

from data import to_fraction


CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

# The model runs in a clean interpreter, so the useful imports are added for it
PRELUDE = "from fractions import Fraction\nfrom math import gcd, lcm, floor, ceil, sqrt, isqrt\nimport math\n"

TIMEOUT = 5


def extract_code(text: str) -> str | None:
    """Take the last ```python block from a reply, or an unfinished block at the end."""
    blocks = CODE_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1]

    if "```" in (text or ""):
        tail = text.rsplit("```", 1)[1]
        return re.sub(r"^(python|py)\s*\n", "", tail)

    return None


def run_code(code: str) -> str | None:
    """Run code in a separate interpreter and return the last printed line."""
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", PRELUDE + code],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else None


def printed_to_fraction(printed: str | None) -> Fraction | None:
    """Turn a printed result into a Fraction.

    Works for "0.30000000000000004", "7/20", "Fraction(7, 20)" and for a sentence
    like "Об'єм куба дорівнює 1728" (the last number is taken).
    Values are rounded to 9 digits so that the binary noise of floats disappears.
    """
    if printed is None:
        return None

    printed = printed.strip().rstrip(".")
    match = re.search(r"Fraction\((-?\d+),\s*(\d+)\)", printed)
    if match:
        return Fraction(int(match.group(1)), int(match.group(2)))

    value = to_fraction(printed)
    if value is None:
        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", printed)
        value = to_fraction(numbers[-1]) if numbers else None
    if value is None:
        return None

    if value.denominator > 10**6:
        value = Fraction(round(Decimal(value.numerator) / Decimal(value.denominator), 9))

    # A float like 0.333333333 is a rounded simple fraction (1/3)
    simple = value.limit_denominator(1000)
    if value.denominator > 10**6 and abs(simple - value) < Fraction(1, 10**8):
        value = simple
    return value


def run_many(codes: list[str | None], workers: int = 8) -> list[str | None]:
    """Run many programs in parallel; None code gives None result."""
    def one(code: str | None) -> str | None:
        return run_code(code) if code else None

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, codes))
