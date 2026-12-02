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
            [sys.executable, "-I", "-c", PRELUDE + code],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return None

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else None


def printed_to_fraction(printed: str | None):
    """Turn a printed result ("0.30000000000000004", "7/20", "Fraction(7, 20)") into a Fraction.

    Floats are rounded to 9 digits so that binary noise disappears.
    """
    if printed is None:
        return None

    printed = printed.strip().rstrip(".")
    match = re.fullmatch(r"Fraction\((-?\d+),\s*(\d+)\)", printed)
    if match:
        return Fraction(int(match.group(1)), int(match.group(2)))

    value = to_fraction(printed)
    if value is None:
        return None

    if "." in printed and "/" not in printed:
        try:
            value = Fraction(round(Decimal(printed.replace(",", ".")), 9))
        except ArithmeticError:
            return None
    return value


def run_many(codes: list[str | None], workers: int = 8) -> list[str | None]:
    """Run many programs in parallel; None code gives None result."""
    def one(code):
        return run_code(code) if code else None

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, codes))
