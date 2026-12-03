"""Synthetic grade-5 problems made by our own generators, with answers computed exactly.

Every generator returns (statement, answer as Fraction). The answers are written in
the canonical format by `data.format_answer`, the same function used for the model.
Problems that exactly repeat a validation or test statement are dropped.

Usage: python src/synth.py --per_skill 150 --use_per_skill 60
"""

import argparse
import random
from fractions import Fraction
from math import gcd, lcm

import pandas as pd

from data import OUT_DIR, format_answer, load_split


Problem = tuple[str, Fraction]


def plural(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian noun form after a number: 1 зошит, 2 зошити, 5 зошитів."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def dec(value: Fraction) -> str:
    """A decimal number with a comma, as in the statements."""
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def r(a: int, b: int) -> int:
    """Random integer from a to b inclusive."""
    return random.randint(a, b)


# --- natural numbers ---------------------------------------------------------------

def n_add_multi() -> Problem:
    """Column addition of two three-digit numbers."""
    a, b = r(100, 999), r(100, 999)
    return f"Обчисли: {a} + {b}", Fraction(a + b)


def n_sub_multi() -> Problem:
    """Column subtraction of two three-digit numbers."""
    a = r(200, 999)
    b = r(100, a - 1)
    return f"Обчисли: {a} - {b}", Fraction(a - b)


def n_mul_multi() -> Problem:
    """Multiplication by a one- or two-digit number."""
    a = r(12, 499)
    b = r(2, 99)
    return f"Обчисли: {a} × {b}", Fraction(a * b)


def n_div_multi() -> Problem:
    """Division without remainder by a one-digit number."""
    b = r(2, 9)
    q = random.choice([r(11, 999), r(100, 9999), r(1000, 9999) // 10 * 10 + r(0, 9)])
    return f"Обчисли: {q * b} : {b}", Fraction(q)


def n_divrem() -> Problem:
    """Remainder or incomplete quotient of a division."""
    b = r(3, 12)
    a = r(20, 300)
    if random.random() < 0.5:
        return f"Знайди остачу від ділення {a} на {b}.", Fraction(a % b)
    return f"Знайди неповну частку від ділення {a} на {b}.", Fraction(a // b)


def n_divtest() -> Problem:
    """How many of eight numbers are divisible by 2, 3, 5, 9 or 10."""
    d = random.choice([2, 3, 5, 9, 10])
    nums = [r(100, 999) for _ in range(8)]
    count = sum(n % d == 0 for n in nums)
    listed = ", ".join(map(str, nums))
    return f"Скільки з чисел {listed} діляться на {d}?", Fraction(count)


def n_gcd() -> Problem:
    """Greatest common divisor of two numbers with a common factor."""
    g = random.choice([2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 25])
    a, b = g * r(1, 12), g * r(1, 12)
    if a == b:
        b += g
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", Fraction(gcd(a, b))


def n_lcm() -> Problem:
    """Least common multiple of two numbers."""
    a, b = r(4, 64), r(4, 64)
    if a == b:
        b += 2
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", Fraction(lcm(a, b))


def n_round() -> Problem:
    """Rounding to tens, hundreds or thousands (half up)."""
    place, word = random.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    n = r(place, 999999)
    rounded = (n + place // 2) // place * place
    return f"Округли число {n} до {word}.", Fraction(rounded)


def n_order() -> Problem:
    """Order of operations: a + b × c or a - b × c."""
    b, c = r(2, 20), r(2, 9)
    if random.random() < 0.5:
        a = r(10, 140)
        return f"Обчисли: {a} + {b} × {c}", Fraction(a + b * c)
    a = r(b * c, b * c + 100)
    return f"Обчисли: {a} - {b} × {c}", Fraction(a - b * c)


def n_power() -> Problem:
    """A power, maybe plus or minus a number."""
    sup = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}
    p = random.choice([2, 2, 3, 3, 4, 5])
    base = {2: r(2, 20), 3: r(2, 10), 4: r(2, 6), 5: r(2, 4)}[p]
    value = base ** p
    kind = random.choice(["", "+", "-"])
    if kind == "":
        return f"Обчисли: {base}{sup[p]}", Fraction(value)
    c = r(1, min(40, value - 1))
    result = value + c if kind == "+" else value - c
    return f"Обчисли: {base}{sup[p]} {kind} {c}", Fraction(result)


# --- equations ---------------------------------------------------------------------

def eq_add_sub() -> Problem:
    """Equation with addition or subtraction."""
    x, a = r(5, 500), r(5, 500)
    form = random.randint(0, 3)
    if form == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", Fraction(x)
    if form == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", Fraction(x)
    if form == 2:
        return f"Розв'яжи рівняння: x - {a} = {x}", Fraction(x + a)
    return f"Розв'яжи рівняння: {x + a} - x = {a}", Fraction(x)


def eq_mul() -> Problem:
    """Equation with multiplication or division."""
    x, a = r(2, 40), r(2, 12)
    form = random.randint(0, 3)
    if form == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", Fraction(x)
    if form == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", Fraction(x)
    if form == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", Fraction(x * a)
    return f"Розв'яжи рівняння: {x * a} : x = {a}", Fraction(x)


# --- decimals and fractions --------------------------------------------------------

def tenths() -> Fraction:
    """A number like 4,7 (never a whole number)."""
    n = r(11, 99)
    return Fraction(n if n % 10 else n + 1, 10)


def d_add() -> Problem:
    """Sum of two decimals with tenths."""
    a, b = tenths(), tenths()
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def d_sub() -> Problem:
    """Difference of two decimals."""
    a = Fraction(r(300, 2999), 100)
    b = Fraction(r(11, min(299, int(a * 10) - 1)), 10)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def d_mul10() -> Problem:
    """Multiplication or division by 10, 100 or 1000."""
    k = random.choice([10, 100, 1000])
    if random.random() < 0.2:
        a = Fraction(r(11, 999))
    else:
        a = Fraction(r(1001, 99999), random.choice([10, 100, 1000]))
    text = dec(a) if a.denominator > 1 else str(a)
    if random.random() < 0.5:
        return f"Обчисли: {text} × {k}", a * k
    return f"Обчисли: {text} : {k}", a / k


def f_reduce() -> Problem:
    """Numerator, denominator or the factor of a fully reduced fraction."""
    g = r(2, 15)
    num, den = r(1, 11), r(2, 12)
    while gcd(num, den) != 1 or num >= den:
        num, den = r(1, 11), r(2, 12)
    a, b = num * g, den * g
    form = random.randint(0, 2)
    if form == 0:
        return f"Скороти дріб {a}/{b} повністю. Який чисельник має скорочений дріб?", Fraction(num)
    if form == 1:
        return f"Скороти дріб {a}/{b} повністю. Який знаменник має скорочений дріб?", Fraction(den)
    return f"На яке найбільше число можна скоротити дріб {a}/{b}?", Fraction(g)


def f_mixed() -> Problem:
    """Whole or fractional part of an improper fraction."""
    den = r(2, 12)
    num = den * r(1, 12) + r(1, den - 1)
    if random.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {num}/{den}.", Fraction(num // den)
    return (
        f"Запиши неправильний дріб {num}/{den} мішаним числом. Яка в нього дробова частина?",
        Fraction(num % den, den),
    )


def p_pct() -> Problem:
    """Percent of a number or a number by its percent."""
    p = random.choice([5, 10, 20, 25, 40, 50, 60, 75, 80])
    whole = r(2, 40) * 20
    part = whole * p // 100
    form = random.randint(0, 5)
    if form == 0:
        return f"Знайди {p}% від числа {whole}.", Fraction(part)
    if form == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", Fraction(whole)
    if form == 2:
        return f"Ціна товару {whole} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", Fraction(part)
    if form == 3:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", Fraction(whole)
    if form == 4:
        return f"Довжина маршруту {whole} км. Туристи вже пройшли {p}% маршруту. Скільки кілометрів вони пройшли?", Fraction(part)
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", Fraction(whole)


def avg() -> Problem:
    """Average of 3-5 numbers with an integer result."""
    k = r(3, 5)
    mean = r(8, 60)
    nums = [mean + r(-8, 8) for _ in range(k - 1)]
    nums.append(mean * k - sum(nums))
    if nums[-1] <= 0:
        return avg()
    form = random.randint(0, 3)
    if form == 0:
        listed = ", ".join(map(str, nums[:-1])) + f" і {nums[-1]}"
        return f"Знайди середнє арифметичне чисел {listed}.", Fraction(mean)
    if form == 1:
        listed = ", ".join(f"{n} см" for n in nums)
        return f"Протягом кількох днів вимірювали довжину тіні дерева: {listed}. Знайди середню довжину тіні в сантиметрах.", Fraction(mean)
    if form == 2:
        listed = ", ".join(f"{n} °C" for n in nums)
        return f"Температура повітря протягом кількох днів: {listed}. Знайди середню температуру в градусах Цельсія.", Fraction(mean)
    listed = ", ".join(f"{n} кг" for n in nums)
    return f"У кількох ящиках були яблука: {listed}. Скільки кілограмів яблук у середньому було в одному ящику?", Fraction(mean)


# --- units -------------------------------------------------------------------------

LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1000000}
LEN_TO = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_IN = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}

MASS = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
MASS_TO = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_IN = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}

TIME = {"с": 1, "хв": 60, "год": 3600}
TIME_TO = {"с": "секунди", "хв": "хвилини", "год": "години"}
TIME_IN = {"с": "секундах", "хв": "хвилинах", "год": "годинах"}


def convert(table: dict, to_word: dict, in_word: dict, pairs: list[tuple[str, str]]) -> Problem:
    """Unit conversion "Переведи 5 м у сантиметри" or a compound "Запиши в см: 7 м 65 см"."""
    big, small = random.choice(pairs)
    ratio = table[big] // table[small]

    if random.random() < 0.35:
        a, b = r(1, 30), r(1, ratio - 1)
        return f"Запиши в {in_word[small]}: {a} {big} {b} {small}.", Fraction(a * ratio + b)

    if random.random() < 0.5:
        a = r(2, 60)
        return f"Переведи {a} {big} у {to_word[small]}.", Fraction(a * ratio)

    a = r(2, 60) * ratio
    return f"Переведи {a} {small} у {to_word[big]}.", Fraction(a // ratio)


def u_len() -> Problem:
    """Conversion of length units."""
    pairs = [("см", "мм"), ("дм", "см"), ("м", "дм"), ("м", "см"), ("м", "мм"), ("км", "м"), ("дм", "мм")]
    return convert(LEN, LEN_TO, LEN_IN, pairs)


def u_mass() -> Problem:
    """Conversion of mass units."""
    pairs = [("кг", "г"), ("ц", "кг"), ("т", "кг"), ("т", "ц")]
    return convert(MASS, MASS_TO, MASS_IN, pairs)


def u_time() -> Problem:
    """Conversion of time units."""
    pairs = [("хв", "с"), ("год", "хв")]
    return convert(TIME, TIME_TO, TIME_IN, pairs)


# --- geometry ----------------------------------------------------------------------

UNITS = ["мм", "см", "дм", "м", "км"]


def g_area() -> Problem:
    """Side of a square by its area, or area of a rectangle."""
    side = r(2, 30)
    unit = random.choice(UNITS)
    thing = random.choice(["квадрата", "квадратного аркуша", "квадратної ділянки", "квадратного саду"])
    if random.random() < 0.7:
        return f"Площа {thing} дорівнює {side * side} {unit}². Знайди довжину сторони.", Fraction(side)
    a, b = r(2, 30), r(2, 30)
    return f"Довжина прямокутника {a} {unit}, ширина {b} {unit}. Знайди його площу в {unit}².", Fraction(a * b)


def g_perim() -> Problem:
    """Side of a square by its perimeter, or perimeter of a rectangle."""
    side = r(2, 60)
    unit = random.choice(UNITS)
    thing = random.choice(["квадрата", "квадратної ділянки", "квадратного поля"])
    if random.random() < 0.7:
        return f"Периметр {thing} дорівнює {4 * side} {unit}. Знайди довжину сторони.", Fraction(side)
    a, b = r(2, 60), r(2, 60)
    return f"Довжина прямокутника {a} {unit}, ширина {b} {unit}. Знайди його периметр у {unit}.", Fraction(2 * (a + b))


def g_vol() -> Problem:
    """Volume of a box or a cube, or the height of a box."""
    unit = random.choice(["см", "дм", "м"])
    form = random.randint(0, 2)
    if form == 0:
        h, s = r(2, 15), r(4, 60)
        return f"Об'єм прямокутного паралелепіпеда дорівнює {h * s} {unit}³, площа його основи {s} {unit}². Знайди висоту.", Fraction(h)
    if form == 1:
        a = r(2, 15)
        return f"Знайди об'єм куба з ребром {a} {unit}.", Fraction(a ** 3)
    a, b, c = r(2, 15), r(2, 15), r(2, 15)
    thing = random.choice(["Ящик", "Акваріум", "Контейнер", "Басейн"])
    return f"{thing} має форму прямокутного паралелепіпеда з довжиною {a} {unit}, шириною {b} {unit} і висотою {c} {unit}. Знайди його об'єм.", Fraction(a * b * c)


# --- word problems -----------------------------------------------------------------

def motion() -> Problem:
    """Distance, speed or time of a uniform motion, or two objects moving towards each other."""
    who = random.choice(["Потяг", "Катер", "Автобус", "Велосипедист", "Літак", "Електричка"])
    v, t = r(10, 90), r(2, 9)
    form = random.randint(0, 3)
    if form == 0:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Яку відстань подолано за {t} год? Відповідь дай у км.", Fraction(v * t)
    if form == 1:
        return f"{who} рухається рівномірно й долає {v * t} км за {t} год. Знайди швидкість руху в км/год.", Fraction(v)
    if form == 2:
        return f"{who} рухається зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. Скільки годин триває рух?", Fraction(t)
    v2 = r(10, 90)
    return (
        f"Назустріч одне одному одночасно виїхали два автомобілі. Швидкість першого {v} км/год, "
        f"швидкість другого {v2} км/год. Вони зустрілися через {t} год. Яка була початкова відстань між ними, у км?",
        Fraction((v + v2) * t),
    )


def word_1() -> Problem:
    """One-step word problem."""
    form = random.randint(0, 5)
    if form == 0:
        a, b = r(5, 60), r(2, 20)
        return f"Один квиток коштує {a} грн. Скільки гривень треба заплатити за {b} {plural(b, 'квиток', 'квитки', 'квитків')}?", Fraction(a * b)
    if form == 1:
        a, b = r(2, 30), r(2, 20)
        return f"Заплатили {a * b} грн за {b} {plural(b, 'зошит', 'зошити', 'зошитів')}, усі зошити однакові. Скільки гривень коштує один зошит?", Fraction(a)
    if form == 2:
        a, b = r(100, 900), r(10, 99)
        return f"Довжина першої стежки {a + b} м, а довжина другої стежки {a} м. На скільки метрів перша стежка довша?", Fraction(b)
    if form == 3:
        a, b = r(100, 700), r(50, 300)
        return f"На складі було {a} {plural(a, 'ящик', 'ящики', 'ящиків')}, а потім привезли ще {b} {plural(b, 'ящик', 'ящики', 'ящиків')}. Скільки ящиків стало на складі?", Fraction(a + b)
    if form == 4:
        a, b = r(300, 999), r(10, 299)
        return f"У бочці було {a} л води. Використали {b} л. Скільки літрів води залишилося?", Fraction(a - b)
    a, b = r(2, 12), r(3, 30)
    return f"Щоб наповнити бак на {a * b} л, носять воду відром на {a} л. Скільки відер води потрібно?", Fraction(b)


def word_2() -> Problem:
    """Two-step word problem."""
    form = random.randint(0, 4)
    if form == 0:
        a = r(400, 999)
        b, c = r(50, a // 2), r(20, a // 3)
        return f"Довжина стрічки {a} см. Спершу відрізали {b} см, а потім ще {c} см. Скільки сантиметрів стрічки лишилося?", Fraction(a - b - c)
    if form == 1:
        a, b, c = r(2, 15), r(3, 30), r(3, 60)
        return f"Купили {a} {plural(a, 'пакет', 'пакети', 'пакетів')}. У кожному пакеті {b} кг картоплі, а ще окремо є {c} кг. Скільки всього кілограмів картоплі?", Fraction(a * b + c)
    if form == 2:
        n = r(2, 9)
        total = n * r(10, 90)
        a = r(total // 4, 3 * total // 4)
        return f"Першого дня зібрали {a} кг яблук, другого дня зібрали {total - a} кг. Усі яблука порівну розклали у {n} ящиків. Скільки кілограмів яблук у кожному ящику?", Fraction(total // n)
    if form == 3:
        a, p, b, q = r(5, 40), r(20, 80), r(5, 40), r(40, 150)
        return f"Продали {a} {plural(a, 'квиток', 'квитки', 'квитків')} для дітей по {p} грн і {b} {plural(b, 'квиток', 'квитки', 'квитків')} для дорослих по {q} грн. Скільки гривень виручили?", Fraction(a * p + b * q)
    a, b, c = r(200, 800), r(30, 300), r(30, 400)
    return f"У мішку було {a} кг борошна. Додали ще {b} кг, а потім використали {c} кг. Скільки кілограмів борошна лишилося?", Fraction(a + b - c)


GENERATORS = {
    "N-ADD-MULTI": n_add_multi, "N-SUB-MULTI": n_sub_multi, "N-MUL-MULTI": n_mul_multi,
    "N-DIV-MULTI": n_div_multi, "N-DIVREM": n_divrem, "N-DIVTEST": n_divtest,
    "N-GCD": n_gcd, "N-LCM": n_lcm, "N-ROUND": n_round, "N-ORDER": n_order, "N-POWER": n_power,
    "EQ-ADD-SUB": eq_add_sub, "EQ-MUL": eq_mul,
    "D-ADD": d_add, "D-SUB": d_sub, "D-MUL10": d_mul10, "F-REDUCE": f_reduce, "F-MIXED": f_mixed,
    "P-PCT": p_pct, "AVG": avg,
    "U-LEN": u_len, "U-MASS": u_mass, "U-TIME": u_time,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol,
    "MOTION": motion, "WORD-1": word_1, "WORD-2": word_2,
}


def generate(per_skill: int, seed: int = 0) -> pd.DataFrame:
    """Make `per_skill` unique problems for every skill."""
    random.seed(seed)
    _, val, test = load_split()
    banned = set(val["statement"]) | set(test["statement"])

    rows = []
    for skill, gen in GENERATORS.items():
        seen = set()
        tries = 0
        while len(seen) < per_skill and tries < per_skill * 50:
            tries += 1
            statement, value = gen()
            if statement in seen or statement in banned:
                continue
            seen.add(statement)
            rows.append({
                "id": f"syn_{skill}_{len(seen)}",
                "skill": skill,
                "statement": statement,
                "answer": format_answer(value, statement),
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_skill", type=int, default=150)
    parser.add_argument("--use_per_skill", type=int, default=60, help="problems per skill given to the teacher")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra_skills", nargs="*", default=[], help="skills whose unused problems go to synth_extra.csv")
    args = parser.parse_args()

    synth = generate(args.per_skill, args.seed)
    OUT_DIR.mkdir(exist_ok=True)
    synth.to_csv(OUT_DIR / "synth.csv", index=False)

    used = synth.groupby("skill").head(args.use_per_skill)
    used.to_csv(OUT_DIR / f"synth{args.use_per_skill}.csv", index=False)
    print(f"{len(synth)} problems saved, {len(used)} of them in synth{args.use_per_skill}.csv")

    if args.extra_skills:
        unused = synth.drop(used.index)
        extra = unused[unused["skill"].isin(args.extra_skills)]
        extra.to_csv(OUT_DIR / "synth_extra.csv", index=False)
        print(f"{len(extra)} unused problems of {', '.join(args.extra_skills)} saved to synth_extra.csv")
