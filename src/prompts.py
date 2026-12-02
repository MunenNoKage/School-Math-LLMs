"""Prompting strategies. Every strategy turns a problem into a chat for the model."""

import pandas as pd


DIRECT = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "Напиши лише відповідь у форматі: Відповідь: <число>\n\n"
    "Задача: {statement}"
)

COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і уважно рахуй.\n"
    "В кінці напиши: Відповідь: <число>\n\n"
    "Задача: {statement}"
)

PLAN = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "Спочатку коротко склади план: які дії треба виконати і в якому порядку. "
    "Потім виконай план, записуючи кожну дію окремо, як у зошиті: великі числа "
    "додавай і віднімай стовпчиком, у дробах шукай спільний дільник.\n"
    "В кінці напиши: Відповідь: <число>\n\n"
    "Задача: {statement}"
)

CODE = (
    "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n"
    "Напиши коротку програму в блоці ```python```, яка обчислює відповідь. "
    "Не рахуй у голові, нехай рахує програма.\n"
    "Пиши простий код: звичайні дії з числами (десяткові числа через крапку) і функції з модуля math "
    "(math.gcd, math.lcm, math.sqrt). Fraction використовуй лише тоді, коли в задачі є звичайні дроби.\n"
    "Останнім рядком програми надрукуй лише число-відповідь: print(answer)\n\n"
    "Задача: {statement}"
)

TEMPLATES = {
    "direct": DIRECT,
    "cot": COT,
    "plan": PLAN,
    "code": CODE,
}


def is_code_strategy(strategy: str) -> bool:
    """Code strategies are answered by running the program, not by reading the text."""
    return strategy.startswith("code")


def build_chat(
    statement: str,
    strategy: str,
    shots: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Make a chat: optional solved examples as previous turns, then the problem.

    `strategy` may end with "_fs" (few-shot), the base template is the part before it.
    """
    template = TEMPLATES[strategy.removesuffix("_fs")]
    chat = []

    for shot_statement, shot_solution in shots or []:
        chat.append({"role": "user", "content": template.format(statement=shot_statement)})
        chat.append({"role": "assistant", "content": shot_solution})

    chat.append({"role": "user", "content": template.format(statement=statement)})
    return chat


def pick_shots(
    pool: pd.DataFrame,
    skill: str,
    k: int,
    seed: int,
    exclude_id: str | None = None,
) -> list[tuple[str, str]]:
    """Take k solved examples of the same skill from the pool (columns statement, solution)."""
    same = pool[(pool["skill"] == skill) & (pool["id"] != exclude_id)]
    if len(same) < k:
        same = pool[pool["id"] != exclude_id]

    rows = same.sample(min(k, len(same)), random_state=seed)
    return list(zip(rows["statement"], rows["solution"]))
