"""Prompts for the prompting strategies.

Each strategy turns one problem (a row with `statement` and `skill_title`) into
a list of chat messages. The chat template of the model is applied later.
"""
import json
import random
import zlib
from dataclasses import dataclass

import pandas as pd

SYSTEM = (
    "Ти — уважний учитель математики 5 класу. Розв'язуєш задачі українською мовою.\n"
    "Формат відповіді: тільки число, без одиниць вимірювання і слів. "
    "Ціле число пиши без пробілів (1220). Десятковий дріб — з крапкою (17.7). "
    "Звичайний дріб — у вигляді a/b, нескоротний (9/10)."
)

ZERO_SHOT = "Дай лише відповідь, без пояснень. Напиши рівно один рядок:\nВідповідь: <число>"

COT = (
    "Розв'яжи задачу покроково: коротко запиши кожну дію разом з обчисленням. "
    "Обчислення виконуй уважно й перевіряй. Останній рядок:\nВідповідь: <число>"
)

CODE = (
    "Не обчислюй у голові. Спочатку коротко (1–2 речення) опиши план розв'язання. "
    "Потім напиши Python-код у блоці ```python ... ```, який обчислює відповідь "
    "і записує її в змінну answer.\n"
    "- Для звичайних дробів використовуй Fraction (вже імпортовано), "
    "для НСД і НСК — math.gcd і math.lcm.\n"
    "- Не використовуй round() для округлення до розрядів: "
    "округлюй як у школі, наприклад math.floor(x / 100 + 0.5) * 100.\n"
    "- answer має бути в тому вигляді, якого вимагає задача: ціле, десятковий дріб або Fraction.\n"
    "Приклад:\n"
    "```python\nprice = 12.5\ncount = 4\nanswer = price * count\n```"
)


def user_message(row, instruction: str) -> str:
    return f"Тема: {row['skill_title']}\nЗадача: {row['statement']}\n\n{instruction}"


def example_solution(row) -> str:
    """Model-side text of a few-shot example, built from the train columns.

    train.csv has no full solutions: we use the method hints (2nd and 3rd),
    the intermediate values in `steps` when present, and the answer.
    """
    hints = json.loads(row["hints"])
    steps = json.loads(row["steps"]) if isinstance(row["steps"], str) else []
    parts = [" ".join(hints[1:])]
    if steps:
        parts.append("Проміжні результати: " + ", ".join(map(str, steps)) + ".")
    parts.append(f"Відповідь: {row['answer']}")
    return "\n".join(parts)


def select_examples(row, pool: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """k examples of the same skill from the pool (the training part only).

    The choice depends only on the problem id, so reruns use the same examples.
    """
    same = pool[(pool["skill"] == row["skill"]) & (pool["id"] != row["id"])]
    rng = random.Random(zlib.crc32(str(row["id"]).encode()))
    idx = rng.sample(range(len(same)), min(k, len(same)))
    return same.iloc[idx]


def messages_zero_shot(row, pool=None):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row, ZERO_SHOT)}]


def messages_cot(row, pool=None):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row, COT)}]


def messages_few_shot(row, pool):
    messages = [{"role": "system", "content": SYSTEM}]
    for _, ex in select_examples(row, pool).iterrows():
        messages.append({"role": "user", "content": user_message(ex, COT)})
        messages.append({"role": "assistant", "content": example_solution(ex)})
    messages.append({"role": "user", "content": user_message(row, COT)})
    return messages


def messages_code(row, pool=None):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row, CODE)}]


@dataclass(frozen=True)
class Strategy:
    name: str
    build: callable          # (row, pool) -> messages
    max_new_tokens: int
    uses_code: bool = False  # answer comes from running the model's code


STRATEGIES = {
    s.name: s for s in [
        Strategy("zero_shot", messages_zero_shot, 32),
        Strategy("cot", messages_cot, 512),
        Strategy("few_shot", messages_few_shot, 512),
        Strategy("code", messages_code, 512, uses_code=True),
    ]
}
