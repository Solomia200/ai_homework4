"""Training data from a teacher model: keep only solutions with the correct answer.

The teacher gets exactly the prompt the student will see, so the fine-tuning
examples match the inference format.
"""
import json
import re
from pathlib import Path

import pandas as pd

from src.evaluate import score_outputs

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean(text: str) -> str:
    """Drop an (empty) Qwen3 thinking block if the model still wrote one."""
    return THINK_RE.sub("", text).strip()


def read_jsonl(path) -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(l) for l in lines])


def check_solutions(df: pd.DataFrame, jsonl_path, uses_code: bool, attempt: str) -> pd.DataFrame:
    """Score teacher outputs; a solution is usable if correct, not cut, and in format.

    Text strategies need the "Відповідь:" marker; the code strategy needs code
    that runs and gives the answer.
    """
    raw = read_jsonl(jsonl_path).set_index("id")
    outputs = {i: clean(raw.loc[i, "output"]) for i in df["id"]}
    res = score_outputs(df, outputs, uses_code)
    res["cut"] = [bool(raw.loc[i, "cut"]) for i in res["id"]]
    res["attempt"] = attempt
    in_format = res["how"].eq("code") if uses_code else res["how"].eq("marker")
    res["usable"] = res["correct"] & ~res["cut"] & in_format
    return res


def pick_solutions(checked: pd.DataFrame) -> pd.DataFrame:
    """One usable solution per problem; the greedy one if it is usable."""
    usable = checked[checked["usable"]].copy()
    usable["problem_id"] = usable["id"].str.split("#").str[0]
    usable["greedy"] = usable["attempt"].eq("greedy")
    return (usable.sort_values(["problem_id", "greedy"], ascending=[True, False])
                  .drop_duplicates("problem_id"))


def sft_records(picked: pd.DataFrame, problems: pd.DataFrame, strategy, pool) -> list[dict]:
    """Chat examples: the student's prompt plus the teacher's solution."""
    by_id = problems.set_index("id")
    records = []
    for _, r in picked.iterrows():
        row = by_id.loc[r["problem_id"]].copy()
        row["id"] = r["problem_id"]
        messages = strategy.build(row, pool) + [{"role": "assistant", "content": r["output"]}]
        records.append({"id": r["problem_id"], "skill": row["skill"], "messages": messages})
    return records
