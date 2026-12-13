"""Scoring of model outputs, error analysis and the submission file."""
import json
import re

import pandas as pd

from src.executor import run_many
from src.parsing import extract_answer

CANONICAL_RE = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")


def predictions(outputs: list[str], uses_code: bool) -> pd.DataFrame:
    """Turn raw model outputs into answers.

    Text strategies: the answer after "Відповідь:".
    Code strategy: run the code; if there is no code block, fall back to the text.
    """
    if not uses_code:
        rows = [extract_answer(t) for t in outputs]
        return pd.DataFrame(rows, columns=["pred", "how"])
    preds, hows = [], []
    for text, (value, error) in zip(outputs, run_many(outputs)):
        if value is not None:
            preds.append(value), hows.append("code")
        elif error == "no code block":
            pred, how = extract_answer(text)
            preds.append(pred), hows.append(f"text_{how}")
        else:
            preds.append(None), hows.append(f"code_error: {error}")
    return pd.DataFrame({"pred": preds, "how": hows})


def typical_error_id(pred, typical_errors_json) -> str | None:
    """Id of the typical error whose value equals the prediction, if any."""
    if pred is None or not isinstance(typical_errors_json, str):
        return None
    for err in json.loads(typical_errors_json):
        if str(err.get("value")) == pred:
            return err.get("id")
    return None


def score_outputs(df: pd.DataFrame, outputs: dict, uses_code: bool) -> pd.DataFrame:
    """One row per problem: prediction, whether it is correct, typical error type."""
    res = df[["id", "skill", "answer"]].reset_index(drop=True).copy()
    res["output"] = [outputs[i] for i in res["id"]]
    res = pd.concat([res, predictions(res["output"].tolist(), uses_code)], axis=1)
    res["correct"] = res["pred"] == res["answer"]
    if "typical_errors" in df.columns:
        te = df.set_index("id")["typical_errors"]
        res["typical_error"] = [
            None if ok else typical_error_id(p, te[i])
            for i, p, ok in zip(res["id"], res["pred"], res["correct"])
        ]
    return res


def summary(res: pd.DataFrame) -> dict:
    wrong = res[~res["correct"]]
    out = {
        "accuracy": res["correct"].mean(),
        "n": len(res),
        "no_answer": res["pred"].isna().mean(),
        "empty_output": (res["output"].str.strip() == "").mean(),
        "fallback": res["how"].str.contains("fallback").mean(),
    }
    if "typical_error" in res.columns and len(wrong):
        out["wrong_is_typical_error"] = wrong["typical_error"].notna().mean()
    return out


def per_skill(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Accuracy per skill (rows) for each experiment (columns)."""
    table = pd.DataFrame({name: r.groupby("skill")["correct"].mean() for name, r in results.items()})
    table.insert(0, "n", next(iter(results.values())).groupby("skill").size())
    return table.sort_values(table.columns[-1])


def make_submission(test: pd.DataFrame, preds: dict, sample_path, out_path) -> pd.DataFrame:
    """submission.csv in the sample order; missing or non-canonical answers become "0"."""
    sample = pd.read_csv(sample_path, dtype=str)
    answers = [preds.get(i) for i in sample["id"]]
    bad = sum(a is None or not CANONICAL_RE.fullmatch(a) for a in answers)
    sub = pd.DataFrame({
        "id": sample["id"],
        "answer": [a if a is not None and CANONICAL_RE.fullmatch(a) else "0" for a in answers],
    })
    assert sub["id"].is_unique and set(test["id"]) <= set(sub["id"])
    sub.to_csv(out_path, index=False)
    print(f"saved {out_path}: {len(sub)} rows, {bad} without an answer (written as 0)")
    return sub
