"""Evaluate a LoRA adapter: validation accuracy and test predictions.

Runs as a separate process, so the evaluation does not use the libraries as
patched by Unsloth during training:

    python -m src.run_adapter --adapter DIR --strategy cot --data-dir DIR \
        --val-ids FILE --out DIR [--test] [--base MODEL]

The adapter is merged into the float32 base model, split over all visible GPUs.
"""
import argparse
import json
from pathlib import Path

import torch

from src.data import load_split, load_test
from src.evaluate import make_submission, score_outputs, summary
from src.inference import generate_cached, load_model, render, smoke_test
from src.prompts import STRATEGIES

BASE = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"


def load_with_adapter(base: str, adapter_dir, **load_kw):
    from peft import PeftModel

    model, tok = load_model(base, **load_kw)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    n_lora = sum("lora_A" in name for name, _ in model.named_modules())
    if n_lora == 0:
        raise RuntimeError("the adapter did not attach to any layer of the base model")
    print(f"adapter attached to {n_lora} modules")
    return model.merge_and_unload(), tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--strategy", required=True, choices=list(STRATEGIES))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--val-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="also predict the test set")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--debug", action="store_true", help="CPU, a few problems")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = STRATEGIES[args.strategy]
    train_part, val = load_split(Path(args.data_dir), Path(args.val_ids))
    test = load_test(Path(args.data_dir))
    load_kw = {}
    if args.debug:
        val, test = val.head(4), test.head(4)
        load_kw = {"device_map": None}

    model, tok = load_with_adapter(args.base, args.adapter, **load_kw)
    if not args.debug:
        print("smoke test:", repr(smoke_test(model, tok)))

    prompts = [render(tok, s.build(r, train_part)) for _, r in val.iterrows()]
    outputs = generate_cached(out / f"ft_{s.name}_val.jsonl", val["id"].tolist(), prompts,
                              model, tok, s.max_new_tokens, args.batch_size)
    res = score_outputs(val, outputs, s.uses_code)
    res.to_csv(out / f"ft_{s.name}_val_scored.csv", index=False)
    info = summary(res)
    (out / f"ft_{s.name}_val_summary.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"fine-tuned/{s.name}: validation accuracy {info['accuracy']:.1%}, no answer {info['no_answer']:.1%}")
    if info["empty_output"] > 0.05:
        raise RuntimeError("more than 5% empty outputs: generation is broken")

    if args.test:
        prompts = [render(tok, s.build(r, train_part)) for _, r in test.iterrows()]
        outputs = generate_cached(out / f"ft_{s.name}_test.jsonl", test["id"].tolist(), prompts,
                                  model, tok, s.max_new_tokens, args.batch_size)
        test_res = score_outputs(test.assign(answer=None), outputs, s.uses_code)
        preds = dict(zip(test_res["id"], test_res["pred"]))
        make_submission(test, preds, Path(args.data_dir) / "sample_submission.csv",
                        out / f"submission_ft_{s.name}.csv")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
