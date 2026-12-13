"""Batched greedy generation with Hugging Face transformers.

Gemma 3 overflows in float16 and the T4 has no bfloat16, so on Kaggle the model
runs in float32, split across both T4 GPUs with device_map="balanced".
(vLLM refuses Gemma 3 in float16, and its float32 attention kernel does not fit
the T4's shared memory.)
"""
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # Gemma 3 4B is a vision-language checkpoint
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def load_model(name: str, dtype=torch.float32, device_map="balanced", token=None):
    tok = AutoTokenizer.from_pretrained(name, token=token)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = dict(torch_dtype=dtype, device_map=device_map, token=token)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError:
        if AutoModelForImageTextToText is None:
            raise
        model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)
    model.eval()
    return model, tok


def stop_token_ids(tok) -> list[int]:
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot != tok.unk_token_id:
        ids.add(eot)
    return sorted(i for i in ids if i is not None)


def render(tok, messages, **template_kw) -> str:
    """Prompt text with the model's chat template (includes <bos>).

    template_kw goes to the template, e.g. enable_thinking=False for Qwen3.
    """
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kw)


@torch.inference_mode()
def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int = 16,
             log_every: int = 64, temperature: float = 0.0) -> list[tuple[str, bool]]:
    """Generation for rendered prompts; returns (text, cut) pairs in the input order.

    cut is True when the text ended at max_new_tokens without a stop token.

    temperature 0 means greedy decoding; above 0, sampling with top_p 0.95.
    """
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=None)
    else:
        sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    outputs = [None] * len(prompts)
    stop_ids = stop_token_ids(tok)
    device = next(model.parameters()).device
    done, bs, start, next_log = 0, batch_size, time.time(), log_every
    while done < len(order):
        idx = order[done:done + bs]
        # <bos> is already in the rendered text: do not add it twice
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        try:
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, **sampling,
                eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
            )
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"  out of memory: batch size -> {bs}")
            continue
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
        # a generation that never produced a stop token was cut by max_new_tokens
        hit_limit = [not any(t in stop_ids for t in row.tolist()) for row in new_tokens]
        for i, text, cut in zip(idx, texts, hit_limit):
            outputs[i] = (text.strip(), cut)
        done += len(idx)
        if done >= next_log or done == len(order):
            print(f"  {done}/{len(order)} done, {time.time() - start:.0f}s")
            next_log += log_every
    return outputs


def generate_cached(path, ids: list[str], prompts: list[str], model, tok,
                    max_new_tokens: int, batch_size: int = 16, chunk: int = 256,
                    temperature: float = 0.0) -> dict:
    """Generate with results appended to a .jsonl file after every chunk.

    Ids already in the file are skipped, so an interrupted run resumes.
    Returns {id: output text}. Outputs cut by max_new_tokens are listed in
    the file with "cut": true.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cached[rec["id"]] = rec["output"]
    todo = [(i, p) for i, p in zip(ids, prompts) if i not in cached]
    if cached:
        print(f"  {len(cached)} cached, {len(todo)} to generate")
    for k in range(0, len(todo), chunk):
        part = todo[k:k + chunk]
        results = generate(model, tok, [p for _, p in part], max_new_tokens, batch_size,
                           temperature=temperature)
        with path.open("a", encoding="utf-8") as f:
            for (i, _), (text, cut) in zip(part, results):
                rec = {"id": i, "output": text, "cut": cut}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cached[i] = text
    return {i: cached[i] for i in ids}


def smoke_test(model, tok, **template_kw) -> str:
    """Fail fast if the model produces empty or garbled text (e.g. fp16 overflow)."""
    messages = [{"role": "user", "content": "Скільки буде 2 + 2? Відповідай одним числом."}]
    text = generate(model, tok, [render(tok, messages, **template_kw)], max_new_tokens=16)[0][0]
    if "4" not in text:
        raise RuntimeError(f"Smoke test failed, model output: {text!r}")
    return text
